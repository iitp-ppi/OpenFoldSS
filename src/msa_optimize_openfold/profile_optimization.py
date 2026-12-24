"""Optimize the final recycling pass's MSA cluster profile against native SG distances."""
import csv
import hashlib
import json
import logging
import math
from pathlib import Path

import torch

from msa_optimize_openfold.np import protein, residue_constants as rc
from msa_optimize_openfold.utils.script_utils import relax_protein, run_model
from msa_optimize_openfold.utils.superimposition import superimpose

SG = rc.atom_order["SG"]
CA = rc.atom_order["CA"]
log = logging.getLogger(__name__)


def load_restraints(path, sequence, batch):
    """Map cysteine pairs from the restraint CSV to rows in the model batch.

    Args:
        path (Path): Headerless CSV with three integers per row, giving two
            zero-based FASTA positions and the full sequence length.
        sequence (str): FASTA sequence against which the positions are checked.
        batch (dict[str, torch.Tensor]): Monomer features with residue_index,
            seq_mask and aatype of shape [L, T], for L residue rows and T
            passes. Mapping uses the final pass and excludes masked rows.

    Returns:
        tuple[list[tuple[int, int]], torch.Tensor]: FASTA pairs in file order
        and a long tensor of shape [P, 2] on the aatype device containing
        the corresponding coordinate rows for the P pairs.

    Raises:
        FileNotFoundError: The restraint file does not exist.
        ValueError: The mapping is ambiguous, the CSV is empty or malformed,
            or a pair fails length, uniqueness or cysteine validation.
    """
    residues = batch["residue_index"][..., -1].tolist()
    valid = batch["seq_mask"][..., -1].bool().tolist()
    types = batch["aatype"][..., -1].tolist()
    rows = {res: row for row, res in enumerate(residues) if valid[row]}
    if len(rows) != sum(valid):
        raise ValueError(f"{path}: ambiguous residue_index")
    pairs, mapped, seen = [], [], set()
    with path.open(newline="") as f:
        for line, fields in enumerate(csv.reader(f), 1):
            try:
                i, j, length = map(int, fields)
                key = tuple(sorted((i, j)))
                if length != len(sequence) or i == j or key in seen:
                    raise ValueError("length mismatch, self-pair or duplicate")
                for res in (i, j):
                    if (not 0 <= res < length or sequence[res] != "C" or res not in rows
                            or types[rows[res]] != rc.restype_order["C"]):
                        raise ValueError(f"expected a valid 0-based Cys at {res}")
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            pairs.append((i, j))
            mapped.append((rows[i], rows[j]))
            seen.add(key)
    if not pairs:
        raise ValueError(f"{path}: empty restraint list")
    return pairs, torch.tensor(mapped, device=batch["aatype"].device, dtype=torch.long)


def transform_msa_profile(msa_feat, valid, weight, bias):
    """Apply an elementwise affine transform to the final pass's cluster profile.

    Args:
        msa_feat (torch.Tensor): MSA features [S, L, 49, T] for S cluster
            rows, L residues and T model passes including the initial pass.
        valid (torch.Tensor): Boolean mask [S, L] selecting valid MSA entries.
        weight (torch.Tensor): Multiplicative coefficients [S, L, 23].
        bias (torch.Tensor): Additive coefficients [S, L, 23].

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Reassembled features [S, L, 49, T]
        and the resulting profile [S, L, 23]. Only channels 25 through 47
        at valid entries of the final pass receive the transform.
    """
    last = msa_feat[..., -1]
    base = last[..., 25:48]
    profile = torch.where(valid[..., None], weight * base + bias, base)
    last = torch.cat((last[..., :25], profile, last[..., 48:]), dim=-1)
    return torch.cat((msa_feat[..., :-1], last.unsqueeze(-1)), dim=-1), profile


def ss_distance_loss(positions, mask, rows, target_distance):
    """Measure sulfur–sulfur distances and their mean squared target error.

    Args:
        positions (torch.Tensor): Atom37 coordinates [L, 37, 3] in angstroms.
        mask (torch.Tensor): Atom presence flags [L, 37] for L residue rows.
        rows (torch.Tensor): Integer coordinate-row pairs [P, 2] for P restraints.
        target_distance (float): Reference SG–SG distance in angstroms.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Scalar mean squared error in
        squared angstroms and distances [P] in angstroms, in restraint order.

    Raises:
        ValueError: A restrained residue has no SG coordinate.
        FloatingPointError: The mean squared error is nonfinite.
    """
    if not mask[rows, SG].bool().all():
        raise ValueError("A restrained cysteine has no SG coordinate")
    left, right = rows.unbind(-1)
    distances = torch.linalg.vector_norm(positions[left, SG] - positions[right, SG], dim=-1)
    loss = (distances - target_distance).square().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite SG distance loss")
    return loss, distances


def parameter_digest(network):
    """Hash the model's named parameters to check that inference preserves them.

    Args:
        network (torch.nn.Module): Model whose parameters are read in iteration order.

    Returns:
        str: SHA-256 hex digest over parameter names and contiguous tensor bytes.
    """
    digest = hashlib.sha256()
    for name, parameter in network.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def record_pairs(writer, stage, iteration, pairs, distances, args):
    """Write one CSV row per restraint for an evaluated structure.

    Args:
        writer (csv.writer): Destination for the pair records.
        stage (str): Evaluation stage recorded in each row.
        iteration (int): Profile iteration associated with the structure.
        pairs (list[tuple[int, int]]): Zero-based FASTA positions in CSV order.
        distances (torch.Tensor): One measured SG–SG distance per pair, in angstroms.
        args (SimpleNamespace): Supplies target_distance for the record and
            success_distance for the inclusive pass threshold, both in angstroms.
    """
    for (i, j), distance in zip(pairs, distances.detach().tolist()):
        writer.writerow((stage, iteration, i, j, args.target_distance, distance,
                         distance <= args.success_distance))


def step_profile(optimizer, weight, bias, loss):
    """Backpropagate the distance loss and update the profile parameters once.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer configured for weight and bias.
        weight (torch.nn.Parameter): Profile weights [S, L, 23] for S rows
            of the MSA and L residue positions.
        bias (torch.nn.Parameter): Profile biases with the same shape as weight.
        loss (torch.Tensor): Scalar distance loss connected to both parameters.

    Returns:
        list[float]: Gradient norms for weight and bias, followed by their
        respective parameter-change norms.

    Raises:
        RuntimeError: Either parameter has no gradient after backpropagation.
        FloatingPointError: A gradient or parameter-change norm is nonfinite.
    """
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norms = []
    previous = []
    for name, parameter in (("W", weight), ("B", bias)):
        if parameter.grad is None:
            raise RuntimeError(f"Missing {name} gradient")
        norm = parameter.grad.norm().item()
        if not math.isfinite(norm):
            raise FloatingPointError(f"Invalid {name} gradient norm: {norm}")
        norms.append(norm)
        previous.append(parameter.detach().clone())
    optimizer.step()
    with torch.no_grad():
        changes = [(p - old).norm().item() for p, old in zip((weight, bias), previous)]
    if not all(math.isfinite(delta) for delta in changes):
        raise FloatingPointError(f"Invalid W/B updates: {changes}")
    return norms + changes


@torch.enable_grad()
def optimize_one(network, cfg, batch, raw, args, target, outdir, to_protein):
    """Select an MSA profile using unrelaxed predictions, then relax its structure.

    Args:
        network (AlphaFold): Frozen monomer model in evaluation mode.
        cfg (ConfigDict): Model configuration supplying the relaxation settings.
        batch (dict[str, torch.Tensor]): Monomer features including msa_feat
            [S, L, 49, T], for S MSA rows, L residue rows and T model passes.
        raw (dict): Raw features containing the FASTA sequence as bytes and
            the encoded MSA with the query sequence in its first row.
        args (SimpleNamespace): Supplies restraints_root, optimizer,
            learning_rate_w, learning_rate_b, target_distance, success_distance,
            max_iterations and save_interval.
        target (str): Example identifier used to locate its restraint CSV.
        outdir (Path): Existing working directory for iteration metrics, profile
            tensors, structures and run metadata.
        to_protein (Callable): Converts one prediction dictionary into an
            unrelaxed protein.Protein for serialization and relaxation.

    Returns:
        dict: Run summary including the minimum pre-relaxation MSE in squared
        angstroms, best and selected iterations, last iteration, stop reason,
        number of model evaluations and relaxation completion flag.

    Raises:
        ValueError: Feature shape, query alignment, cysteine restraints or
            model state fails validation.
        AssertionError: The identity-profile prediction differs from the
            reference beyond the coordinate or mask tolerances.
        FloatingPointError: A distance loss, gradient norm or update is nonfinite.
        RuntimeError: A forward-pass, parameter or residue-identity check fails.

    Notes:
        Iteration zero evaluates the identity transform. Gradients flow through
        the final model pass into the profile weights and biases. The first
        candidate satisfying every distance threshold is selected. If none
        succeeds within max_iterations updates, the lowest-loss candidate is
        selected. Distances measured after relaxation do not affect selection.
    """
    msa = batch["msa_feat"]
    if msa.ndim != 4 or msa.shape[-2] != 49:
        raise ValueError(f"Expected monomer msa_feat[S,L,49,R+1], got {msa.shape}")
    valid = batch["msa_mask"][..., -1].bool()
    base = msa[..., 25:48, -1]
    sequence = raw["sequence"][0].decode()
    query_ids = [rc.HHBLITS_AA_TO_ID[aa] for aa in sequence]
    if raw["msa"][0].tolist() != query_ids:
        raise ValueError(f"{target}: alignment query differs from FASTA")
    csv_path = Path(args.restraints_root) / target / f"{target}.csv"
    pairs, rows = load_restraints(csv_path, sequence, batch)

    if network.training or any(p.requires_grad for p in network.parameters()):
        raise ValueError("Profile optimization requires a frozen model in eval mode")
    model_digest = parameter_digest(network)
    weight = torch.nn.Parameter(torch.ones_like(base))
    bias = torch.nn.Parameter(torch.zeros_like(base))
    optimizer_cls = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[args.optimizer]
    optimizer = optimizer_cls([{"params": [weight], "lr": args.learning_rate_w},
                               {"params": [bias], "lr": args.learning_rate_b}])

    vanilla = run_model(network, batch, target, str(outdir))
    reference = vanilla["final_atom_positions"]
    atom_mask = vanilla["final_atom_mask"]
    ref_loss, ref_dist = ss_distance_loss(reference, atom_mask, rows, args.target_distance)
    (outdir / "vanilla_unrelaxed.pdb").write_text(protein.to_pdb(to_protein(vanilla)))
    del vanilla
    best_loss = math.inf
    best_iteration = 0
    with (outdir / "iterations.csv").open("w", newline="") as scores, (
            outdir / "pair_distances.csv").open("w", newline="") as pair_file:
        metrics = csv.writer(scores)
        details = csv.writer(pair_file)
        metrics.writerow(("stage", "iteration", "mse_A2", "successful_pairs", "total_pairs",
                          "ca_rmsd_A", "W_grad_norm", "B_grad_norm", "W_step_norm", "B_step_norm"))
        details.writerow(("stage", "iteration", "i_0based", "j_0based", "target_A", "distance_A", "success"))
        metrics.writerow(("vanilla", 0, ref_loss.item(), (ref_dist <= args.success_distance).sum().item(),
                          len(pairs), 0, None, None, None, None))
        record_pairs(details, "vanilla", 0, pairs, ref_dist, args)

        for iteration in range(args.max_iterations + 1):
            features, profile = transform_msa_profile(msa, valid, weight, bias)
            if iteration == 0 and not torch.equal(features, msa):
                raise RuntimeError("Identity transform changed input msa_feat")
            out = network(dict(batch, msa_feat=features))
            passes = int(out["num_recycles"].item())
            if passes != msa.shape[-1]:
                raise RuntimeError("Model did not evaluate the transformed final recycle")
            xyz = out["final_atom_positions"]
            mask = out["final_atom_mask"]
            loss, distances = ss_distance_loss(xyz, mask, rows, args.target_distance)
            loss_value = loss.item()
            successes = (distances <= args.success_distance).sum().item()
            converged = successes == len(pairs)
            last = converged or iteration == args.max_iterations
            improved = loss_value < best_loss
            with torch.no_grad():
                if iteration == 0:
                    torch.testing.assert_close(mask, atom_mask, rtol=0, atol=0)
                    exists = mask.bool()
                    initial_error = (xyz[exists] - reference[exists]).abs().max().item()
                    torch.testing.assert_close(xyz[exists], reference[exists], rtol=1e-5, atol=1e-3)
                _, rmsd = superimpose(reference[:, CA], xyz.detach()[:, CA], mask[:, CA])
                save_current = iteration % args.save_interval == 0
                if improved or converged or save_current:
                    current_protein = to_protein(out)
                    pdb = protein.to_pdb(current_protein)
                    if save_current:
                        (outdir / f"iter_{iteration:03d}_unrelaxed.pdb").write_text(pdb)
                    if improved:
                        best_loss, best_iteration = loss_value, iteration
                        (outdir / "best_unrelaxed.pdb").write_text(pdb)
                    if improved or converged:
                        selected_protein = current_protein
                        selected = dict(W=weight.detach().to("cpu", copy=True),
                                        B=bias.detach().to("cpu", copy=True),
                                        M_opt=profile.detach().to("cpu", copy=True))
                        selected_iteration = iteration

            record_pairs(details, "optimization", iteration, pairs, distances, args)
            update = [None] * 4 if last else step_profile(optimizer, weight, bias, loss)
            metrics.writerow(("optimization", iteration, loss_value, successes, len(pairs),
                              rmsd.item(), *update))
            scores.flush()
            pair_file.flush()
            log.info("[%s] iteration %d MSE %.6f, pairs %d/%d", target, iteration,
                     loss_value, successes, len(pairs))
            del out, xyz, loss, distances, profile, features
            if last:
                break

        if parameter_digest(network) != model_digest or any(p.grad is not None for p in network.parameters()):
            raise RuntimeError("OpenFold parameter verification failed")
        (outdir / "optimized_unrelaxed.pdb").write_text(protein.to_pdb(selected_protein))
        torch.save(dict(M0=base.cpu().contiguous(), mask=valid.cpu(), cycle=passes - 1,
                        iteration=selected_iteration, **selected), outdir / "profiles.pt")
        relax_protein(cfg, str(msa.device), selected_protein, str(outdir), "optimized")
        relaxed = protein.from_pdb_string((outdir / "optimized_relaxed.pdb").read_text())
        if (relaxed.residue_index.tolist() != selected_protein.residue_index.tolist()
                or relaxed.aatype.tolist() != selected_protein.aatype.tolist()):
            raise RuntimeError("Relaxation changed residue numbering or identity")
        coords = torch.as_tensor(relaxed.atom_positions)
        mask_cpu = torch.as_tensor(relaxed.atom_mask)
        relaxed_loss, relaxed_dist = ss_distance_loss(coords, mask_cpu, rows.cpu(), args.target_distance)
        _, relaxed_rmsd = superimpose(reference[:, CA].cpu(), coords[:, CA].float(), mask_cpu[:, CA])
        record_pairs(details, "relaxed", selected_iteration, pairs, relaxed_dist, args)
        metrics.writerow(("relaxed", selected_iteration, relaxed_loss.item(),
                          (relaxed_dist <= args.success_distance).sum().item(), len(pairs),
                          relaxed_rmsd.item(), None, None, None, None))

    summary = dict(target=target, output_dir=str(outdir.resolve()), best_iteration=best_iteration,
                   best_mse=best_loss, selected_iteration=selected_iteration, last_iteration=iteration,
                   stop_reason="all_pairs_satisfied" if converged else "max_iterations",
                   forward_count=iteration + 2, relaxed=True)
    configuration = {
        **vars(args),
        "device": str(msa.device),
        "profile_shape": list(base.shape),
        "dtype": str(msa.dtype),
        "forward_passes_per_evaluation": passes,
        "model_parameter_sha256": model_digest,
        "initial_max_abs_error_A": initial_error,
        "restraints": str(csv_path.resolve()),
        "torch_version": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "run": summary,
    }
    (outdir / "config.json").write_text(json.dumps(configuration, default=str, indent=2) + "\n")
    marker = outdir / "complete.json"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(marker)
    return summary
