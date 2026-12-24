"""Run the bundled structure prediction example."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


EXAMPLE = "7w8e_A"
ASSETS = Path(__file__).resolve().parent / "assets"


def run_inference(
    checkpoint: str | Path | None = None,
    *,
    stereo_chemical_props: str | Path | None = None,
    target: str = EXAMPLE,
    output_dir: str | Path = "outputs",
    device: str | None = None,
    max_recycling_iters: int = 3,
    seed: int = 42,
    max_iterations: int = 100,
    optimizer: str = "adam",
    learning_rate_w: float = 1.0,
    learning_rate_b: float = 0.05,
    target_distance: float = 2.05,
    success_distance: float = 3.0,
) -> tuple[Path, Path]:
    """Predict and relax two structures for the bundled 7w8e_A example.

    Args:
        checkpoint (str or Path, optional): Model weights. The default (None)
            uses the packaged finetuning_no_templ_2.pt checkpoint for both runs.
        stereo_chemical_props (str or Path, optional): Reference stereochemistry
            table. The default (None) uses OPENFOLDSS_STEREO_CHEMICAL_PROPS
            if set, then falls back to the packaged stereo_chemical_props.txt.
            The worker verifies the contents against the reference checksum.
        target (str): Packaged input identifier. Only the default, "7w8e_A",
            is supported.
        output_dir (str or Path): Parent directory for the two PDB files.
            Defaults to "outputs" in the current working directory.
        device (str, optional): PyTorch device, e.g. "cpu" or "cuda:0".
            The default (None) selects cuda:0 when CUDA is available, else CPU.
        max_recycling_iters (int): Additional recycling passes after the first
            pass in each model evaluation. Defaults to 3.
        seed (int): Seed used by the worker for Python, NumPy and PyTorch.
            Defaults to 42.
        max_iterations (int): Maximum number of profile optimizer updates.
            The initial profile is also evaluated, even at zero. Defaults to 100.
        optimizer (str): Profile optimizer, either "adam" (default) or "sgd".
        learning_rate_w (float): Learning rate for profile weights. Defaults to 1.0.
        learning_rate_b (float): Learning rate for profile biases. Defaults to 0.05.
        target_distance (float): Target cysteine SG–SG distance in angstroms
            for the mean squared error. Defaults to 2.05.
        success_distance (float): Stop when every restrained SG–SG distance
            is at most this many angstroms before relaxation. Defaults to 3.0.

    Returns:
        tuple[Path, Path]: Absolute paths to the relaxed OpenFold baseline and
        the relaxed OpenfoldSS prediction, respectively, under output_dir/target.

    Raises:
        ValueError: The target or optimizer is unsupported, an iteration limit
            is negative, a rate or distance is nonpositive or nonfinite, or an
            asset path does not refer to a regular file.
        FileNotFoundError: A required asset path does not exist.
        FileExistsError: The target output directory already exists.
        subprocess.CalledProcessError: The inference worker exits with an error.
        RuntimeError: A worker output PDB is missing or empty after the run.

    Notes:
        Both runs read the bundled FASTA and MSA. OpenfoldSS also reads the
        disulfide restraints and differentiates the distance loss with respect
        to the MSA profile weights and biases. The model weights stay frozen.
        Intermediate predictions and optimizer state reside in a temporary
        directory for the lifetime of the run.

    Examples:
        >>> from openfoldss import run_inference
        >>> baseline_pdb, openfoldss_pdb = run_inference(output_dir="results")
    """
    if target != EXAMPLE:
        raise ValueError(f"The bundled example is {EXAMPLE}.")
    if max_recycling_iters < 0 or max_iterations < 0:
        raise ValueError("Recycling and iteration limits must be nonnegative.")
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be adam or sgd")
    if not all(math.isfinite(v) and v > 0 for v in
               (learning_rate_w, learning_rate_b, target_distance, success_distance)):
        raise ValueError("Learning rates and distances must be positive and finite.")
    table = (stereo_chemical_props or os.environ.get("OPENFOLDSS_STEREO_CHEMICAL_PROPS")
             or ASSETS / "stereo_chemical_props.txt")
    table = Path(table).expanduser().resolve(strict=True)
    weights = Path(checkpoint if checkpoint is not None else ASSETS / "finetuning_no_templ_2.pt")
    weights = weights.expanduser().resolve(strict=True)
    for required in (table, weights):
        if not required.is_file():
            raise ValueError(f"Expected a regular file at {required}")

    root = Path(output_dir).expanduser().resolve()
    destination = root / target
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose a fresh output directory.")
    names = (f"{target}_openfold_relaxed.pdb", f"{target}_openfoldSS_relaxed.pdb")
    options = dict(checkpoint=str(weights), target=target, device=device, seed=seed,
                   max_recycling_iters=max_recycling_iters, max_iterations=max_iterations,
                   optimizer=optimizer, learning_rate_w=learning_rate_w, learning_rate_b=learning_rate_b,
                   target_distance=target_distance, success_distance=success_distance)
    # The worker isolates PyTorch precision, RNG, GPU state and research intermediates.
    with tempfile.TemporaryDirectory(prefix="openfoldss-") as work:
        env = dict(os.environ, OPENFOLDSS_STEREO_CHEMICAL_PROPS=str(table))
        env.setdefault("TRITON_CACHE_DIR", str(Path(work) / ".triton"))
        subprocess.run([sys.executable, "-I", "-m", "openfoldss._worker"],
                       cwd=work, env=env, input=json.dumps(options), text=True, check=True)
        sources = (Path(work) / "baseline" / f"{target}_relaxed.pdb",
                   Path(work) / "optimization" / "optimized_relaxed.pdb")
        root.mkdir(parents=True, exist_ok=True)
        # Stage on the destination filesystem and publish the pair in one rename.
        with tempfile.TemporaryDirectory(dir=root, prefix=".publish-") as stage:
            pair = Path(stage) / target
            pair.mkdir()
            for source, name in zip(sources, names):
                if not source.is_file() or not source.stat().st_size:
                    raise RuntimeError(f"Missing relaxed PDB: {source.name}")
                shutil.copyfile(source, pair / name)
            pair.rename(destination)
    return destination / names[0], destination / names[1]
