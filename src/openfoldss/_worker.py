"""Isolated process for the two reference inference paths."""
import functools
import hashlib
from importlib import resources
import json
import logging
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from msa_optimize_openfold.data import data_pipeline, feature_pipeline
from msa_optimize_openfold.np import residue_constants
from msa_optimize_openfold.profile_optimization import optimize_one
from msa_optimize_openfold.utils.script_utils import relax_protein, run_model

from ._model import load_model, prediction_to_protein
from .inference import EXAMPLE


def seed_inputs(seed):
    """Seed the Python, NumPy and PyTorch random generators in this process.

    Args:
        seed (int): Integer seed accepted by all three generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(args, device, optimize):
    """Process the bundled inputs and write one relaxed prediction to scratch.

    Args:
        args (SimpleNamespace): Options serialized by run_inference, including
            the target, checkpoint, random seed and recycling limit.
        device (torch.device): Device for model parameters and feature tensors.
        optimize (bool): If true, use the target's disulfide restraints to
            optimize the MSA profile and relax the selected structure. If
            false, predict and relax the baseline using the original profile.

    Raises:
        FileExistsError: The branch's working directory already exists.
        RuntimeError: The counted optimization forwards disagree with the
            number of evaluated candidates plus the reference forward.

    Notes:
        Creates either the baseline or optimization directory in the current
        working directory. Each branch resets the seed before feature processing.
    """
    preset = "finetuning_no_templ"
    inputs = Path(resources.files("openfoldss.inputs"))
    sample = inputs / args.target
    work = Path("optimization" if optimize else "baseline")
    work.mkdir()
    torch.set_float32_matmul_precision("highest" if optimize else "high")
    seed_inputs(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    network, cfg = load_model(args.checkpoint, preset, device, args.max_recycling_iters, optimize)
    # Preserve the research input directory's traversal order across wheel installations.
    processor = data_pipeline.DataPipeline(None, alignment_filenames=(
        "uniref90_hits.sto", "mgnify_hits.sto", "bfd_uniclust_hits.a3m"))
    features = feature_pipeline.FeaturePipeline(cfg.data)
    raw = processor.process_fasta(str(sample / f"{args.target}.fasta"), alignment_dir=str(sample / "msa"))
    seed_inputs(args.seed)
    processed = features.process_features(raw, mode="predict")
    batch = {key: torch.as_tensor(value, device=device) for key, value in processed.items()}
    to_protein = functools.partial(prediction_to_protein, batch=batch, raw=raw,
                                   feature_processor=features, preset=preset)
    if optimize:
        args.restraints_root = str(inputs)
        args.save_interval = 1
        forwards = 0

        def count_forward(module, inputs, output):
            nonlocal forwards
            forwards += 1

        with network.register_forward_hook(count_forward):
            result = optimize_one(network, cfg, batch, raw, args, args.target, work, to_protein)
        if forwards != result["last_iteration"] + 2:
            raise RuntimeError("Unexpected number of model evaluations")
    else:
        out = run_model(network, batch, args.target, str(work))
        relax_protein(cfg, str(device), to_protein(out), str(work), args.target)


def main():
    """Read run options as JSON from stdin and execute both inference branches.

    Validate the bundled target and stereochemistry table, select the device,
    then run the baseline and profile-optimized predictions in that order.

    Raises:
        ValueError: The target identifier or the table checksum is unexpected.
    """
    logging.basicConfig(level=logging.INFO)
    args = SimpleNamespace(**json.load(sys.stdin))
    if args.target != EXAMPLE:
        raise ValueError(f"Expected bundled example {EXAMPLE}")
    table = Path(os.environ["OPENFOLDSS_STEREO_CHEMICAL_PROPS"])
    if hashlib.sha256(table.read_bytes()).hexdigest() != "24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451":
        raise ValueError("Stereochemistry table differs from the reference file.")
    residue_constants.load_stereo_chemical_props()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    predict(args, device, optimize=False)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    predict(args, device, optimize=True)


if __name__ == "__main__":
    main()
