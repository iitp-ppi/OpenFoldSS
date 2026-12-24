"""Command line entry point."""
import argparse
from .inference import EXAMPLE, run_inference


def main():
    """Run the bundled example with options from the command line.

    Print one absolute PDB path per line, with the relaxed OpenFold baseline
    first and the relaxed OpenfoldSS prediction second. Options and inference
    errors follow openfoldss.run_inference.

    Raises:
        SystemExit: Argument parsing displays help or rejects invalid arguments.
    """
    p = argparse.ArgumentParser(description="Generate a relaxed OpenFold/OpenfoldSS PDB pair.")
    p.add_argument("--checkpoint", help="Override the bundled OpenFold checkpoint")
    p.add_argument("--stereo-chemical-props", help="Override the bundled OpenFold stereochemistry table")
    p.add_argument("--target", choices=[EXAMPLE], default=EXAMPLE)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--device", help="cpu or cuda:N (default: detect automatically)")
    p.add_argument("--max-recycling-iters", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-iterations", type=int, default=100)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--learning-rate-w", type=float, default=1.0)
    p.add_argument("--learning-rate-b", type=float, default=0.05)
    p.add_argument("--target-distance", type=float, default=2.05)
    p.add_argument("--success-distance", type=float, default=3.0)
    for path in run_inference(**vars(p.parse_args())):
        print(path)
