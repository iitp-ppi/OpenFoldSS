# OpenfoldSS

## Overview

OpenfoldSS predicts two structures for the same protein chain so you can compare an OpenFold baseline with a prediction guided by disulfide restraints. A single command runs both predictions on the bundled `7w8e_A` example and saves two Amber-relaxed PDB files. The package includes the inference engine, model weights, stereochemistry table and example inputs.

## Model Description

Both predictions use the OpenFold `finetuning_no_templ` monomer preset and the same frozen checkpoint. The baseline uses the multiple sequence alignment (MSA) as preprocessed. OpenfoldSS adjusts the MSA cluster profile used in the final recycling pass, using the supplied cysteine pairs to score each candidate structure. The public runner accepts the bundled `7w8e_A` target.

## How It Works

1. **Prepare the inputs.** Read the single-chain FASTA and three precomputed alignments. For OpenfoldSS, map the cysteine positions in the restraint CSV to coordinate rows in the model input.
2. **Predict the baseline.** Run OpenFold with the original features and relax the prediction with Amber.
3. **Optimize the profile.** Start with the original profile. For each candidate, predict coordinates and measure the distance between the two sulfur atoms (SG) in each restrained pair. Backpropagate the mean squared deviation from the target distance to update the profile weights and biases. The model parameters stay frozen.
4. **Select and relax.** Select the first candidate whose pairs all meet the distance threshold. If the update limit is reached first, select the candidate with the lowest mean squared deviation. Selection uses the **unrelaxed** distances. Relax the selected structure and save it alongside the baseline.

## Requirements

The installation below targets Linux. It uses Python 3.10, PyTorch 2.5.0, a C++ compiler, setuptools, wheel, OpenMM and PDBFixer. Git LFS retrieves the checkpoint with the checkout. The packaged engine and precomputed alignments let you run the example without installing OpenFold separately or downloading an MSA search database.

Package metadata requires Python 3.10 or later and PyTorch `>=2.5,<2.6`. pip resolves the other Python dependencies, including NumPy, SciPy, Biopython, ml-collections, dm-tree, modelcif 0.7 and absl-py. [Package metadata](pyproject.toml)

## Installation

For your first CPU run, follow steps 1–4 in the same terminal. On subsequent runs, activate the installed environment and go directly to step 4.

### 1. Create the Conda environment and install PyTorch

Start in a terminal with Conda available. If you already have an environment with these dependencies and build tools, activate it and continue to step 2.

```bash
conda create -n openfoldss -c conda-forge \
  python=3.10 pip openmm pdbfixer cxx-compiler git git-lfs \
  "setuptools>=68" wheel

conda activate openfoldss

python -m pip install torch==2.5.0 \
  --index-url https://download.pytorch.org/whl/cpu
```

### 2. Clone the repository and retrieve the checkpoint

Copy the repository's HTTPS URL from **Code** on GitHub and substitute it for `<repository-url>`. Run these commands from the directory where you want the checkout.

```bash
git lfs install
git clone "<repository-url>" openfoldSS
cd openfoldSS
git lfs pull
```

### 3. Install the package in the active environment

Run these commands from the checkout root, alongside `pyproject.toml`.

```bash
OPENFOLDSS_BUILD=cpu python -m pip install --no-build-isolation .
openfoldss --help
```

The dot tells pip to install this checkout. During installation, pip invokes the build defined in `setup.py`, which checks that the checkpoint has the expected size and compiles the native attention extension. The CPU setting selects the C++ build. Build isolation is disabled so the compiler uses PyTorch from the active environment. The installation makes both the `openfoldss` command and the Python import available.

### 4. Run the bundled example

```bash
openfoldss --device cpu --output-dir outputs
```

The command prints two absolute paths when it finishes, baseline first. Each run needs a fresh target directory. To repeat the example in a new terminal, use `conda activate openfoldss` and choose another output root, such as `--output-dir outputs_run2`.

### GPU installation

For a GPU environment, install CUDA-enabled PyTorch in step 1 and provide a compatible CUDA toolkit with its compiler and an OpenMM CUDA platform. For example, the PyTorch 2.5.0 CUDA 12.4 wheel uses the command below. Then clone as in step 2 and use the CUDA build and device commands in place of steps 3 and 4. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
# From the checkout root, with the CUDA environment active
OPENFOLDSS_BUILD=cuda python -m pip install --no-build-isolation .
openfoldss --device cuda:0 --output-dir outputs_gpu
```

When building without a visible GPU, set PyTorch's `TORCH_CUDA_ARCH_LIST` for the destination GPU. The CPU and GPU routes use the same prediction, profile selection and relaxation steps. The seed defaults to 42 for Python, NumPy and PyTorch. It does not guarantee identical coordinates across hardware. End-to-end verification so far covers CPU with reduced recycling and iteration limits. The full default run and GPU execution remain unverified.

## Usage

### Command Line

Step 4 runs both predictions with their default settings. For a shorter CPU run that allows at most one profile update, use a different output directory. Reducing these limits can change the selected structure.

```bash
openfoldss --target 7w8e_A --device cpu --max-recycling-iters 0 \
  --max-iterations 1 --output-dir outputs_short
```

### Python API

Use the Python interpreter from the environment where you installed the package. The call reads the installed example inputs and returns two `pathlib.Path` objects in the same order as the CLI.

```python
from openfoldss import run_inference

baseline_pdb, openfoldss_pdb = run_inference(device="cpu", output_dir="outputs_python")
print(baseline_pdb)
print(openfoldss_pdb)
```

### Jupyter Notebook

The [OpenfoldSS tutorial](examples/OpenfoldSS_Tutorial.ipynb) runs a short CPU prediction and plots the cysteine sulfur distances measured from both relaxed PDBs. After installing OpenfoldSS, run these commands from the checkout root in the same environment.

```bash
python -m pip install jupyterlab matplotlib
python -m jupyterlab examples/OpenfoldSS_Tutorial.ipynb
```

Select a kernel backed by that environment. For a default-parameter run in your own notebook, use the cell below and choose another output root when rerunning it.

```python
from openfoldss import run_inference

baseline, optimized = run_inference(device="cpu", output_dir="outputs_notebook")
baseline, optimized
```

### Parameters

The CLI and Python API share these options. The iteration limits must be nonnegative. Learning rates and distances must be positive and finite.

| CLI option | Python argument | Default | Meaning |
| --- | --- | --- | --- |
| `--target` | `target` | `7w8e_A` | Bundled example identifier and output subdirectory. |
| `--output-dir` | `output_dir` | `outputs` | Parent of the result directory, relative to the working directory unless absolute. |
| `--device` | `device` | `None` | Automatically select `cuda:0` when CUDA is available, otherwise `cpu`. |
| `--checkpoint` | `checkpoint` | `None` | Use the packaged weights, or supply a compatible checkpoint path. |
| `--stereo-chemical-props` | `stereo_chemical_props` | `None` | Use the reference table resolved as described under Weights, or pass its path. |
| `--seed` | `seed` | `42` | Seed reset in each prediction branch before feature processing. |
| `--max-recycling-iters` | `max_recycling_iters` | `3` | Additional model passes after the initial pass in each prediction. |
| `--max-iterations` | `max_iterations` | `100` | Maximum profile updates. Zero still evaluates the initial profile. |
| `--optimizer` | `optimizer` | `adam` | Profile optimizer, either `adam` or `sgd`. |
| `--learning-rate-w` | `learning_rate_w` | `1.0` | Learning rate for multiplicative profile weights. |
| `--learning-rate-b` | `learning_rate_b` | `0.05` | Learning rate for additive profile biases. |
| `--target-distance` | `target_distance` | `2.05` | SG–SG distance in Å used to calculate the loss. |
| `--success-distance` | `success_distance` | `3.0` | Stop when every restrained SG–SG distance is at or below this value in Å, before relaxation. |

## Input/Output Formats

### Inputs

The installer packages the contents of `inputs/` as `openfoldss.inputs`. The runner locates them from any working directory. Paths below are relative to [inputs/7w8e_A/](inputs/7w8e_A/).

| Input | Format and use |
| --- | --- |
| `7w8e_A.fasta` | One FASTA record containing the 69-residue query. |
| `msa/uniref90_hits.sto`, `msa/mgnify_hits.sto`, `msa/bfd_uniclust_hits.a3m` | Two Stockholm alignments and one A3M alignment, read in the order shown. The first encoded MSA row must match the FASTA query for optimization. |
| `7w8e_A.csv` | Headerless CSV containing four cysteine pairs. Each row is `i,j,sequence_length`. For example, `9,57,69` identifies FASTA positions 9 and 57 counting from zero in a sequence of 69 residues. |

### Outputs

With `--output-dir outputs`, a successful run creates the following pair. Intermediate structures, profiles and optimization logs written to disk live in a temporary working directory. If `outputs/7w8e_A/` already exists, the runner raises `FileExistsError`.

```text
outputs/7w8e_A/
├── 7w8e_A_openfold_relaxed.pdb      # OpenFold baseline
└── 7w8e_A_openfoldSS_relaxed.pdb    # OpenfoldSS selected prediction
```

## Weights

Both branches load the same checkpoint. Git LFS supplies it in step 2, and step 3 installs it together with the table of reference bond lengths and angles used in stereochemical checks. A complete checkout supplies both files without individual downloads. [OpenFold parameters](https://openfold.readthedocs.io/en/latest/OpenFold_Parameters.html) · [Asset provenance](THIRD_PARTY_NOTICES.md)

| File in the checkout | SHA-256 |
| --- | --- |
| `src/openfoldss/assets/finetuning_no_templ_2.pt` | `400e1d95a41203633925b0d009e91371617a7123107acceb3ca07e278c3ee634` |
| `src/openfoldss/assets/stereo_chemical_props.txt` | `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451` |

If installation reports an incomplete checkpoint, run `git lfs pull` inside the checkout. The build expects 373,226,022 bytes. To select the packaged files explicitly, run the following from the checkout root.

```bash
openfoldss --device cpu --checkpoint src/openfoldss/assets/finetuning_no_templ_2.pt \
  --stereo-chemical-props src/openfoldss/assets/stereo_chemical_props.txt \
  --output-dir outputs_explicit
```

An explicit table path takes precedence over `OPENFOLDSS_STEREO_CHEMICAL_PROPS`, followed by the bundled table. The worker verifies the selected table against the checksum above.

## Project Structure

```text
openfoldSS/
├── examples/OpenfoldSS_Tutorial.ipynb  # Guided prediction and distance comparison
├── inputs/7w8e_A/           # FASTA, precomputed MSAs and restraint CSV
├── src/
│   ├── openfoldss/          # Public API, CLI and inference worker
│   │   └── assets/          # Model checkpoint and stereochemistry table
│   └── msa_optimize_openfold/  # OpenFold engine, profile optimization and relaxation
├── tests/                   # Inference API and profile optimization tests
├── licenses/                # Upstream code and parameter license texts
├── .gitattributes           # Git LFS tracking for the checkpoint
├── pyproject.toml           # Dependencies, packaged assets and CLI entry point
├── setup.py                 # Native extension build and checkpoint size check
├── THIRD_PARTY_NOTICES.md
└── README.md
```

## Documentation

To read the installed API's docstring, including parameter types, return values and exceptions, run the command below. The source docstrings also describe the shapes used for MSA features, model outputs and distance restraints. [Inference API](src/openfoldss/inference.py) · [Profile optimization](src/msa_optimize_openfold/profile_optimization.py)

```bash
python -m pydoc openfoldss.run_inference
```

## License

The project-level OpenfoldSS license and redistribution terms for the bundled example inputs and stereochemistry table are pending confirmation. The package includes the upstream Apache 2.0 license text for OpenFold code and the CC BY 4.0 license text accompanying the OpenFold parameters. [Third-party notices](THIRD_PARTY_NOTICES.md) · [License texts](licenses/)

## Citation

An OpenfoldSS-specific citation is pending. For the underlying OpenFold model, cite Ahdritz et al., “OpenFold: retraining AlphaFold2 yields new insights into its learning mechanisms and capacity for generalization,” *Nature Methods* 21, 1514–1524 (2024). [OpenFold paper](https://doi.org/10.1038/s41592-024-02272-z)

## Acknowledgements

OpenfoldSS uses code from OpenFold and AlphaFold. The native attention sources acknowledge FastFold and NVIDIA Apex. OpenStructure provides the reference stereochemistry table, and OpenMM and PDBFixer support structure preparation and relaxation. [Third-party notices and upstream sources](THIRD_PARTY_NOTICES.md)
