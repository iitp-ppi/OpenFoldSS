# OpenFoldSS

**Protein Structure Prediction with Disulfide Bond-Guided MSA Optimization**

## Overview

OpenFoldSS uses disulfide bond restraints to guide protein structure prediction
through multiple sequence alignment (MSA) profile optimization. It compares a
standard OpenFold prediction with a restraint-guided prediction for the same
protein chain.

Both predictions use the OpenFold `finetuning_no_templ` monomer preset and the
same frozen checkpoint. The released runner supports the bundled `7w8e_A`
example and produces two Amber-relaxed PDB files.

**How it works**

1. **Input preparation** — load the protein sequence, precomputed MSAs, and
   cysteine residue pairs defining the disulfide restraints.
2. **Baseline prediction** — predict the structure using the original MSA
   features and apply Amber relaxation.
3. **MSA profile optimization** — adjust the MSA cluster profile used in the
   final recycling pass by minimizing the mean squared deviation between
   predicted SG–SG distances and a target distance (2.05 Å). Model weights
   remain frozen.
4. **Structure selection and relaxation** — select the first candidate satisfying
   all restraint thresholds (3.0 Å by default), or the candidate with the lowest
   loss if the update limit is reached. Selection uses unrelaxed distances;
   Amber relaxation is applied to the selected structure.

## Requirements

The following GPU environment successfully completed the full default-parameter
inference on the bundled example:

| Component | Verified version / configuration |
|-----------|----------------------------------|
| Platform | Linux x86-64 |
| GPU | NVIDIA H100 PCIe (compute capability 9.0) |
| NVIDIA driver | 580.95.05 |
| Python | 3.10.22 |
| PyTorch | 2.5.0+cu121 |
| CUDA Toolkit / nvcc | 12.1 / 12.1.66 |
| C/C++ compiler | GCC/G++ 11 |
| OpenMM | 8.1.2 |
| Conda CUDA version / NVRTC | 12.1 / 12.1.105 |
| PDBFixer | 1.9 |
| NumPy | 1.26.4 |
| setuptools | 80.9.0 |

Conda and Git LFS are required for the installation below. A compatible CUDA
Toolkit with `nvcc` must be available for the GPU build. The OpenMM/CUDA and
setuptools/PDBFixer version constraints avoid compatibility issues observed
during testing. H100 is the tested GPU, not a minimum hardware requirement.

The version combination was tested successfully; the consolidated installation
commands below have not yet been independently rerun from a clean environment.

## Installation

### 1. Create the GPU environment

```bash
conda create -n openfoldss -c conda-forge \
  python=3.10.22 pip git git-lfs cxx-compiler wheel ninja \
  openmm=8.1.2 pdbfixer=1.9 numpy=1.26.4 \
  cuda-version=12.1 cuda-nvrtc=12.1.105 setuptools=80.9.0

conda activate openfoldss

python -m pip install torch==2.5.0 \
  --index-url https://download.pytorch.org/whl/cu121
```

### 2. Clone and install

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/iitp-ppi/OpenFoldSS.git
cd OpenFoldSS
git lfs install --local
git lfs pull
git lfs fsck

# Example paths for CUDA 12.1 and GCC/G++ 11
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export TORCH_CUDA_ARCH_LIST="9.0"

OPENFOLDSS_BUILD=cuda MAX_JOBS=2 \
  python -m pip install --no-build-isolation .

python -m pip check
openfoldss --help
```

Adjust CUDA and compiler paths to match your server. The architecture value
`9.0` is for H100; use the appropriate compute capability on other GPUs.

## Usage

### Command Line

```bash
# Check PyTorch GPU availability and OpenMM CUDA force computation
CUDA_VISIBLE_DEVICES=0 python -c "import torch; assert torch.cuda.is_available()"
CUDA_VISIBLE_DEVICES=0 python -m openmm.testInstallation

# Run both predictions with default parameters
CUDA_VISIBLE_DEVICES=0 openfoldss --target 7w8e_A \
  --device cuda:0 --output-dir outputs
```

Select an available physical GPU via `CUDA_VISIBLE_DEVICES`. The OpenMM test
must report successful CUDA force computation before GPU inference.

The default settings use 3 additional recycling passes and up to 100 profile
updates. Specify a fresh output directory for each run.

### Python API

```python
from openfoldss import run_inference

baseline, optimized = run_inference(
    target="7w8e_A",
    device="cuda:0",
    output_dir="outputs_python",
)
```

The [tutorial notebook](examples/OpenfoldSS_Tutorial.ipynb) provides a guided
CPU prediction and SG–SG distance comparison.

## Input/Output Formats

### Inputs

The bundled example is located in `inputs/7w8e_A/`:

- **Sequence** — `7w8e_A.fasta`, a single-chain FASTA record (69 residues).
- **MSA** — `msa/uniref90_hits.sto`, `msa/mgnify_hits.sto`, and
  `msa/bfd_uniclust_hits.a3m`. The first encoded MSA row must match the FASTA query.
- **Disulfide restraints** — `7w8e_A.csv`, a headerless CSV of four cysteine pairs
  in the format `i,j,sequence_length` (zero-based residue indices).

### Outputs

```text
outputs/7w8e_A/
├── 7w8e_A_openfold_relaxed.pdb      # OpenFold baseline
└── 7w8e_A_openfoldSS_relaxed.pdb    # Restraint-guided prediction
```

## Weights

Both prediction branches use the packaged OpenFold checkpoint and
stereochemistry reference table in `src/openfoldss/assets/`:

- `finetuning_no_templ_2.pt` — OpenFold model weights (373,226,022 bytes).
- `stereo_chemical_props.txt` — reference bond lengths and angles.

The checkpoint is downloaded through Git LFS. If installation reports an
incomplete checkpoint, run `git lfs pull` and verify the file size.
[OpenFold parameters](https://openfold.readthedocs.io/en/latest/OpenFold_Parameters.html)
· [Asset provenance](THIRD_PARTY_NOTICES.md)

## Project Structure

```text
OpenFoldSS/
├── src/
│   ├── openfoldss/              # Public API, CLI, inference worker
│   │   └── assets/              # Checkpoint and reference table
│   └── msa_optimize_openfold/   # OpenFold engine and MSA optimization
├── examples/                   # Jupyter Notebook tutorial
├── inputs/7w8e_A/               # FASTA, MSAs and restraint CSV
├── tests/                      # Inference and optimization tests
├── licenses/                   # Third-party license texts
├── .gitattributes              # Git LFS configuration
├── pyproject.toml
├── setup.py
├── THIRD_PARTY_NOTICES.md
└── README.md
```

## License

The project-level OpenFoldSS license and redistribution terms for the bundled
example inputs and stereochemistry table are pending confirmation. OpenFold
source code is distributed under Apache 2.0, and the bundled OpenFold parameters
under CC BY 4.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and
[license texts](licenses/) for details.
