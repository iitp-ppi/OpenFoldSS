# Native extension build adapted from OpenFold setup.py.
# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Licensed under the Apache License, Version 2.0.
import os
from pathlib import Path

from setuptools import find_packages, setup
import torch
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension, CUDA_HOME

checkpoint = Path(__file__).parent / "src/openfoldss/assets/finetuning_no_templ_2.pt"
if not checkpoint.is_file() or checkpoint.stat().st_size != 373226022:
    raise RuntimeError("The bundled checkpoint is incomplete. Run 'git lfs pull' in the checkout before installing.")

source = Path("src/msa_optimize_openfold/utils/kernel/csrc")
mode = os.environ.get("OPENFOLDSS_BUILD", "auto")
if mode not in {"cpu", "cuda", "auto"}:
    raise ValueError("OPENFOLDSS_BUILD must be cpu, cuda or auto")
has_toolkit = CUDA_HOME is not None and torch.version.cuda is not None
if mode == "cuda" and not has_toolkit:
    raise RuntimeError("CUDA build requires a CUDA-enabled torch and CUDA toolkit")
cuda = has_toolkit and mode != "cpu"
native = CUDAExtension if cuda else CppExtension
macros = ["-DVERSION_GE_1_1", "-DVERSION_GE_1_3", "-DVERSION_GE_1_5"]
flags = {"cxx": ["-O3"] + macros}
if cuda:
    flags["nvcc"] = ["-O3", "--use_fast_math", *macros, "-std=c++17", "-maxrregcount=50",
                     "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "--expt-relaxed-constexpr", "--expt-extended-lambda"]
kernel = "softmax_cuda_kernel.cu" if cuda else "softmax_cuda_stub.cpp"
setup(
    packages=find_packages("src") + ["openfoldss.inputs"],
    ext_modules=[native("msa_optimize_openfold.attn_core_inplace_cuda",
                        [str(source / "softmax_cuda.cpp"), str(source / kernel)],
                        extra_compile_args=flags)],
    cmdclass={"build_ext": BuildExtension},
)
