# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
import time

import numpy
import torch

from msa_optimize_openfold.np import residue_constants, protein
from msa_optimize_openfold.np.relax import relax

logger = logging.getLogger(__name__)


def update_timings(timing_dict, output_file=os.path.join(os.getcwd(), "timings.json")):
    """
    Write dictionary of one or more run step times to a file
    """
    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            try:
                timings = json.load(f)
            except json.JSONDecodeError:
                logger.info(f"Overwriting non-standard JSON in {output_file}.")
                timings = {}
    else:
        timings = {}
    timings.update(timing_dict)
    with open(output_file, "w") as f:
        json.dump(timings, f)
    return output_file


def run_model(model, batch, tag, output_dir):
    """Evaluate an unmodified feature batch with gradient recording disabled.

    Args:
        model (AlphaFold): Configured structure prediction model.
        batch (dict[str, torch.Tensor]): Processed features with a final pass axis.
        tag (str): Identifier under which inference time is recorded.
        output_dir (str): Working directory for timings.json.

    Returns:
        dict: Model outputs including final atom coordinates, masks and pLDDT.

    Notes:
        The optimization branch uses this helper for its reference prediction.
        It calls the model directly when evaluating trainable MSA profiles.
    """
    with torch.no_grad():
        # Temporarily disable templates if there aren't any in the batch
        template_enabled = model.config.template.enabled
        model.config.template.enabled = template_enabled and any([
            "template_" in k for k in batch
        ])

        logger.info(f"Running inference for {tag}...")
        t = time.perf_counter()
        out = model(batch)
        inference_time = time.perf_counter() - t
        logger.info(f"Inference time: {inference_time}")
        update_timings({tag: {"inference": inference_time}}, os.path.join(output_dir, "timings.json"))

        model.config.template.enabled = template_enabled

    return out


def prep_output(out, batch, feature_dict, feature_processor, config_preset, multimer_ri_gap, subtract_plddt):
    """Convert final-pass features and coordinates into an unrelaxed protein.

    Args:
        out (dict): NumPy prediction arrays including pLDDT [L], atom37
            coordinates [L, 37, 3] and mask [L, 37] for L residues.
        batch (dict): Final-pass features. The residue_index array is updated
            in place to account for chain boundaries.
        feature_dict (dict): Raw residue indices and optional template metadata.
        feature_processor (FeaturePipeline): Supplies template and recycling
            settings for the structure metadata.
        config_preset (str): Preset name recorded in the structure remarks.
        multimer_ri_gap (int): Residue index gap used to identify chain breaks.
        subtract_plddt (bool): Store 100 minus pLDDT as the B factor when
            true. The example passes False to store pLDDT directly.

    Returns:
        protein.Protein: Unrelaxed structure with B factors and model metadata.
    """
    plddt = out["plddt"]

    plddt_b_factors = numpy.repeat(
        plddt[..., None], residue_constants.atom_type_num, axis=-1
    )

    if subtract_plddt:
        plddt_b_factors = 100 - plddt_b_factors

    # Prep protein metadata
    template_domain_names = []
    template_chain_index = None
    if feature_processor.config.common.use_templates and "template_domain_names" in feature_dict:
        template_domain_names = [
            t.decode("utf-8") for t in feature_dict["template_domain_names"]
        ]

        # This works because templates are not shuffled during inference
        template_domain_names = template_domain_names[
                                :feature_processor.config.predict.max_templates
                                ]

        if "template_chain_index" in feature_dict:
            template_chain_index = feature_dict["template_chain_index"]
            template_chain_index = template_chain_index[
                                   :feature_processor.config.predict.max_templates
                                   ]

    no_recycling = feature_processor.config.common.max_recycling_iters
    remark = ', '.join([
        f"no_recycling={no_recycling}",
        f"max_templates={feature_processor.config.predict.max_templates}",
        f"config_preset={config_preset}",
    ])

    # For multi-chain FASTAs
    ri = feature_dict["residue_index"]
    chain_index = (ri - numpy.arange(ri.shape[0])) / multimer_ri_gap
    chain_index = chain_index.astype(numpy.int64)
    cur_chain = 0
    prev_chain_max = 0
    for i, c in enumerate(chain_index):
        if c != cur_chain:
            cur_chain = c
            prev_chain_max = i + cur_chain * multimer_ri_gap

        batch["residue_index"][i] -= prev_chain_max

    unrelaxed_protein = protein.from_prediction(
        features=batch,
        result=out,
        b_factors=plddt_b_factors,
        remove_leading_feature_dimension=False,
        remark=remark,
        parents=template_domain_names,
        parents_chain_index=template_chain_index,
    )

    return unrelaxed_protein


def relax_protein(config, model_device, unrelaxed_protein, output_directory, output_name, cif_output=False):
    """Run Amber relaxation and write the structure and timing to disk.

    Args:
        config (ConfigDict): Model configuration with the relaxation settings.
        model_device (str): Device string used by the worker, e.g. "cpu" or
            "cuda:0". The CUDA index selects the device for relaxation.
        unrelaxed_protein (protein.Protein): Structure before minimization.
        output_directory (str): Existing destination for the structure and timings.json.
        output_name (str): Filename prefix before the suffix "_relaxed.pdb"
            or "_relaxed.cif".
        cif_output (bool): Write ModelCIF when true. Defaults to False for PDB.

    Returns:
        None: The serialized structure is written to output_directory.
    """
    amber_relaxer = relax.AmberRelaxation(
        use_gpu=(model_device != "cpu"),
        **config.relax,
    )

    t = time.perf_counter()
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        if "cuda" in model_device:
            os.environ["CUDA_VISIBLE_DEVICES"] = model_device.split(":")[-1]
        struct_str, _, _ = amber_relaxer.process(prot=unrelaxed_protein, cif_output=cif_output)
    finally:
        if visible_devices is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
    relaxation_time = time.perf_counter() - t

    logger.info(f"Relaxation time: {relaxation_time}")
    update_timings({"relaxation": relaxation_time}, os.path.join(output_directory, "timings.json"))

    # Save the relaxed PDB.
    suffix = "_relaxed.pdb"
    if cif_output:
        suffix = "_relaxed.cif"
    relaxed_output_path = os.path.join(
        output_directory, f'{output_name}{suffix}'
    )
    with open(relaxed_output_path, 'w') as fp:
        fp.write(struct_str)

    logger.info(f"Relaxed output written to {relaxed_output_path}...")
