"""Model loading and output conversion from the research inference runner."""
import re

import torch

from msa_optimize_openfold import config
from msa_optimize_openfold.model import model
from msa_optimize_openfold.utils.script_utils import prep_output
from msa_optimize_openfold.utils.tensor_utils import tensor_tree_map


def convert_deprecated_v1_keys(state_dict):
    """Translate legacy OpenFold parameter names for strict checkpoint loading.

    Args:
        state_dict (Mapping[str, torch.Tensor]): Checkpoint parameter mapping.

    Returns:
        dict[str, torch.Tensor]: Remapped names pointing to the input tensors.
    """
    replacements = {
        'template_angle_embedder': 'template_single_embedder',
        'core.msa_transition': 'msa_transition',
        'core.outer_product_mean': 'outer_product_mean',
        'core.tri_': 'pair_stack.tri_',
        'core.pair_transition': 'pair_stack.pair_transition',
        'ipa.linear_q_points': 'ipa.linear_q_points.linear',
        'ipa.linear_kv_points': 'ipa.linear_kv_points.linear',
    }
    pattern = re.compile('(%s)' % '|'.join(map(re.escape, replacements)))
    template_pattern = re.compile(r'^((module\.)?(model\.)?)(template(?!_embedder).*)')
    converted = {}
    for key, value in state_dict.items():
        new_key = pattern.sub(lambda m: replacements[m.group(1)], key)
        match = template_pattern.match(new_key)
        if match:
            new_key = f'{match.group(1)}template_embedder.{match.group(4)}'
        converted[new_key] = value
    return converted


def load_model(checkpoint, preset, device, recycles, optimize_profile=False):
    """Load a checkpoint and freeze the model parameters for inference.

    Args:
        checkpoint (str or Path): PyTorch checkpoint with EMA parameters,
            a state_dict entry, or a parameter mapping at the top level.
        preset (str): Name accepted by model_config, e.g. "finetuning_no_templ".
        device (str or torch.device): Destination for the loaded model.
        recycles (int): Maximum number of additional recycling passes.
        optimize_profile (bool): Enable Evoformer activation checkpointing for
            profile gradients and check preset compatibility. Defaults to False.

    Returns:
        tuple[AlphaFold, ConfigDict]: The model in evaluation mode and its
        configuration with recycling early stopping disabled.

    Raises:
        ValueError: The preset is incompatible with profile optimization.
        RuntimeError: Strict loading finds incompatible checkpoint parameters.
    """
    cfg = config.model_config(preset)
    cfg.data.common.max_recycling_iters = recycles
    cfg.model.recycle_early_stop_tolerance = -1
    if optimize_profile:
        if (cfg.globals.is_multimer or cfg.globals.seqemb_mode_enabled
                or cfg.model.template.enabled or cfg.globals.offload_inference):
            raise ValueError('Profile optimization requires a template-free full-MSA monomer preset')
        # Recompute Evoformer blocks during backward to bound activation memory.
        cfg.model.evoformer_stack.blocks_per_ckpt = 1
    network = model.AlphaFold(cfg).eval()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(weights, dict):
        if 'ema' in weights and isinstance(weights['ema'], dict) and 'params' in weights['ema']:
            weights = weights['ema']['params']
        elif 'state_dict' in weights:
            weights = weights['state_dict']
    network.load_state_dict(convert_deprecated_v1_keys(weights), strict=True)
    network.to(device).eval().requires_grad_(False)
    return network, cfg


def prediction_to_protein(prediction, batch, raw, feature_processor, preset):
    """Build an unrelaxed protein using features from the last executed pass.

    Args:
        prediction (dict): Model outputs including num_recycles and, for the
            monomer, atom37 positions [L, 37, 3], mask [L, 37] and pLDDT [L],
            where L is the residue count.
        batch (dict[str, torch.Tensor]): Processed features with a trailing
            recycling axis, including residue types and residue indices.
        raw (dict): Input features carrying residue indices and template metadata
            when available.
        feature_processor (FeaturePipeline): Supplies the data configuration
            used for output metadata.
        preset (str): Model preset recorded in the structure remarks.

    Returns:
        protein.Protein: Unrelaxed coordinates with per-residue pLDDT copied
        into the atom B-factor fields.

    Raises:
        RuntimeError: The reported pass count is outside the batch's recycle axis.
    """
    cycle_index = int(prediction['num_recycles'].item()) - 1
    if not 0 <= cycle_index < batch['aatype'].shape[-1]:
        raise RuntimeError(f'Invalid recycling index: {cycle_index}')
    final_features = tensor_tree_map(lambda x: x[..., cycle_index], batch)
    feature_keys = ('aatype', 'residue_index', 'asym_id')
    output_keys = ('final_atom_positions', 'final_atom_mask', 'plddt')
    features_cpu = {k: final_features[k].detach().cpu().numpy().copy()
                    for k in feature_keys if k in final_features}
    output_cpu = {k: prediction[k].detach().cpu().numpy().copy()
                  for k in output_keys}
    return prep_output(output_cpu, features_cpu, raw, feature_processor, preset,
                       multimer_ri_gap=200, subtract_plddt=False)
