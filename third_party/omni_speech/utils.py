"""Minimal vendored utilities from ictnlp/LLaMA-Omni (Apache-2.0).

Kept: ``lengths_to_padding_mask`` / ``lengths_to_mask`` (used by the speech
generator and the multimodal arch code) and ``disable_torch_init``.  The
logging / deepspeed helpers of the original file are not needed here.
"""

import torch


def lengths_to_padding_mask(lens):
    bsz, max_lens = lens.size(0), torch.max(lens).item()
    mask = torch.arange(max_lens).to(lens.device).view(1, max_lens)
    mask = mask.expand(bsz, -1) >= lens.view(bsz, 1).expand(-1, max_lens)
    return mask


def lengths_to_mask(lens):
    return ~lengths_to_padding_mask(lens)


def disable_torch_init():
    """Disable the redundant torch default initialization to accelerate model creation."""
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)
