"""Whisper large-v3 audio encoder, vendored and adapted from openai/whisper (MIT).

The official LLaMA-Omni wrapper builds its speech encoder with
``whisper.load_model("models/speech_encoder/large-v3.pt")``, which needs the
3 GB checkpoint file and the ``openai-whisper`` package.  Both are unavailable
in this offline environment, so the encoder is constructed here directly from
the well-known large-v3 dimensions; the weights themselves are loaded from the
Llama-Omni safetensors by ``from_pretrained`` (the checkpoint embeds the full
``model.speech_encoder.*`` state, 487 tensors).

Adaptations relative to openai/whisper:

- Layer norms are plain ``nn.LayerNorm``.  This is exactly what the official
  LLaMA-Omni wrapper produces with its ``replace_layer_norm`` step.
- SDPA is disabled: attention runs the deterministic math path
  (``q @ k^T`` in fp32 softmax).  The project forces eager attention
  everywhere for reproducibility; the math path also avoids the SDPA kernel
  selection under ``torch.use_deterministic_algorithms``.
- The text decoder and all decoding/transcribe helpers are omitted.

Module names mirror whisper's exactly so the state-dict keys line up.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def sinusoids(length, channels, max_timescale=10000):
    """Return [length, channels] sinusoidal positional embedding."""
    assert channels % 2 == 0
    log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)

    def qkv_attention(self, q, k, v, mask=None):
        n_batch, n_ctx, n_state = q.shape
        scale = (n_state // self.n_head) ** -0.25
        q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
        v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)

        qk = (q * scale) @ (k * scale).transpose(-1, -2)
        if mask is not None:
            qk = qk + mask[:n_ctx, :n_ctx]
        qk = qk.float()

        w = F.softmax(qk, dim=-1).to(q.dtype)
        out = (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2)
        return out, qk.detach()

    def forward(self, x, xa=None, mask=None, kv_cache=None):
        q = self.query(x)
        k = self.key(x if xa is None else xa)
        v = self.value(x if xa is None else xa)
        wv, _ = self.qkv_attention(q, k, v, mask)
        return self.out(wv)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)
        self.mlp = nn.Sequential(
            nn.Linear(n_state, n_state * 4),
            nn.GELU(),
            nn.Linear(n_state * 4, n_state),
        )
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, x):
        x = x + self.attn(self.attn_ln(x))
        x = x + self.mlp(self.mlp_ln(x))
        return x


class WhisperAudioEncoder(nn.Module):
    """Whisper large-v3 audio encoder: ``[B, 128, T]`` mel -> ``[B, T/2, 1280]``."""

    def __init__(
        self,
        n_mels: int = 128,
        n_ctx: int = 1500,
        n_state: int = 1280,
        n_head: int = 20,
        n_layer: int = 32,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = nn.LayerNorm(n_state)

    def forward(self, x: Tensor) -> Tensor:
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)
        assert x.shape[1:] == self.positional_embedding.shape, "incorrect audio shape"
        x = (x + self.positional_embedding).to(x.dtype)
        checkpoint = os.environ.get("LLAMA_OMNI_ENC_CHECKPOINT") == "1"
        for block in self.blocks:
            if checkpoint:
                # Non-reentrant checkpointing keeps per-block activations out of
                # memory (the 30 s encoder graph is otherwise ~4 GB per PGD step).
                x = torch.utils.checkpoint.checkpoint(
                    block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_post(x)
        return x
