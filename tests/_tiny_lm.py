"""Tiny pure-PyTorch CausalLM fixture for fast, deterministic CPU unit tests."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from verirl.rollout.logprobs import compute_position_ids


class _TinyAttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.ln1 = nn.LayerNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.ln2 = nn.LayerNorm(hidden_size)
        self.up_proj = nn.Linear(hidden_size, hidden_size * 2)
        self.down_proj = nn.Linear(hidden_size * 2, hidden_size)

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden.shape
        x = self.ln1(hidden)

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden.device))
        if attention_mask is not None:
            key_valid = attention_mask.bool()[:, None, None, :]
            allowed = causal[None, None, :, :] & key_valid
            # Let pad query positions self-attend so softmax never produces NaN,
            # while valid query positions still never attend to any pad key.
            eye = torch.eye(seq_len, dtype=torch.bool, device=hidden.device)[None, None, :, :]
            allowed = allowed | eye
        else:
            allowed = causal[None, None, :, :]

        scores = scores.masked_fill(~allowed, -1e9)
        weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        hidden = hidden + self.o_proj(attn_out)

        mlp_out = self.down_proj(F.gelu(self.up_proj(self.ln2(hidden))))
        return hidden + mlp_out


class _TinyConfig(dict[str, Any]):
    """Dict-backed config supporting both attribute access and PEFT's .get()/.to_dict()."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


class TinyCausalLM(nn.Module):
    """Minimal pure-PyTorch CausalLM supporting left-padding, position_ids, and PEFT LoRA."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.config = _TinyConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            max_position_embeddings=max_seq_len,
            model_type="tiny_causal_lm",
            tie_word_embeddings=False,
        )
        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)
        self.blocks = nn.ModuleList(
            [_TinyAttentionBlock(hidden_size, num_heads) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del kwargs
        batch_size, seq_len = input_ids.shape
        if position_ids is None:
            if attention_mask is not None:
                position_ids = compute_position_ids(attention_mask)
            else:
                position_ids = (
                    torch.arange(seq_len, device=input_ids.device)
                    .unsqueeze(0)
                    .expand(batch_size, seq_len)
                )
        hidden = self.tok_emb(input_ids) + self.pos_emb(position_ids)
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        logits = self.lm_head(self.ln_f(hidden))
        return SimpleNamespace(logits=logits)
