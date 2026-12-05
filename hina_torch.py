"""
H.I.N.A v3.2 — PyTorch CUDA GPU Causal Transformer Engine (RTX 3060 Accelerated)
================================================================================
DynamicalStudios Pvt Ltd

Custom Transformer built from zero in PyTorch (`RMSNorm`, fused causal
`scaled_dot_product_attention`, `SwiGLU` MLP, `AdamW` with weight-preserving
`resize_vocab`, and fast mini-batch GPU training + generation).
Falls back automatically to CPU if CUDA is unavailable.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class CaseAwareSubwordTokenizer:
    """Case-preserving subword tokenizer with dynamic incremental vocabulary growth."""

    SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<USER>", "<HINA>", "\n"]

    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.SPECIAL_TOKENS)}
        self.id_to_token: Dict[int, str] = {i: t for i, t in enumerate(self.SPECIAL_TOKENS)}
        self.bpe_merges: List[Tuple[str, str]] = []

    def _pre_tokenize(self, text: str) -> List[str]:
        return re.findall(r"<USER>|<HINA>|\n|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)

    def _split_subwords(self, word: str) -> List[str]:
        if word in self.token_to_id or len(word) <= 4 or not word.isalnum():
            return [word]
        pieces: List[str] = []
        idx = 0
        while idx < len(word):
            chunk = word[idx : idx + 4]
            pieces.append(chunk if idx == 0 else "##" + chunk)
            idx += 4
        return pieces

    def train(self, texts: List[str], max_merges: int = 128) -> int:
        added = 0
        pair_counts: Dict[Tuple[str, str], int] = {}
        for text in texts:
            toks = self._pre_tokenize(text)
            for tok in toks:
                if tok not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[tok] = idx
                    self.id_to_token[idx] = tok
                    added += 1
                if len(tok) > 6 and tok.isalnum():
                    for sub in self._split_subwords(tok):
                        if sub not in self.token_to_id:
                            idx = len(self.token_to_id)
                            self.token_to_id[sub] = idx
                            self.id_to_token[idx] = sub
                            added += 1
            for a, b in zip(toks, toks[1:]):
                if a not in self.SPECIAL_TOKENS and b not in self.SPECIAL_TOKENS and a.isalnum() and b.isalnum():
                    pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

        existing = set(self.bpe_merges)
        for pair, count in sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True):
            if len(self.bpe_merges) >= max_merges or count < 2:
                break
            if pair not in existing:
                self.bpe_merges.append(pair)
                existing.add(pair)
        return added

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        unk = self.token_to_id["<UNK>"]
        ids = [self.token_to_id["<BOS>"]] if add_bos else []
        for tok in self._pre_tokenize(text):
            if tok in self.token_to_id:
                ids.append(self.token_to_id[tok])
            elif tok.lower() in self.token_to_id:
                ids.append(self.token_to_id[tok.lower()])
            else:
                for sub in self._split_subwords(tok):
                    ids.append(self.token_to_id.get(sub, unk))
        if add_eos:
            ids.append(self.token_to_id["<EOS>"])
        return ids

    def decode(self, ids: List[int]) -> str:
        skip = {
            self.token_to_id["<PAD>"],
            self.token_to_id["<BOS>"],
            self.token_to_id["<EOS>"],
            self.token_to_id["<UNK>"],
            self.token_to_id["<USER>"],
            self.token_to_id["<HINA>"],
        }
        out: List[str] = []
        for i in ids:
            if i == self.token_to_id["<EOS>"]:
                break
            if i in skip:
                continue
            tok = self.id_to_token.get(int(i), "")
            if not tok:
                continue
            if tok == "\n":
                out.append("\n")
            elif tok.startswith("##") and out:
                out[-1] += tok[2:]
            elif tok in {".", ",", "!", "?", ";", ":", ")", "]", "}"} and out:
                out[-1] += tok
            elif out and out[-1].endswith(("\n", "(", "[", "{", "'", "`")):
                out[-1] += tok
            else:
                out.append(tok)
        return " ".join(out).replace(" \n ", "\n").replace("\n ", "\n").strip()

    def state_dict(self) -> dict:
        return {"id_to_token": {str(k): v for k, v in self.id_to_token.items()}, "bpe_merges": [list(m) for m in self.bpe_merges]}

    @classmethod
    def from_state_dict(cls, data: dict) -> "CaseAwareSubwordTokenizer":
        tok = cls()
        raw = data.get("id_to_token", {})
        tok.id_to_token = {int(k): v for k, v in raw.items()}
        tok.token_to_id = {v: k for k, v in tok.id_to_token.items()}
        tok.bpe_merges = [tuple(m) for m in data.get("bpe_merges", []) if len(m) == 2]
        return tok


class TorchRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class TorchTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = TorchRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = TorchRMSNorm(d_model)
        hidden = int(d_model * 8 / 3)
        hidden = ((hidden + 31) // 32) * 32
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.wo(attn))

        h2 = self.norm2(x)
        mlp = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x + self.drop(mlp)


class TorchCausalTransformerLM(nn.Module):
    """GPU-accelerated Pre-Norm SwiGLU Causal Transformer with weight-preserving vocab growth."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        max_seq: int = 128,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq = max_seq
        self.device_obj = device or get_best_device()

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList([TorchTransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = TorchRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

        self._init_weights()
        self.to(self.device_obj)
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=2.5e-3, weight_decay=0.01)

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def resize_vocab(self, new_vocab_size: int) -> None:
        """Expand embedding and LM head matrices cleanly without resetting learned weights."""
        if new_vocab_size <= self.vocab_size:
            return
        old_v = self.vocab_size
        dev = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype

        new_emb = nn.Embedding(new_vocab_size, self.d_model, device=dev, dtype=dtype)
        nn.init.normal_(new_emb.weight, mean=0.0, std=0.02)
        new_emb.weight[:old_v].copy_(self.tok_emb.weight)
        self.tok_emb = new_emb

        new_head = nn.Linear(self.d_model, new_vocab_size, bias=True, device=dev, dtype=dtype)
        nn.init.normal_(new_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(new_head.bias)
        new_head.weight[:old_v].copy_(self.lm_head.weight)
        new_head.bias[:old_v].copy_(self.lm_head.bias)
        self.lm_head = new_head

        self.vocab_size = new_vocab_size
        lr = self.optimizer.param_groups[0]["lr"]
        wd = self.optimizer.param_groups[0]["weight_decay"]
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.max_seq:
            idx = idx[:, -self.max_seq :]
            T = self.max_seq
        pos = torch.arange(0, T, device=idx.device, dtype=torch.long).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        return self.lm_head(x)

    def train_batch(self, seqs: List[List[int]], pad_id: int = 0, lr: Optional[float] = None) -> float:
        valid = [s[: self.max_seq] for s in seqs if len(s) >= 2]
        if not valid:
            return 0.0
        max_len = max(len(s) for s in valid)
        batch = torch.full((len(valid), max_len), pad_id, dtype=torch.long, device=self.device_obj)
        for i, s in enumerate(valid):
            batch[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device_obj)

        inp = batch[:, :-1]
        tgt = batch[:, 1:]

        self.train()
        if lr is not None:
            for g in self.optimizer.param_groups:
                g["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.forward(inp)
        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), tgt.reshape(-1), ignore_index=pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def train_step(self, token_ids: List[int], lr: float = 2.5e-3) -> float:
        return self.train_batch([token_ids], lr=lr)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new: int = 48,
        temperature: float = 0.25,
        top_k: int = 24,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_id: Optional[int] = None,
    ) -> List[int]:
        self.eval()
        ids = list(prompt_ids)
        x = torch.tensor([ids[-self.max_seq :]], dtype=torch.long, device=self.device_obj)
        for _ in range(max_new):
            logits = self.forward(x[:, -self.max_seq :])[0, -1, :].float()
            if repetition_penalty > 1.0:
                recent = set(ids[-14:])
                for tid in recent:
                    if 0 <= tid < logits.shape[0]:
                        logits[tid] = logits[tid] / repetition_penalty if logits[tid] > 0 else logits[tid] * repetition_penalty

            if temperature <= 0.08:
                nxt = int(torch.argmax(logits).item())
            else:
                scaled = logits / temperature
                if 0 < top_k < scaled.shape[0]:
                    vals, _ = torch.topk(scaled, top_k)
                    scaled = scaled.masked_fill(scaled < vals[-1], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    mask = (cum - sorted_probs) > top_p
                    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-9)
                    choice = int(torch.multinomial(sorted_probs, num_samples=1).item())
                    nxt = int(sorted_idx[choice].item())
                else:
                    nxt = int(torch.multinomial(probs, num_samples=1).item())
            ids.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device_obj)
            x = torch.cat([x, nxt_t], dim=1)
        return ids

    def save_pt(self, path: str, tokenizer: CaseAwareSubwordTokenizer, knowledge_base: List[str], training_steps: int, last_loss: float) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "version": 32,
                "config": {
                    "vocab_size": self.vocab_size,
                    "d_model": self.d_model,
                    "n_heads": self.n_heads,
                    "n_layers": self.n_layers,
                    "max_seq": self.max_seq,
                },
                "state_dict": self.state_dict(),
                "tokenizer": tokenizer.state_dict(),
                "knowledge_base": knowledge_base,
                "training_steps": training_steps,
                "last_loss": last_loss,
            },
            path,
        )

    @classmethod
    def load_pt(cls, path: str, device: Optional[torch.device] = None) -> Tuple["TorchCausalTransformerLM", CaseAwareSubwordTokenizer, List[str], int, float]:
        dev = device or get_best_device()
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        cfg = ckpt["config"]
        lm = cls(
            vocab_size=cfg["vocab_size"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            max_seq=cfg["max_seq"],
            device=dev,
        )
        lm.load_state_dict(ckpt["state_dict"])
        tok = CaseAwareSubwordTokenizer.from_state_dict(ckpt["tokenizer"])
        return lm, tok, ckpt.get("knowledge_base", []), int(ckpt.get("training_steps", 0)), float(ckpt.get("last_loss", 0.0))
