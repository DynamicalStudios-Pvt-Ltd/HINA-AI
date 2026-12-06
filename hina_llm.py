"""Hina LLM AI v3.0: Multi-Layer Causal Transformer + Full Backprop + AdamW + Subword BPE + Online Self-Evolution."""

import argparse
import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from hina_torch import CaseAwareSubwordTokenizer, TorchCausalTransformerLM, get_best_device  # type: ignore
    TORCH_AVAILABLE = True
except Exception:
    CaseAwareSubwordTokenizer = None  # type: ignore
    TorchCausalTransformerLM = None  # type: ignore
    get_best_device = None  # type: ignore
    TORCH_AVAILABLE = False


class WordTokenizer:
    """Subword-aware tokenizer supporting dynamic incremental vocabulary expansion."""

    def __init__(self):
        self.special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<USER>", "<HINA>"]
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.special_tokens)}
        self.id_to_token: Dict[int, str] = {i: t for i, t in enumerate(self.special_tokens)}
        self.bpe_merges: List[Tuple[str, str]] = []

    def _pre_tokenize(self, text: str) -> List[str]:
        return re.findall(r"<USER>|<HINA>|[a-z0-9_]+|[.,!?;:\-/'\"]", text.lower())

    def _split_subwords(self, word: str) -> List[str]:
        if word in self.token_to_id or len(word) <= 4 or not word.isalnum():
            return [word]
        # Subword decomposition keeps rare words representable without collapsing to <UNK>
        pieces = []
        idx = 0
        while idx < len(word):
            chunk = word[idx : idx + 4]
            pieces.append(chunk if idx == 0 else "##" + chunk)
            idx += 4
        return pieces

    def train(self, texts: List[str], max_merges: int = 48) -> int:
        added = 0
        for text in texts:
            for tok in self._pre_tokenize(text):
                if tok not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[tok] = idx
                    self.id_to_token[idx] = tok
                    added += 1
        # Learn frequent adjacent subword BPE merges + register rare chunk subwords
        pair_counts: Dict[Tuple[str, str], int] = {}
        for text in texts:
            toks = self._pre_tokenize(text)
            for tok in toks:
                if len(tok) > 6 and tok.isalnum():
                    for sub in self._split_subwords(tok):
                        if sub not in self.token_to_id:
                            idx = len(self.token_to_id)
                            self.token_to_id[sub] = idx
                            self.id_to_token[idx] = sub
                            added += 1
            for a, b in zip(toks, toks[1:]):
                if a not in self.special_tokens and b not in self.special_tokens and a.isalnum() and b.isalnum():
                    pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1
        existing = set(self.bpe_merges)
        for pair, count in sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True):
            if len(self.bpe_merges) >= max_merges or count < 2:
                break
            if pair not in existing:
                self.bpe_merges.append(pair)
                existing.add(pair)
                merged = f"{pair[0]}_{pair[1]}"
                if merged not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[merged] = idx
                    self.id_to_token[idx] = merged
                    added += 1
        return added

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        unk = self.token_to_id["<UNK>"]
        ids = [self.token_to_id["<BOS>"]] if add_bos else []
        for tok in self._pre_tokenize(text):
            if tok in self.token_to_id:
                ids.append(self.token_to_id[tok])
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
            self.token_to_id.get("<UNK>", -1),
            self.token_to_id.get("<USER>", -1),
            self.token_to_id.get("<HINA>", -1),
        }
        out: List[str] = []
        for i in ids:
            if i == self.token_to_id["<EOS>"]:
                break
            if i in skip:
                continue
            tok = self.id_to_token.get(i, "")
            if tok.startswith("##") and out:
                out[-1] += tok[2:]
            elif tok in {".", ",", "!", "?", ";", ":"} and out:
                out[-1] += tok
            elif tok:
                out.append(tok)
        return " ".join(out)

    def to_dict(self) -> dict:
        return {
            "id_to_token": {str(k): v for k, v in self.id_to_token.items()},
            "bpe_merges": [list(m) for m in self.bpe_merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WordTokenizer":
        tok = cls()
        raw = data.get("id_to_token", {})
        tok.id_to_token = {int(k): v for k, v in raw.items()}
        tok.token_to_id = {v: k for k, v in tok.id_to_token.items()}
        tok.bpe_merges = [tuple(m) for m in data.get("bpe_merges", []) if len(m) == 2]
        return tok


def _zeros_1d(n: int) -> List[float]:
    return [0.0] * n


def _zeros_2d(rows: int, cols: int) -> List[List[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _randn(rows: int, cols: int, scale: float = 0.08, rng: Optional[random.Random] = None) -> List[List[float]]:
    r = rng or random
    return [[r.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]


def _softmax(xs: List[float]) -> List[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps) or 1e-12
    return [e / s for e in exps]


def _rmsnorm_fwd(x: List[float], g: List[float], eps: float = 1e-6) -> Tuple[List[float], float]:
    n = max(len(x), 1)
    mean_sq = sum(v * v for v in x) / n
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [x[i] * inv_rms * g[i] for i in range(len(x))], inv_rms


def _rmsnorm_bwd(
    dy: List[float], x: List[float], g: List[float], inv_rms: float
) -> Tuple[List[float], List[float]]:
    n = len(x)
    dg = [dy[i] * x[i] * inv_rms for i in range(n)]
    dot = sum(dy[i] * g[i] * x[i] for i in range(n)) / max(n, 1)
    inv3 = inv_rms * inv_rms * inv_rms
    dx = [inv_rms * dy[i] * g[i] - x[i] * inv3 * dot for i in range(n)]
    return dx, dg


def _gelu_fwd(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_bwd(x: float) -> float:
    k = math.sqrt(2.0 / math.pi)
    inner = k * (x + 0.044715 * (x ** 3))
    th = math.tanh(inner)
    sech2 = 1.0 - th * th
    dinner = k * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * dinner


def _matvec(x: List[float], w: List[List[float]], b: Optional[List[float]] = None) -> List[float]:
    cols = len(w[0])
    out = list(b) if b is not None else [0.0] * cols
    for i, xi in enumerate(x):
        if xi == 0.0:
            continue
        row = w[i]
        for j in range(cols):
            out[j] += xi * row[j]
    return out


def _matvec_bwd(
    dy: List[float], x: List[float], w: List[List[float]], dw: List[List[float]], db: Optional[List[float]] = None
) -> List[float]:
    rows = len(x)
    cols = len(dy)
    dx = [0.0] * rows
    if db is not None:
        for j in range(cols):
            db[j] += dy[j]
    for i in range(rows):
        xi = x[i]
        row_w = w[i]
        row_dw = dw[i]
        acc = 0.0
        for j in range(cols):
            dyj = dy[j]
            acc += dyj * row_w[j]
            row_dw[j] += xi * dyj
        dx[i] = acc
    return dx


class TransformerBlock:
    """Single causal self-attention + GELU FFN block with full analytical backward pass."""

    def __init__(self, d_model: int, n_heads: int, rng: random.Random):
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1_g = [1.0] * d_model
        self.wq = _randn(d_model, d_model, 0.09, rng)
        self.wk = _randn(d_model, d_model, 0.09, rng)
        self.wv = _randn(d_model, d_model, 0.09, rng)
        self.wo = _randn(d_model, d_model, 0.09, rng)
        self.norm2_g = [1.0] * d_model
        self.w_ff1 = _randn(d_model, d_model * 2, 0.09, rng)
        self.b_ff1 = _zeros_1d(d_model * 2)
        self.w_ff2 = _randn(d_model * 2, d_model, 0.09, rng)
        self.b_ff2 = _zeros_1d(d_model)

    def params(self) -> Dict[str, object]:
        return {
            "norm1_g": self.norm1_g,
            "wq": self.wq,
            "wk": self.wk,
            "wv": self.wv,
            "wo": self.wo,
            "norm2_g": self.norm2_g,
            "w_ff1": self.w_ff1,
            "b_ff1": self.b_ff1,
            "w_ff2": self.w_ff2,
            "b_ff2": self.b_ff2,
        }

    def zero_grads(self) -> Dict[str, object]:
        D = self.d_model
        return {
            "norm1_g": _zeros_1d(D),
            "wq": _zeros_2d(D, D),
            "wk": _zeros_2d(D, D),
            "wv": _zeros_2d(D, D),
            "wo": _zeros_2d(D, D),
            "norm2_g": _zeros_1d(D),
            "w_ff1": _zeros_2d(D, D * 2),
            "b_ff1": _zeros_1d(D * 2),
            "w_ff2": _zeros_2d(D * 2, D),
            "b_ff2": _zeros_1d(D),
        }

    def forward(self, X: List[List[float]]) -> Tuple[List[List[float]], dict]:
        T = len(X)
        D = self.d_model
        HD = self.head_dim
        inv_sqrt_hd = 1.0 / math.sqrt(HD)

        XN1, inv1 = [], []
        for t in range(T):
            yn, ir = _rmsnorm_fwd(X[t], self.norm1_g)
            XN1.append(yn)
            inv1.append(ir)

        Q = [_matvec(XN1[t], self.wq) for t in range(T)]
        K = [_matvec(XN1[t], self.wk) for t in range(T)]
        V = [_matvec(XN1[t], self.wv) for t in range(T)]

        attn_weights: List[List[List[float]]] = []
        ctx: List[List[float]] = []
        for t in range(T):
            c_t = [0.0] * D
            heads_w: List[List[float]] = []
            for h in range(self.n_heads):
                off = h * HD
                scores = [
                    sum(Q[t][off + k] * K[s][off + k] for k in range(HD)) * inv_sqrt_hd
                    for s in range(t + 1)
                ]
                w = _softmax(scores)
                heads_w.append(w)
                for s, ws in enumerate(w):
                    for k in range(HD):
                        c_t[off + k] += ws * V[s][off + k]
            attn_weights.append(heads_w)
            ctx.append(c_t)

        R1 = [[X[t][d] + _matvec(ctx[t], self.wo)[d] for d in range(D)] for t in range(T)]

        XN2, inv2 = [], []
        for t in range(T):
            yn, ir = _rmsnorm_fwd(R1[t], self.norm2_g)
            XN2.append(yn)
            inv2.append(ir)

        ff_pre, ff_act, out = [], [], []
        for t in range(T):
            pre = _matvec(XN2[t], self.w_ff1, self.b_ff1)
            act = [_gelu_fwd(v) for v in pre]
            h2 = _matvec(act, self.w_ff2, self.b_ff2)
            ff_pre.append(pre)
            ff_act.append(act)
            out.append([R1[t][d] + h2[d] for d in range(D)])

        cache = {
            "X": X, "XN1": XN1, "inv1": inv1, "Q": Q, "K": K, "V": V,
            "attn_w": attn_weights, "ctx": ctx, "R1": R1, "XN2": XN2, "inv2": inv2,
            "ff_pre": ff_pre, "ff_act": ff_act,
        }
        return out, cache

    def backward(self, dOut: List[List[float]], cache: dict) -> Tuple[List[List[float]], Dict[str, object]]:
        T = len(dOut)
        D = self.d_model
        HD = self.head_dim
        inv_sqrt_hd = 1.0 / math.sqrt(HD)
        grads = self.zero_grads()

        # FFN + second residual backward
        dR1 = [list(dOut[t]) for t in range(T)]
        for t in range(T):
            d_act = _matvec_bwd(dOut[t], cache["ff_act"][t], self.w_ff2, grads["w_ff2"], grads["b_ff2"])
            d_pre = [d_act[j] * _gelu_bwd(cache["ff_pre"][t][j]) for j in range(len(d_act))]
            d_xn2 = _matvec_bwd(d_pre, cache["XN2"][t], self.w_ff1, grads["w_ff1"], grads["b_ff1"])
            dx_r1, dg2 = _rmsnorm_bwd(d_xn2, cache["R1"][t], self.norm2_g, cache["inv2"][t])
            for d in range(D):
                dR1[t][d] += dx_r1[d]
                grads["norm2_g"][d] += dg2[d]

        # Attention + first residual backward
        dX = [list(dR1[t]) for t in range(T)]
        dQ = _zeros_2d(T, D)
        dK = _zeros_2d(T, D)
        dV = _zeros_2d(T, D)

        for t in range(T):
            d_ctx = _matvec_bwd(dR1[t], cache["ctx"][t], self.wo, grads["wo"])
            for h in range(self.n_heads):
                off = h * HD
                w = cache["attn_w"][t][h]
                dw = [0.0] * (t + 1)
                for s in range(t + 1):
                    ws = w[s]
                    dot_dctx_v = 0.0
                    for k in range(HD):
                        gk = d_ctx[off + k]
                        dV[s][off + k] += ws * gk
                        dot_dctx_v += gk * cache["V"][s][off + k]
                    dw[s] = dot_dctx_v
                # Softmax backward: d_score[s] = w[s] * (dw[s] - sum_j w[j] * dw[j])
                sum_wdw = sum(w[s] * dw[s] for s in range(t + 1))
                for s in range(t + 1):
                    ds = w[s] * (dw[s] - sum_wdw) * inv_sqrt_hd
                    for k in range(HD):
                        dQ[t][off + k] += ds * cache["K"][s][off + k]
                        dK[s][off + k] += ds * cache["Q"][t][off + k]

        for t in range(T):
            dx_q = _matvec_bwd(dQ[t], cache["XN1"][t], self.wq, grads["wq"])
            dx_k = _matvec_bwd(dK[t], cache["XN1"][t], self.wk, grads["wk"])
            dx_v = _matvec_bwd(dV[t], cache["XN1"][t], self.wv, grads["wv"])
            d_xn1 = [dx_q[d] + dx_k[d] + dx_v[d] for d in range(D)]
            dx_n1, dg1 = _rmsnorm_bwd(d_xn1, cache["X"][t], self.norm1_g, cache["inv1"][t])
            for d in range(D):
                dX[t][d] += dx_n1[d]
                grads["norm1_g"][d] += dg1[d]

        return dX, grads


class MultiLayerTransformerLM:
    """Stacked multi-layer causal Transformer with full backprop, AdamW optimizer, and weight-preserving vocab resize."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq: int = 40,
        seed: int = 42,
    ):
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = max(1, n_layers)
        self.head_dim = d_model // n_heads
        self.max_seq = max_seq
        rng = random.Random(seed)

        self.tok_emb = _randn(vocab_size, d_model, 0.09, rng)
        self.pos_emb = _randn(max_seq, d_model, 0.05, rng)
        self.blocks = [TransformerBlock(d_model, n_heads, rng) for _ in range(self.n_layers)]
        self.norm_f_g = [1.0] * d_model
        self.w_out = _randn(d_model, vocab_size, 0.09, rng)
        self.b_out = _zeros_1d(vocab_size)

        # AdamW state
        self.adam_step = 0
        self._m: Dict[str, object] = {}
        self._v: Dict[str, object] = {}

    def resize_vocab(self, new_vocab_size: int, seed: int = 101) -> None:
        """Expand embedding and LM head cleanly WITHOUT discarding learned weights."""
        if new_vocab_size <= self.vocab_size:
            return
        rng = random.Random(seed + new_vocab_size)
        extra = new_vocab_size - self.vocab_size
        self.tok_emb.extend(_randn(extra, self.d_model, 0.08, rng))
        for d in range(self.d_model):
            self.w_out[d].extend([rng.gauss(0.0, 0.08) for _ in range(extra)])
        self.b_out.extend([0.0] * extra)
        self.vocab_size = new_vocab_size
        # Reset Adam moments safely for resized tensors so shapes stay consistent
        for k in ("tok_emb", "w_out", "b_out"):
            self._m.pop(k, None)
            self._v.pop(k, None)

    def _named_params(self) -> List[Tuple[str, object]]:
        items: List[Tuple[str, object]] = [
            ("tok_emb", self.tok_emb),
            ("pos_emb", self.pos_emb),
            ("norm_f_g", self.norm_f_g),
            ("w_out", self.w_out),
            ("b_out", self.b_out),
        ]
        for li, blk in enumerate(self.blocks):
            for k, p in blk.params().items():
                items.append((f"L{li}.{k}", p))
        return items

    def _apply_adamw_1d(self, key: str, param: List[float], grad: List[float], lr: float, wd: float, b1c: float, b2c: float):
        n = len(param)
        if key not in self._m:
            self._m[key] = _zeros_1d(n)
            self._v[key] = _zeros_1d(n)
        m = self._m[key]
        v = self._v[key]
        for i in range(n):
            gi = max(-2.5, min(2.5, grad[i]))
            mi = 0.9 * m[i] + 0.1 * gi
            vi = 0.999 * v[i] + 0.001 * gi * gi
            m[i] = mi
            v[i] = vi
            m_hat = mi / b1c
            v_hat = vi / b2c
            param[i] -= lr * (m_hat / (math.sqrt(v_hat) + 1e-8) + wd * param[i])

    def _apply_adamw_2d(
        self, key: str, param: List[List[float]], grad: List[List[float]], lr: float, wd: float, b1c: float, b2c: float
    ):
        rows = len(param)
        cols = len(param[0]) if rows else 0
        if key not in self._m:
            self._m[key] = _zeros_2d(rows, cols)
            self._v[key] = _zeros_2d(rows, cols)
        m = self._m[key]
        v = self._v[key]
        for r in range(rows):
            pr, gr, mr, vr = param[r], grad[r], m[r], v[r]
            for c in range(cols):
                gc = max(-2.5, min(2.5, gr[c]))
                mc = 0.9 * mr[c] + 0.1 * gc
                vc = 0.999 * vr[c] + 0.001 * gc * gc
                mr[c] = mc
                vr[c] = vc
                pr[c] -= lr * ((mc / b1c) / (math.sqrt(vc / b2c) + 1e-8) + wd * pr[c])

    def forward(self, token_ids: List[int]) -> Tuple[List[List[float]], dict]:
        seq = token_ids[-self.max_seq :]
        T = len(seq)
        D = self.d_model

        X = [[self.tok_emb[tid][d] + self.pos_emb[t][d] for d in range(D)] for t, tid in enumerate(seq)]
        block_caches = []
        H = X
        for blk in self.blocks:
            H, bcache = blk.forward(H)
            block_caches.append(bcache)

        H_norm, inv_f = [], []
        for t in range(T):
            yn, ir = _rmsnorm_fwd(H[t], self.norm_f_g)
            H_norm.append(yn)
            inv_f.append(ir)

        logits = [_matvec(H_norm[t], self.w_out, self.b_out) for t in range(T)]
        cache = {"seq": seq, "block_caches": block_caches, "H": H, "H_norm": H_norm, "inv_f": inv_f}
        return logits, cache

    def train_step(self, token_ids: List[int], lr: float = 0.025, weight_decay: float = 0.002) -> float:
        if len(token_ids) < 2:
            return 0.0
        inp = token_ids[:-1][-self.max_seq :]
        tgt = token_ids[1:][-self.max_seq :]
        logits, cache = self.forward(inp)
        T = len(inp)
        D = self.d_model

        loss = 0.0
        dW_out = _zeros_2d(D, self.vocab_size)
        dB_out = _zeros_1d(self.vocab_size)
        dNorm_f = _zeros_1d(D)
        dH = _zeros_2d(T, D)

        for t in range(T):
            probs = _softmax(logits[t])
            y = tgt[t]
            loss -= math.log(max(probs[y], 1e-12))
            d_logits = [(probs[v] - (1.0 if v == y else 0.0)) / T for v in range(self.vocab_size)]
            d_hnorm = _matvec_bwd(d_logits, cache["H_norm"][t], self.w_out, dW_out, dB_out)
            dx_h, dg_f = _rmsnorm_bwd(d_hnorm, cache["H"][t], self.norm_f_g, cache["inv_f"][t])
            dH[t] = dx_h
            for d in range(D):
                dNorm_f[d] += dg_f[d]

        # Backpropagate cleanly through EVERY stacked Transformer layer!
        block_grads: List[Dict[str, object]] = [None] * self.n_layers  # type: ignore[list-item]
        dX = dH
        for li in range(self.n_layers - 1, -1, -1):
            dX, bgrads = self.blocks[li].backward(dX, cache["block_caches"][li])
            block_grads[li] = bgrads

        self.adam_step += 1
        b1c = 1.0 - (0.9 ** self.adam_step)
        b2c = 1.0 - (0.999 ** self.adam_step)

        # Update output + final norm + layers via AdamW
        self._apply_adamw_2d("w_out", self.w_out, dW_out, lr, weight_decay, b1c, b2c)
        self._apply_adamw_1d("b_out", self.b_out, dB_out, lr, 0.0, b1c, b2c)
        self._apply_adamw_1d("norm_f_g", self.norm_f_g, dNorm_f, lr, 0.0, b1c, b2c)
        for li, blk in enumerate(self.blocks):
            bparams = blk.params()
            bgrads = block_grads[li]
            for k, param in bparams.items():
                g = bgrads[k]
                if isinstance(param[0], list):  # type: ignore[index]
                    self._apply_adamw_2d(f"L{li}.{k}", param, g, lr, weight_decay, b1c, b2c)  # type: ignore[arg-type]
                else:
                    self._apply_adamw_1d(f"L{li}.{k}", param, g, lr, 0.0, b1c, b2c)  # type: ignore[arg-type]

        # Update sparse token & positional embeddings touched by sequence
        dTok_rows: Dict[int, List[float]] = {}
        dPos_rows: Dict[int, List[float]] = {}
        for t, tid in enumerate(inp):
            row_t = dTok_rows.setdefault(tid, _zeros_1d(D))
            row_p = dPos_rows.setdefault(t, _zeros_1d(D))
            for d in range(D):
                row_t[d] += dX[t][d]
                row_p[d] += dX[t][d]
        for tid, grad_row in dTok_rows.items():
            for d in range(D):
                g = max(-2.5, min(2.5, grad_row[d]))
                self.tok_emb[tid][d] -= lr * 1.4 * g
        for pos, grad_row in dPos_rows.items():
            for d in range(D):
                g = max(-2.5, min(2.5, grad_row[d]))
                self.pos_emb[pos][d] -= lr * 1.2 * g

        return loss / T

    def param_count(self) -> int:
        total = self.vocab_size * self.d_model * 2 + self.max_seq * self.d_model + self.d_model + self.vocab_size
        per_block = 4 * self.d_model * self.d_model + 4 * self.d_model * self.d_model + 5 * self.d_model
        return total + self.n_layers * per_block

    def generate(
        self,
        prompt_ids: List[int],
        max_new: int = 24,
        temperature: float = 0.25,
        top_k: int = 12,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_id: Optional[int] = None,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        r = rng or random
        ids = list(prompt_ids)
        for _ in range(max_new):
            logits, _ = self.forward(ids)
            last = list(logits[-1])
            if repetition_penalty > 1.0:
                recent = set(ids[-10:])
                for tid in recent:
                    if 0 <= tid < len(last):
                        last[tid] = last[tid] / repetition_penalty if last[tid] > 0 else last[tid] * repetition_penalty
            if temperature <= 0.08:
                nxt = max(range(len(last)), key=lambda i: last[i])
            else:
                scaled = [x / temperature for x in last]
                indexed = sorted(enumerate(scaled), key=lambda kv: kv[1], reverse=True)
                if top_k > 0:
                    indexed = indexed[:top_k]
                max_s = indexed[0][1]
                exps = [(i, math.exp(s - max_s)) for i, s in indexed]
                sum_e = sum(v for _, v in exps) or 1e-12
                probs = [(i, v / sum_e) for i, v in exps]
                if 0.0 < top_p < 1.0:
                    kept, cum = [], 0.0
                    for i, p in probs:
                        kept.append((i, p))
                        cum += p
                        if cum >= top_p:
                            break
                    probs = kept
                    norm_s = sum(p for _, p in probs) or 1e-12
                    probs = [(i, p / norm_s) for i, p in probs]
                pick = r.random()
                acc = 0.0
                nxt = probs[-1][0]
                for idx, p in probs:
                    acc += p
                    if pick <= acc:
                        nxt = idx
                        break
            ids.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
        return ids

    def to_dict(self) -> dict:
        return {
            "arch": "MultiLayerTransformerLM_v3",
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "max_seq": self.max_seq,
            "tok_emb": self.tok_emb,
            "pos_emb": self.pos_emb,
            "norm_f_g": self.norm_f_g,
            "w_out": self.w_out,
            "b_out": self.b_out,
            "blocks": [blk.params() for blk in self.blocks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultiLayerTransformerLM":
        # Support seamless loading of older v2 checkpoints too
        if "blocks" not in data:
            m = cls(
                vocab_size=data["vocab_size"],
                d_model=data["d_model"],
                n_heads=data["n_heads"],
                n_layers=1,
                max_seq=data["max_seq"],
            )
            for attr in ("tok_emb", "pos_emb", "w_out", "b_out"):
                if attr in data:
                    setattr(m, attr, data[attr])
            blk = m.blocks[0]
            for attr in ("norm1_g", "wq", "wk", "wv", "wo", "norm2_g", "w_ff1", "b_ff1", "w_ff2", "b_ff2"):
                if attr in data:
                    setattr(blk, attr, data[attr])
            return m

        m = cls(
            vocab_size=data["vocab_size"],
            d_model=data["d_model"],
            n_heads=data["n_heads"],
            n_layers=data.get("n_layers", len(data["blocks"])),
            max_seq=data["max_seq"],
        )
        for attr in ("tok_emb", "pos_emb", "norm_f_g", "w_out", "b_out"):
            if attr in data:
                setattr(m, attr, data[attr])
        for li, blk_data in enumerate(data.get("blocks", [])):
            if li >= len(m.blocks):
                break
            blk = m.blocks[li]
            for k, v in blk_data.items():
                if hasattr(blk, k):
                    setattr(blk, k, v)
        return m


# Preserve backwards-compatible class symbol
MultiHeadTransformerLM = MultiLayerTransformerLM


@dataclass
class HinaAIAgent:
    knowledge_base: List[str] = field(default_factory=list)
    tokenizer: Any = field(default_factory=WordTokenizer)
    lm: Optional[Any] = None
    tools: Dict[str, Callable[[str], str]] = field(default_factory=dict)
    training_steps: int = 0
    last_loss: float = 0.0
    backend_engine: str = "pure_python"

    def __post_init__(self):
        if not self.knowledge_base:
            self.knowledge_base = [
                "My name is Hina, your female AI assistant built by Dynamical Studios.",
                "Dynamical Studios builds AI agents and cybersecurity tools in Hyderabad.",
                "Hina AI combines a multi-layer causal Transformer with online self-evolution and tools.",
                "Hina adapts to user preferences including tone, brevity, and coding workflow.",
                "Transformer language models predict the next token using masked multi-head attention.",
            ]
        if not self.tools:
            self.tools = self._default_tools()

        if self.backend_engine == "torch" and TORCH_AVAILABLE:
            self.tokenizer = CaseAwareSubwordTokenizer()
            self.tokenizer.train(self.knowledge_base)
            self.lm = TorchCausalTransformerLM(
                vocab_size=len(self.tokenizer.token_to_id), d_model=256, n_heads=8, n_layers=6, max_seq=128
            )
            self.fit(self.knowledge_base, epochs=45, lr=2.5e-3)
        else:
            self.backend_engine = "pure_python"
            self.tokenizer.train(self.knowledge_base)
            self.lm = MultiLayerTransformerLM(
                vocab_size=len(self.tokenizer.token_to_id), d_model=48, n_heads=4, n_layers=2, max_seq=40
            )
            self.fit(self.knowledge_base, epochs=28, lr=0.025)

    def _default_tools(self) -> Dict[str, Callable[[str], str]]:
        return {
            "calc": lambda expr: str(eval(re.sub(r"[^0-9+\-*/(). ]", "", expr) or "0")),
            "docs": lambda _: f"Knowledge items loaded: {len(self.knowledge_base)}",
        }

    def fit(self, corpus: List[str], epochs: int = 25, lr: float = 0.025) -> float:
        if not self.lm or not corpus:
            return 0.0
        self.tokenizer.train(corpus)
        self.lm.resize_vocab(len(self.tokenizer.token_to_id))
        last_loss = 0.0
        if self.backend_engine == "torch" and TORCH_AVAILABLE and isinstance(self.lm, TorchCausalTransformerLM):
            seqs = [self.tokenizer.encode(doc, add_bos=True, add_eos=True) for doc in corpus]
            seqs = [s for s in seqs if len(s) >= 2]
            if not seqs:
                return self.last_loss
            torch_lr = min(lr, 3e-3) if lr > 0.005 else lr
            batch_size = 16
            for ep in range(epochs):
                ep_lr = torch_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1))))
                for i in range(0, len(seqs), batch_size):
                    chunk = seqs[i : i + batch_size]
                    last_loss = self.lm.train_batch(chunk, lr=ep_lr)
                    self.training_steps += len(chunk)
            self.last_loss = round(last_loss, 4)
            return last_loss

        for ep in range(epochs):
            # Cosine decay keeps late fine-tuning steady without overshooting
            ep_lr = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1))))
            for doc in corpus:
                ids = self.tokenizer.encode(doc, add_bos=True, add_eos=True)
                if len(ids) >= 2:
                    last_loss = self.lm.train_step(ids, lr=ep_lr)
                    self.training_steps += 1
        self.last_loss = round(last_loss, 4)
        return last_loss

    def evolve_step(self, sample_text: str, epochs: int = 6, lr: float = 0.015) -> float:
        """Incrementally mold the Transformer onto new facts or style without losing learned weights."""
        clean = " ".join((sample_text or "").split())
        if len(clean) < 4:
            return self.last_loss
        if clean not in self.knowledge_base:
            self.knowledge_base.append(clean)
            if len(self.knowledge_base) > 300:
                self.knowledge_base = self.knowledge_base[:12] + self.knowledge_base[-280:]
        return self.fit([clean], epochs=epochs, lr=lr)

    def save_checkpoint(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if path.lower().endswith(".pt") and self.backend_engine == "torch" and TORCH_AVAILABLE:
            self.lm.save_pt(path, self.tokenizer, self.knowledge_base, self.training_steps, self.last_loss)
            return
        payload = {
            "version": 3,
            "knowledge_base": self.knowledge_base,
            "training_steps": self.training_steps,
            "last_loss": self.last_loss,
            "tokenizer": self.tokenizer.to_dict(),
            "lm": self.lm.to_dict() if self.lm else None,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load_checkpoint(cls, path: str) -> "HinaAIAgent":
        if path.lower().endswith(".pt") and TORCH_AVAILABLE:
            lm, tok, kb, steps, loss = TorchCausalTransformerLM.load_pt(path)
            agent = cls.__new__(cls)
            agent.backend_engine = "torch"
            agent.knowledge_base = kb
            agent.training_steps = steps
            agent.last_loss = loss
            agent.tokenizer = tok
            agent.lm = lm
            agent.tools = agent._default_tools()
            return agent
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        agent = cls.__new__(cls)
        agent.backend_engine = "pure_python"
        agent.knowledge_base = payload.get("knowledge_base", [])
        agent.training_steps = int(payload.get("training_steps", 0))
        agent.last_loss = float(payload.get("last_loss", 0.0))
        agent.tokenizer = WordTokenizer.from_dict(payload["tokenizer"])
        agent.lm = MultiLayerTransformerLM.from_dict(payload["lm"])
        agent.tools = agent._default_tools()
        return agent

    def stats(self) -> dict:
        device_str = str(self.lm.device_obj) if (self.backend_engine == "torch" and self.lm and hasattr(self.lm, "device_obj")) else "cpu_pure_python"
        return {
            "engine": self.backend_engine,
            "device": device_str,
            "vocab_size": self.lm.vocab_size if self.lm else 0,
            "layers": self.lm.n_layers if self.lm else 0,
            "heads": self.lm.n_heads if self.lm else 0,
            "d_model": self.lm.d_model if self.lm else 0,
            "parameters": self.lm.param_count() if self.lm else 0,
            "knowledge_docs": len(self.knowledge_base),
            "training_steps": self.training_steps,
            "last_loss": self.last_loss,
        }

    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        """BM25-weighted retrieval over knowledge_base with recency tie-breaking."""
        stop = {
            "what", "does", "is", "the", "a", "an", "how", "who", "are", "you", "my", "me", "i",
            "to", "for", "and", "or", "of", "in", "on", "with", "this", "that", "do", "can", "it",
            "tell", "about", "why", "where", "when", "give", "please", "any", "some", "have",
        }
        q_tokens = [w for w in re.findall(r"[a-z0-9_]+", query.lower()) if w not in stop]
        if not q_tokens:
            q_tokens = re.findall(r"[a-z0-9_]+", query.lower())
        if not q_tokens or not self.knowledge_base:
            return []

        N = len(self.knowledge_base)
        doc_tokens_list = [re.findall(r"[a-z0-9_]+", d.lower()) for d in self.knowledge_base]
        avg_dl = max(sum(len(dt) for dt in doc_tokens_list) / N, 1.0)
        df: Dict[str, int] = {}
        for dt in doc_tokens_list:
            for term in set(dt):
                df[term] = df.get(term, 0) + 1

        k1, b = 1.4, 0.75
        scored = []
        unique_q = set(q_tokens)
        all_query_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        for idx, doc in enumerate(self.knowledge_base):
            dt = doc_tokens_list[idx]
            dl = len(dt)
            tf_map: Dict[str, int] = {}
            for w in dt:
                tf_map[w] = tf_map.get(w, 0) + 1
            bm25 = 0.0
            hits = 0
            for q in unique_q:
                tf = tf_map.get(q, 0)
                if tf > 0:
                    hits += 1
                    idf = math.log((N - df.get(q, 0) + 0.5) / (df.get(q, 0) + 0.5) + 1.0)
                    bm25 += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl)))
            if hits > 0:
                q_bonus = 0.0
                if "<HINA>" in doc:
                    q_side = set(re.findall(r"[a-z0-9_]+", doc.split("<HINA>", 1)[0].lower()))
                    q_bonus += 0.5 * (len(unique_q & q_side) / max(len(unique_q), 1))
                    q_bonus += 0.25 * (len(all_query_tokens & q_side) / max(len(all_query_tokens), 1))
                recency = 0.04 * (idx / max(N, 1))
                scored.append((bm25 + q_bonus + recency, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def respond(self, user_prompt: str, temperature: float = 0.15) -> dict:
        if user_prompt.startswith("/calc "):
            expr = user_prompt[6:]
            return {"backend": "tool:calc", "context": [], "reply": self.tools["calc"](expr)}
        if user_prompt.strip() == "/docs":
            return {"backend": "tool:docs", "context": self.knowledge_base, "reply": self.tools["docs"]("")}

        context = self.retrieve(user_prompt)

        backend_tag = (
            f"hina_torch_{self.lm.device_obj.type}_v3"
            if (self.backend_engine == "torch" and hasattr(self.lm, "device_obj"))
            else "hina_transformer_v3_local"
        )
        max_new_toks = 48 if self.backend_engine == "torch" else 24

        eos_id = self.tokenizer.token_to_id["<EOS>"]
        if context:
            top_ctx = context[0]
            if "<HINA>" in top_ctx:
                q_part, a_part = top_ctx.split("<HINA>", 1)
                clean_answer = a_part.strip()
                seed_text = f"{q_part.strip()} <HINA>"
                seed_tokens = self.tokenizer.encode(seed_text, add_bos=True, add_eos=False)[: self.lm.max_seq - 16]
                gen_ids = self.lm.generate(
                    seed_tokens, max_new=max_new_toks, temperature=temperature, top_k=12, top_p=0.9, eos_id=eos_id
                )
                cont = self.tokenizer.decode(gen_ids[len(seed_tokens) :]).strip()
                cont_words = set(re.findall(r"[a-z0-9_]+", cont.lower()))
                ans_words = set(re.findall(r"[a-z0-9_]+", clean_answer.lower()))
                coherent = len(cont_words) >= 4 and (len(cont_words & ans_words) / max(len(cont_words), 1)) >= 0.70
                if self.backend_engine == "torch" and coherent and self.last_loss <= 0.35:
                    reply = cont
                else:
                    reply = clean_answer if (clean_answer and (not coherent or self.last_loss > 0.2)) else cont
            else:
                seed_tokens = self.tokenizer.encode(top_ctx, add_bos=True, add_eos=False)[:6]
                gen_ids = self.lm.generate(
                    seed_tokens, max_new=max_new_toks, temperature=temperature, top_k=12, top_p=0.9, eos_id=eos_id
                )
                cont = self.tokenizer.decode(gen_ids).strip()
                cont_words = set(re.findall(r"[a-z0-9_]+", cont.lower()))
                ctx_words = set(re.findall(r"[a-z0-9_]+", top_ctx.lower()))
                coherent = len(cont_words) >= 4 and (len(cont_words & ctx_words) / max(len(cont_words), 1)) >= 0.70
                reply = top_ctx.strip() if (not coherent or self.last_loss > 0.2) else cont
        else:
            seed_tokens = self.tokenizer.encode(f"<USER> {user_prompt} <HINA>", add_bos=True, add_eos=False)[
                : self.lm.max_seq - 16
            ]
            unk_id = self.tokenizer.token_to_id.get("<UNK>", -1)
            known_ratio = sum(1 for t in seed_tokens if t != unk_id) / max(len(seed_tokens), 1)
            if known_ratio < 0.75:
                topic = " ".join(user_prompt.strip().split()[:8])
                reply = (
                    f"Hmm, I haven't learned much about '{topic}' in offline Core mode yet — "
                    "switch to H.I.N.A Pro for full reasoning, or teach me with 'remember ...'."
                )
            else:
                gen_ids = self.lm.generate(
                    seed_tokens, max_new=max_new_toks, temperature=temperature, top_k=12, top_p=0.9, eos_id=eos_id
                )
                cont = self.tokenizer.decode(gen_ids[len(seed_tokens) :]).strip()
                reply = cont if (len(cont.split()) >= 5 and self.last_loss <= 0.25) else (
                    "I'm listening! Tell me what you're thinking or switch to H.I.N.A Pro if you want deeper help."
                )
        return {"backend": backend_tag, "context": context, "reply": reply}


def _load_corpus_file(path: str) -> List[str]:
    docs: List[str] = []
    if path.lower().endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("content") or f"{obj.get('prompt', '')} {obj.get('reply', '')}"
                    if str(txt).strip():
                        docs.append(str(txt).strip())
                except json.JSONDecodeError:
                    docs.append(line)
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(line.strip())
    return docs


def main():
    parser = argparse.ArgumentParser(description="Hina LLM AI v3.2 (PyTorch CUDA + Pure-Python Causal Transformer)")
    parser.add_argument("--prompt", type=str, default="What is DynamicalStudios?", help="Prompt to run")
    parser.add_argument("--train-file", type=str, default="", help="Train on custom .txt or .jsonl dataset")
    parser.add_argument("--epochs", type=int, default=40, help="Epochs for --train-file")
    parser.add_argument("--gpu", action="store_true", help="Use PyTorch CUDA Transformer engine (5M+ params)")
    parser.add_argument("--save", type=str, default="", help="Save trained model checkpoint (.json or .pt)")
    parser.add_argument("--load", type=str, default="", help="Load model checkpoint (.json or .pt)")
    parser.add_argument("--stats", action="store_true", help="Print model architecture stats")
    parser.add_argument("--interactive", action="store_true", help="Run interactive chat loop")
    args = parser.parse_args()

    if args.load:
        agent = HinaAIAgent.load_checkpoint(args.load)
    else:
        eng = "torch" if (args.gpu and TORCH_AVAILABLE) else "pure_python"
        agent = HinaAIAgent(backend_engine=eng)
    if args.train_file:
        docs = _load_corpus_file(args.train_file)
        loss = agent.fit(docs, epochs=args.epochs)
        print(f"Trained on {len(docs)} docs -> loss={loss:.4f}")
    if args.save:
        agent.save_checkpoint(args.save)
    if args.stats:
        print(json.dumps(agent.stats(), indent=2))
        if not args.interactive:
            return

    if args.interactive:
        print("Hina LLM AI v3.0 ready. Type 'exit' to quit.")
        while True:
            try:
                q = input("You: ").strip()
            except EOFError:
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            res = agent.respond(q)
            print(f"[{res['backend']}] Hina: {res['reply']}")
    else:
        res = agent.respond(args.prompt)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
