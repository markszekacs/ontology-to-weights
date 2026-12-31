"""Portable, full-vocabulary result-conditioned residual.

Consumes pre-final-RMSNorm hidden states and frozen output-head weights supplied
by the user. No model is downloaded and no GPU is needed. This is a new
reference implementation, not a byte-for-byte reproduction of the FP16 run.
"""
from __future__ import annotations

import numpy as np


class Residual:
    def __init__(self, directions, counts, head, norm, *, bias=None, eps=1e-6):
        self.directions = np.asarray(directions, dtype=np.float64)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.head = np.asarray(head, dtype=np.float64)
        self.norm = np.asarray(norm, dtype=np.float64)
        self.bias = np.zeros(self.head.shape[0]) if bias is None else np.asarray(bias, dtype=np.float64)
        self.eps = float(eps)
        if self.head.ndim != 2 or self.directions.ndim != 2:
            raise ValueError("head and directions must be matrices")
        v, d = self.head.shape
        if d < 1 or v < 1 or self.norm.shape != (d,) or self.bias.shape != (v,) or self.directions.shape != (len(self.counts), d) or self.counts.ndim != 1 or len(set(self.counts)) != len(self.counts) or len(self.counts) == 0:
            raise ValueError("Incompatible decoder/residual dimensions")
        if not all(np.isfinite(a).all() for a in [self.directions, self.head, self.norm, self.bias]) or not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("Nonfinite parameters or invalid epsilon")
        self._indices = {int(c): i for i,c in enumerate(self.counts)}

    @classmethod
    def from_decoder(cls, path, counts):
        with np.load(path, allow_pickle=False) as data:
            head, norm = data["head"], data["norm"]
            values = np.asarray(sorted(set(int(c) for c in counts)), dtype=np.int64)
            return cls(np.zeros((len(values), head.shape[1])), values, head, norm, bias=data["bias"] if "bias" in data else None, eps=float(data["eps"]) if "eps" in data else 1e-6)

    def _index(self, counts):
        try:
            return np.array([self._indices[int(c)] for c in counts], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"No calibrated residual for count {exc.args[0]}") from exc

    def _forward(self, hidden, counts):
        h = np.asarray(hidden, dtype=np.float64)
        i = self._index(counts)
        if h.ndim != 2 or h.shape[1] != self.head.shape[1] or len(h) != len(i) or not np.isfinite(h).all():
            raise ValueError("Expected finite [batch, hidden_size] features")
        rms = np.sqrt(np.mean(h*h, axis=1, keepdims=True))
        x = h + rms * self.directions[i]
        scale = np.sqrt(np.mean(x*x, axis=1, keepdims=True) + self.eps)
        logits = (x/scale*self.norm) @ self.head.T + self.bias
        return logits, x, scale, rms, i

    def predict(self, hidden, counts):
        return self._forward(hidden, counts)[0].argmax(axis=1)

    def fit(self, hidden, counts, tokens, *, epochs=20, lr=0.1, batch_size=16, seed=180):
        h, c, t = np.asarray(hidden), np.asarray(counts), np.asarray(tokens)
        if t.ndim != 1 or t.dtype.kind not in "iu" or len(t) == 0 or len(h) != len(t) or len(c) != len(t) or np.any(t < 0) or np.any(t >= len(self.head)):
            raise ValueError("Training requires aligned hidden states, counts and valid target token IDs")
        if epochs < 1 or batch_size < 1 or not np.isfinite(lr) or lr <= 0:
            raise ValueError("Invalid training settings")
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(epochs):
            total = 0.
            indices = rng.permutation(len(t))
            for start in range(0, len(t), batch_size):
                batch = indices[start:start+batch_size]
                logits,x,scale,rms,i = self._forward(h[batch], c[batch])
                shifted = logits - logits.max(axis=1, keepdims=True)
                probs = np.exp(shifted); probs /= probs.sum(axis=1, keepdims=True)
                total += float(np.sum(-shifted[np.arange(len(batch)), t[batch]] + np.log(np.exp(shifted).sum(axis=1))))
                probs[np.arange(len(batch)), t[batch]] -= 1
                grad = (probs @ self.head) * self.norm / len(batch)
                grad_x = grad/scale - x*np.mean(grad*x, axis=1, keepdims=True)/(scale**3)
                update = np.zeros_like(self.directions)
                np.add.at(update, i, grad_x*rms)
                self.directions -= lr*update
            losses.append(total/len(t))
        return losses

    def save(self, path):
        with open(path, "wb") as stream:
            np.savez_compressed(stream, directions=self.directions, counts=self.counts, head=self.head, norm=self.norm, bias=self.bias, eps=self.eps)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            return cls(d["directions"], d["counts"], d["head"], d["norm"], bias=d["bias"], eps=float(d["eps"]))
