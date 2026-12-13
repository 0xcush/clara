"""Integer vs float greedy agreement, position by position, bucketed by the float model's top-1/top-2 margin."""

import math
from dataclasses import dataclass, field

import numpy as np

BUCKETS = (0.0, 0.1, 0.5, 1.0, 2.0, math.inf)


@dataclass
class FidelityReport:
    positions: list                 # (sequence, position, int token, float token, agree, float margin)
    buckets: tuple = BUCKETS
    saturation: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.positions)

    @property
    def disagreements(self):
        return sum(1 for p in self.positions if not p[4])

    @property
    def rate(self):
        return self.disagreements / self.n if self.n else 0.0

    def by_margin(self):
        out = []
        for lo, hi in zip(self.buckets, self.buckets[1:]):
            sel = [p for p in self.positions if lo <= p[5] < hi]
            bad = sum(1 for p in sel if not p[4])
            out.append({"margin": [lo, hi], "n": len(sel), "disagree": bad, "rate": bad / len(sel) if sel else None})
        return out

    def summary(self):
        sat = sum(v[0] for v in self.saturation.values())
        tot = sum(v[1] for v in self.saturation.values())
        return {"positions": self.n, "disagree": self.disagreements, "rate": self.rate,
                "agree_rate": 1 - self.rate if self.n else None, "by_margin": self.by_margin(),
                "saturated": sat, "activations": tot,
                "saturated_sites": {k: v for k, v in sorted(self.saturation.items()) if v[0]}}


def float_logits(float_model, seq):
    import torch

    with torch.no_grad():
        ids = torch.as_tensor(np.asarray(seq, dtype=np.int64)[None, :], device=float_model.device)
        out = float_model(input_ids=ids, use_cache=False)
    return out.logits[0].float().cpu().numpy().astype(np.float64)


def fidelity(int_model, float_model, token_sequences, backend="numpy"):
    """Per position: integer argmax == float argmax, and the float top-1 minus top-2 logit (the logits the float
    model returns, soft-capped where the model caps). One forward per sequence on each side, no cache."""
    rows, sat = [], {}
    for si, seq in enumerate(token_sequences):
        res = int_model.forward(np.asarray(seq)[None, :], backend=backend)
        for k, v in res.saturation.items():
            s = sat.setdefault(k, [0, 0])
            s[0] += v[0]
            s[1] += v[1]
        fl = float_logits(float_model, seq)
        top2 = np.sort(fl, axis=-1)[:, -2:]
        f_tok = np.argmax(fl, axis=-1)
        for t in range(fl.shape[0]):
            i_tok = int(res.tokens[0, t])
            rows.append((si, t, i_tok, int(f_tok[t]), i_tok == int(f_tok[t]), float(top2[t, 1] - top2[t, 0])))
    return FidelityReport(rows, saturation=sat)
