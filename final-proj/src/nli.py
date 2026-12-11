"""Step 3: score every (answer sentence, evidence chunk) pair with a frozen NLI cross-encoder.

The top-k settings are subsets of this exhaustive matrix, so one pass serves
k = 1, 3, 5 and "all" and lets the diagnosis ask whether a chunk outside the
top-k would have supported a flagged sentence.  Writes data/nli_scores.pkl:
{response_uid: {"ent": [S x C], "con": [S x C]}}.
"""
from __future__ import annotations

import pickle
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DATA, NLI_MODEL

_LEAD_MARKER = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+")


def clean_hyp(s: str) -> str:
    return _LEAD_MARKER.sub("", s).strip()


class NLIScorer:
    def __init__(self, threads: int | None = None, max_length: int = 320):
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = lab["entailment"], lab["contradiction"]
        self.max_length = max_length

    @torch.inference_mode()
    def score(self, premises: list[str], hyps: list[str], batch_size: int = 32) -> np.ndarray:
        """Return [N, 2] array of (entailment, contradiction) probabilities."""
        out = np.zeros((len(premises), 2), dtype=np.float32)
        if not premises:
            return out
        lens = [len(p) + len(h) for p, h in zip(premises, hyps)]
        order = np.argsort(lens)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            enc = self.tok([premises[j] for j in idx], [hyps[j] for j in idx], truncation="only_first",
                           max_length=self.max_length, padding=True, return_tensors="pt")
            p = self.model(**enc).logits.softmax(-1).numpy()
            out[idx, 0], out[idx, 1] = p[:, self.i_ent], p[:, self.i_con]
        return out

    def truncation_rate(self, premises: list[str], hyps: list[str]) -> float:
        n = [len(self.tok(p, h)["input_ids"]) for p, h in zip(premises, hyps)]
        return float(np.mean(np.array(n) > self.max_length))


def uid(row) -> str:
    return f"{row.published_split}-{row.id}"


def main() -> None:
    df = pd.read_pickle(DATA / "responses.pkl")
    df = df[df.split.isin(["val", "test"])].reset_index(drop=True)
    path = DATA / "nli_scores.pkl"
    done: dict = pickle.loads(path.read_bytes()) if path.exists() else {}
    scorer = NLIScorer(threads=int(sys.argv[1]) if len(sys.argv) > 1 else None)

    prem, hyp, owner = [], [], []
    for r in df.itertuples():
        if uid(r) in done:
            continue
        sents = [clean_hyp(r.output[b:e]) for b, e in r.sents]
        for si, s in enumerate(sents):
            for ci, c in enumerate(r.chunks):
                prem.append(c); hyp.append(s); owner.append((uid(r), si, ci, len(sents), len(r.chunks)))
    print(f"{len(done)} responses cached; {len(prem)} pairs to score", flush=True)
    sample = np.random.default_rng(0).choice(len(prem), min(2000, len(prem)), replace=False) if prem else []
    if len(sample):
        print("truncation rate:", scorer.truncation_rate([prem[i] for i in sample], [hyp[i] for i in sample]), flush=True)

    # score in blocks of whole responses so the cache can be saved as we go
    by_resp: dict[str, list[int]] = {}
    for i, o in enumerate(owner):
        by_resp.setdefault(o[0], []).append(i)
    keys = list(by_resp)
    t0, n_done = time.time(), 0
    for b in range(0, len(keys), 40):
        block = [i for k in keys[b:b + 40] for i in by_resp[k]]
        probs = scorer.score([prem[i] for i in block], [hyp[i] for i in block])
        for row, i in zip(probs, block):
            u, si, ci, S, C = owner[i]
            if u not in done:
                done[u] = {"ent": np.zeros((S, C), np.float32), "con": np.zeros((S, C), np.float32)}
            done[u]["ent"][si, ci], done[u]["con"][si, ci] = row
        n_done += len(block)
        path.write_bytes(pickle.dumps(done))
        rate = n_done / (time.time() - t0)
        print(f"{len(done)}/{len(df)} responses, {n_done}/{len(prem)} pairs, {rate:.1f} pairs/s, "
              f"eta {(len(prem) - n_done) / rate / 60:.0f} min", flush=True)
    print("done", len(done))


if __name__ == "__main__":
    main()
