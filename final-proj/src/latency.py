"""Step 6: end-to-end wall-clock latency per response for each detector.

Runs each detector one response at a time (as it would screen live traffic) on a
fixed sample of test responses, from raw text to score.  Writes
outputs/tables/latency.csv.
"""
from __future__ import annotations

import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import DATA, KS, SEED, TAB, split_sentences
from evaluate import topk_mask
from lexical import LEN_FEATS, LEX_FEATS, response_features
from nli import NLIScorer, clean_hyp, uid

N = 60


def main() -> None:
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    torch.set_num_threads(threads)
    df = pd.read_pickle(DATA / "responses.pkl")
    df = df[df.split == "test"].sample(N, random_state=SEED)
    vec = pickle.loads((DATA / "tfidf.pkl").read_bytes())
    models = pickle.loads((DATA / "lexical_models.pkl").read_bytes())
    scorer = NLIScorer()
    scorer.score(["warm up"], ["warm up"])

    rows = []
    for r in df.itertuples():
        t0 = time.perf_counter()
        f, _ = response_features(r, vec)
        X = pd.DataFrame([f])
        models["lexical"].predict_proba(X[LEX_FEATS])
        rows.append({"uid": uid(r), "detector": "Lexical (TF-IDF + LR)", "ms": 1e3 * (time.perf_counter() - t0), "pairs": 0})
        t0 = time.perf_counter()
        models["length"].predict_proba(X[LEN_FEATS])
        rows.append({"uid": uid(r), "detector": "Length only", "ms": 1e3 * (time.perf_counter() - t0), "pairs": 0})

        for k in [str(k) for k in KS] + ["all"]:
            t0 = time.perf_counter()
            sents = [clean_hyp(r.output[b:e]) for b, e in split_sentences(r.output)]
            sim = (vec.transform(sents) @ vec.transform(r.chunks).T).toarray()
            m = topk_mask(sim, k)
            si, ci = np.nonzero(m)
            p = scorer.score([r.chunks[c] for c in ci], [sents[s] for s in si])[:, 0]
            ent = np.full(m.shape, -1.0)
            ent[si, ci] = p
            _ = 1 - ent.max(axis=1).min()
            rows.append({"uid": uid(r), "detector": f"NLI k={k}", "ms": 1e3 * (time.perf_counter() - t0), "pairs": len(si)})

        t0 = time.perf_counter()
        sents = [clean_hyp(r.output[b:e]) for b, e in split_sentences(r.output)]
        sim = (vec.transform(sents) @ vec.transform(r.chunks).T).toarray()
        prem = [" ".join(r.chunks[c] for c in sorted(np.argsort(-sim[i], kind="stable")[:3])) for i in range(len(sents))]
        scorer.max_length = 512
        _ = 1 - scorer.score(prem, sents, batch_size=16)[:, 0].min()
        scorer.max_length = 320
        rows.append({"uid": uid(r), "detector": "NLI concat top-3", "ms": 1e3 * (time.perf_counter() - t0), "pairs": len(sents)})
    lat = pd.DataFrame(rows)
    summ = lat.groupby("detector").agg(median_ms=("ms", "median"), q25=("ms", lambda v: v.quantile(.25)),
                                       q75=("ms", lambda v: v.quantile(.75)), mean_pairs=("pairs", "mean"))
    summ["threads"] = threads
    print(summ.round(1))
    summ.to_csv(TAB / "latency.csv")
    lat.to_csv(TAB / "latency_raw.csv", index=False)


if __name__ == "__main__":
    main()
