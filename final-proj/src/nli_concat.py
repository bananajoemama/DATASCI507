"""Step 3b: concatenated-evidence NLI variant.

Instead of scoring each retrieved chunk separately and taking the max, the top-3
TF-IDF chunks for a sentence are joined (in document order) into one premise, so
support that is spread over neighbouring passages can be recognised.  One pair per
answer sentence.  Writes data/nli_concat.pkl: {uid: {"ent": [S], "con": [S]}}.
"""
from __future__ import annotations

import pickle
import sys
import time

import numpy as np
import pandas as pd

from common import DATA
from nli import NLIScorer, clean_hyp, uid

K_CONCAT = 3


def main() -> None:
    df = pd.read_pickle(DATA / "responses.pkl")
    df = df[df.split.isin(["val", "test"])].reset_index(drop=True)
    ret = pickle.loads((DATA / "retrieval.pkl").read_bytes())
    scorer = NLIScorer(threads=int(sys.argv[1]) if len(sys.argv) > 1 else None, max_length=512)
    prem, hyp, owner = [], [], []
    for r in df.itertuples():
        sim = ret[uid(r)]
        for si, (b, e) in enumerate(r.sents):
            top = sorted(np.argsort(-sim[si], kind="stable")[:K_CONCAT])
            prem.append(" ".join(r.chunks[c] for c in top))
            hyp.append(clean_hyp(r.output[b:e]))
            owner.append((uid(r), si, len(r.sents)))
    samp = np.random.default_rng(0).choice(len(prem), 500, replace=False)
    print(len(prem), "pairs; truncation rate", scorer.truncation_rate([prem[i] for i in samp], [hyp[i] for i in samp]), flush=True)
    t0 = time.time()
    p = scorer.score(prem, hyp, batch_size=16)
    print(f"{len(prem) / (time.time() - t0):.1f} pairs/s", flush=True)
    out: dict = {}
    for (u, si, S), (e, c) in zip(owner, p):
        d = out.setdefault(u, {"ent": np.zeros(S, np.float32), "con": np.zeros(S, np.float32)})
        d["ent"][si], d["con"][si] = e, c
    (DATA / "nli_concat.pkl").write_bytes(pickle.dumps(out))
    print("done", len(out))


if __name__ == "__main__":
    main()
