"""Step 4b: compare detectors at a matched review budget.

Validation-chosen thresholds give each detector a different flag rate, which
confounds recall comparisons.  Here every detector flags the same share of test
responses (its highest-risk 30%, roughly the lexical detector's flag rate), and we
count how many hallucinated responses, by annotated type, each one catches.
Writes outputs/tables/budget.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA, SEED, TAB

BUDGET = 0.30
DETS = {"Length only": "score_length", "Lexical (TF-IDF + LR)": "score_lexical", "NLI k=1": "score_nli_k1",
        "NLI k=3": "score_nli_k3", "NLI k=5": "score_nli_k5", "NLI k=all": "score_nli_kall", "NLI concat top-3": "score_nli_concat",
        "Lexical + NLI (LR)": "score_combined"}


def main() -> None:
    sc = pd.read_pickle(DATA / "scores.pkl")
    test = sc[sc.split == "test"].copy()
    resp = pd.read_pickle(DATA / "responses.pkl")
    resp["uid"] = resp.published_split + "-" + resp.id.astype(str)
    types = resp.set_index("uid").spans.map(lambda sp: {s["label_type"].split()[-1] if "Conflict" in s["label_type"]
                                                        else "Baseless" for s in sp})
    test["conflict"] = test.uid.map(lambda u: "Conflict" in types[u])
    test["baseless"] = test.uid.map(lambda u: "Baseless" in types[u])
    rng = np.random.default_rng(SEED)
    jitter = rng.uniform(0, 1e-9, len(test))       # break exact ties at random
    n_flag = int(round(BUDGET * len(test)))
    rows = []
    for name, col in DETS.items():
        order = np.argsort(-(test[col].values + jitter))
        flag = np.zeros(len(test), bool)
        flag[order[:n_flag]] = True
        y = test.y.values.astype(bool)
        rows.append({"detector": name, "flagged": n_flag, "caught": int((flag & y).sum()), "positives": int(y.sum()),
                     "recall": (flag & y).sum() / y.sum(), "precision": (flag & y).sum() / n_flag,
                     "recall_conflict": flag[test.conflict.values].mean(),
                     "recall_baseless": flag[test.baseless.values].mean(),
                     "n_conflict": int(test.conflict.sum()), "n_baseless": int(test.baseless.sum())})
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv(TAB / "budget.csv", index=False)


if __name__ == "__main__":
    main()
