"""Step 5: why did the verifier flag an answer?  Retrieval miss vs. misreading.

For every test response a top-k NLI detector flags, take the sentence that drove
the flag (lowest support among the chunks it saw) and ask:

  1. Annotated span   - the sentence overlaps a human-annotated hallucination span.
  2. Retrieval miss   - humans found no problem, and some chunk the TF-IDF search
                        did NOT pass to the verifier entails the sentence (p >= 0.5).
  3. Split evidence   - no single chunk reaches p >= 0.5, but the top-3 chunks
                        concatenated into one premise do.
  4. Non-claim        - as 5, but the sentence is boilerplate that makes no claim
                        ("Based on the passages, ...", "Let me know if ...").
  5. Misread          - humans found no problem, yet the verifier finds no support in
                        any chunk, alone or combined (paraphrase, inference, NLI error).

Writes outputs/tables/diagnosis.csv and diagnosis_examples.json.
"""
from __future__ import annotations

import json
import pickle
import re

import numpy as np
import pandas as pd

from common import DATA, ENTAIL, KS, TAB
from evaluate import topk_mask
from nli import NLIScorer, clean_hyp

CATS = ["Annotated span", "Retrieval miss", "Split evidence", "Non-claim", "Misread"]
# boilerplate / meta sentences that make no claim about the evidence ("Based on the passages, ...")
META = re.compile(r"\b(passages?|provided|context|based on|according to the|I hope|let me know|note that|in summary|"
                  r"summary|here (is|are)|the (text|article|news|information) (does|do)|not (mention|provide|specif)|"
                  r"I (cannot|can't|don't))\b", re.I)


def main() -> None:
    resp = pd.read_pickle(DATA / "responses.pkl")
    resp["uid"] = resp.published_split + "-" + resp.id.astype(str)
    resp = resp.set_index("uid")
    scores = pd.read_pickle(DATA / "scores.pkl")
    test = scores[scores.split == "test"]
    nli = pickle.loads((DATA / "nli_scores.pkl").read_bytes())
    ret = pickle.loads((DATA / "retrieval.pkl").read_bytes())
    thr = json.loads((TAB / "thresholds.json").read_text())

    cases = []
    for k in [str(k) for k in KS]:
        t = thr[f"NLI k={k}"]
        flagged = test[test[f"score_nli_k{k}"] >= t]
        for r in flagged.itertuples():
            ent, sim = nli[r.uid]["ent"], ret[r.uid]
            m = topk_mask(sim, k)
            sup = np.where(m, ent, -1).max(axis=1)
            s = int(np.argmin(sup))
            c_full = int(np.argmax(ent[s]))
            rank = int((sim[s] > sim[s, c_full]).sum()) + 1     # TF-IDF rank of the best-entailing chunk
            cases.append({"k": k, "uid": r.uid, "y": r.y, "sent": s, "cut": ENTAIL,
                          "sent_in_span": resp.at[r.uid, "sent_y"][s], "sup_k": float(sup[s]),
                          "sup_all": float(ent[s, c_full]), "best_chunk": c_full, "best_rank": rank,
                          "best_seen": bool(m[s, c_full]), "seen": np.where(m[s])[0].tolist(),
                          "top3": np.argsort(-sim[s], kind="stable")[:3].tolist(),
                          "unflagged_with_all": bool(r.score_nli_kall < thr["NLI k=all"])})
    cases = pd.DataFrame(cases)

    # concatenated-evidence check (top-3 TF-IDF chunks joined into one premise); reuses
    # nli_concat.py scores when available, otherwise scores only the cases that need it
    cpath = DATA / "nli_concat.pkl"
    if cpath.exists():
        cc = pickle.loads(cpath.read_bytes())
        concat = {(u, s): float(cc[u]["ent"][s]) for u, s in zip(cases.uid, cases.sent)}
    else:
        need = cases[(cases.sent_in_span == 0) & (cases.sup_all < cases.cut)]
        uniq = need.drop_duplicates(["uid", "sent"])
        scorer = NLIScorer(max_length=512)
        prem, hyp = [], []
        for r in uniq.itertuples():
            ch = resp.at[r.uid, "chunks"]
            b, e = resp.at[r.uid, "sents"][r.sent]
            prem.append(" ".join(ch[i] for i in sorted(r.top3)))
            hyp.append(clean_hyp(resp.at[r.uid, "output"][b:e]))
        concat = dict(zip(zip(uniq.uid, uniq.sent), scorer.score(prem, hyp, batch_size=16)[:, 0]))
    cases["sup_concat"] = [concat.get((u, s), np.nan) for u, s in zip(cases.uid, cases.sent)]
    cases["meta"] = [bool(META.search(clean_hyp(resp.at[u, "output"][slice(*resp.at[u, "sents"][s])])))
                     for u, s in zip(cases.uid, cases.sent)]

    def cat(r):
        if r.sent_in_span:
            return "Annotated span"
        if r.sup_all >= r.cut:
            return "Retrieval miss" if not r.best_seen else "Misread"
        if r.sup_concat >= r.cut:
            return "Split evidence"
        return "Non-claim" if r.meta else "Misread"
    cases["category"] = cases.apply(cat, axis=1)
    cases["outcome"] = np.where(cases.y == 1, "TP", "FP")
    cases.drop(columns=["seen", "top3"]).to_csv(TAB / "diagnosis_cases.csv", index=False)

    summ = (cases.groupby(["k", "outcome", "category"]).size().unstack("category", fill_value=0)
            .reindex(columns=CATS, fill_value=0))
    print(summ)
    summ.to_csv(TAB / "diagnosis.csv")
    extra = cases.groupby("k").agg(flagged=("uid", "size"), fp=("y", lambda v: int((v == 0).sum())),
                                   miss_rank_median=("best_rank", lambda v: float(np.median(v))),
                                   fp_cleared_by_all=("unflagged_with_all", "mean"))
    miss = cases[cases.category == "Retrieval miss"]
    extra["miss_rank_median"] = miss.groupby("k").best_rank.median()
    extra["fp_cleared_by_all"] = cases[cases.y == 0].groupby("k").unflagged_with_all.mean()
    print(extra)
    extra.to_csv(TAB / "diagnosis_extra.csv")

    # worked examples: one retrieval miss and one misread from the k=1 / k=3 detectors
    ex = {}
    for name, sub in [("retrieval_miss", cases[(cases.category == "Retrieval miss") & (cases.k.isin(["1", "3"]))]),
                      ("misread", cases[(cases.category == "Misread") & (cases.y == 0) & (cases.k == "3")]),
                      ("nonclaim", cases[(cases.category == "Non-claim") & (cases.k == "3")]),
                      ("split", cases[(cases.category == "Split evidence") & (cases.k == "3")])]:
        if sub.empty:
            continue
        sub = sub.assign(L=[len(resp.at[u, "output"][slice(*resp.at[u, "sents"][s])]) for u, s in zip(sub.uid, sub.sent)])
        sub = sub[(sub.L > 40) & (sub.L < 200)].sort_values("sup_all", ascending=(name != "retrieval_miss"))
        items = []
        for r in sub.head(6).itertuples():
            row = resp.loc[r.uid]
            b, e = row.sents[r.sent]
            items.append({"uid": r.uid, "k": r.k, "task": row.task_type, "model": row.model, "y": int(r.y),
                          "query": row.query[:200], "sentence": clean_hyp(row.output[b:e]),
                          "seen_chunks": [{"rank": i + 1, "ent": round(float(nli[r.uid]["ent"][r.sent, c]), 3),
                                           "text": row.chunks[c]} for i, c in enumerate(
                              sorted(r.seen, key=lambda c: -ret[r.uid][r.sent, c]))],
                          "best_chunk": {"rank": r.best_rank, "ent": round(r.sup_all, 3), "text": row.chunks[r.best_chunk]},
                          "sup_concat": None if np.isnan(r.sup_concat) else round(float(r.sup_concat), 3),
                          "cut": round(r.cut, 3), "spans": [s["text"] for s in row.spans]})
        ex[name] = items
    (TAB / "diagnosis_examples.json").write_text(json.dumps(ex, indent=1, default=str))


if __name__ == "__main__":
    main()
