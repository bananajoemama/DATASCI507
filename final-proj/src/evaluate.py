"""Step 4: turn NLI matrices into detector scores, pick thresholds on validation,
and evaluate every detector on the held-out test sources.

Writes data/scores.pkl, outputs/tables/metrics.csv, metrics_by_group.csv,
recall_by_type.csv and outputs/tables/bootstrap.json.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, KS, SEED, TAB
from lexical import LEX_FEATS

N_BOOT = int(__import__("os").environ.get("N_BOOT", 1000))
K_LABELS = [str(k) for k in KS] + ["all"]


def topk_mask(sim: np.ndarray, k: str) -> np.ndarray:
    if k == "all" or int(k) >= sim.shape[1]:
        return np.ones_like(sim, dtype=bool)
    idx = np.argsort(-sim, axis=1, kind="stable")[:, :int(k)]
    m = np.zeros_like(sim, dtype=bool)
    np.put_along_axis(m, idx, True, axis=1)
    return m


def nli_features(nli: dict, ret: dict, uids: list[str], concat: dict | None = None) -> pd.DataFrame:
    rows = []
    for u in uids:
        ent, con, sim = nli[u]["ent"], nli[u]["con"], ret[u]
        f = {"uid": u}
        if concat is not None:
            f["score_nli_concat"] = 1 - concat[u]["ent"].min()
            f["sup_mean_concat"] = concat[u]["ent"].mean()
            f["pairs_concat"] = len(concat[u]["ent"])
        for k in K_LABELS:
            m = topk_mask(sim, k)
            sup = np.where(m, ent, -1).max(axis=1)          # best entailment among chunks seen
            f[f"score_nli_k{k}"] = 1 - sup.min()              # risk = 1 - support of weakest sentence
            f[f"sup_mean_k{k}"] = sup.mean()
            f[f"con_max_k{k}"] = np.where(m, con, 0).max()
            f[f"pairs_k{k}"] = int(m.sum())
        rows.append(f)
    return pd.DataFrame(rows)


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    cand = np.unique(s)
    if len(cand) > 400:
        cand = np.quantile(s, np.linspace(0, 1, 401))
    f1s = [f1_score(y, s >= t, zero_division=0) for t in cand]
    return float(cand[int(np.argmax(f1s))])


def metrics(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    p = s >= t
    out = {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
           "f1": f1_score(y, p, zero_division=0), "accuracy": float(np.mean(p == y)),
           "balanced_acc": 0.5 * (recall_score(y, p, zero_division=0) + recall_score(1 - y, 1 - p, zero_division=0)),
           "flag_rate": float(p.mean())}
    if len(np.unique(s)) > 1 and len(np.unique(y)) > 1:
        out["auroc"], out["auprc"] = roc_auc_score(y, s), average_precision_score(y, s)
    else:
        out["auroc"], out["auprc"] = 0.5, float(y.mean())
    return out


def main() -> None:
    feats = pd.read_pickle(DATA / "features.pkl")
    nli = pickle.loads((DATA / "nli_scores.pkl").read_bytes())
    ret = pickle.loads((DATA / "retrieval.pkl").read_bytes())
    ev = feats[feats.split.isin(["val", "test"]) & feats.uid.isin(nli)].copy()
    cpath = DATA / "nli_concat.pkl"
    concat = pickle.loads(cpath.read_bytes()) if cpath.exists() else None
    ev = ev.merge(nli_features(nli, ret, ev.uid.tolist(), concat), on="uid")
    val, test = ev[ev.split == "val"].copy(), ev[ev.split == "test"].copy()
    print(f"val {len(val)} ({val.y.mean():.3f} pos), test {len(test)} ({test.y.mean():.3f} pos)")

    # optional extension: lexical + NLI features, fit on validation only (grouped CV for the threshold)
    k_comb = "all"
    comb_cols = LEX_FEATS + [f"score_nli_k{k_comb}", f"sup_mean_k{k_comb}", f"con_max_k{k_comb}"]
    if concat is not None:
        comb_cols += ["score_nli_concat", "sup_mean_concat"]
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, random_state=SEED))
    oof = np.zeros(len(val))
    for tr_i, te_i in GroupKFold(5).split(val, val.y, val.source_id):
        oof[te_i] = make().fit(val.iloc[tr_i][comb_cols], val.y.iloc[tr_i]).predict_proba(val.iloc[te_i][comb_cols])[:, 1]
    val["score_combined"] = oof
    test["score_combined"] = make().fit(val[comb_cols], val.y).predict_proba(test[comb_cols])[:, 1]

    detectors = {"Always negative": "score_always_neg", "Length only": "score_length",
                 "Lexical (TF-IDF + LR)": "score_lexical"}
    detectors |= {f"NLI k={k}": f"score_nli_k{k}" for k in K_LABELS}
    if concat is not None:
        detectors["NLI concat top-3"] = "score_nli_concat"
    detectors["Lexical + NLI (LR)"] = "score_combined"

    thresholds = {n: (1.0 if c == "score_always_neg" else best_threshold(val.y.values, val[c].values))
                  for n, c in detectors.items()}
    rows = []
    for n, c in detectors.items():
        m = metrics(test.y.values, test[c].values, thresholds[n])
        pk = n.split("k=")[-1] if "k=" in n else ("all" if "NLI" in n else None)
        if n == "NLI concat top-3":
            m["pairs_per_resp"] = test["pairs_concat"].mean()
        else:
            m["pairs_per_resp"] = test[f"pairs_k{pk}"].mean() if pk else 0.0
        rows.append({"detector": n, "threshold": thresholds[n], **m})
    tab = pd.DataFrame(rows)
    print(tab.round(3).to_string(index=False))
    tab.to_csv(TAB / "metrics.csv", index=False)

    # source-grouped bootstrap for CIs and paired differences
    rng = np.random.default_rng(SEED)
    srcs = test.source_id.unique()
    by_src = {s: np.where(test.source_id.values == s)[0] for s in srcs}
    boot = {n: {"f1": [], "recall": [], "auprc": [], "auroc": []} for n in detectors}
    for _ in range(N_BOOT):
        idx = np.concatenate([by_src[s] for s in rng.choice(srcs, len(srcs), replace=True)])
        y = test.y.values[idx]
        for n, c in detectors.items():
            m = metrics(y, test[c].values[idx], thresholds[n])
            for key in boot[n]:
                boot[n][key].append(m[key])
    ci = {n: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}
          for n, d in boot.items()}
    diffs = {}
    pairs = [("NLI concat top-3", "Lexical (TF-IDF + LR)"), ("NLI concat top-3", "NLI k=3")] if concat else []
    for a, b in pairs + [("NLI k=all", "Lexical (TF-IDF + LR)"), ("NLI k=3", "Lexical (TF-IDF + LR)"),
                 ("NLI k=all", "NLI k=1"), ("NLI k=all", "NLI k=3"), ("Lexical + NLI (LR)", "NLI k=all"),
                 ("Lexical (TF-IDF + LR)", "Length only")]:
        diffs[f"{a} - {b}"] = {k: {"mean": float(np.mean(np.subtract(boot[a][k], boot[b][k]))),
                                   "ci": [float(np.percentile(np.subtract(boot[a][k], boot[b][k]), q)) for q in (2.5, 97.5)]}
                               for k in ("f1", "auprc", "recall")}
    (TAB / "bootstrap.json").write_text(json.dumps({"ci": ci, "diffs": diffs, "n_boot": N_BOOT,
                                                    "test_sources": int(len(srcs))}, indent=1))

    # breakdowns by task and generating model (AUPRC is threshold-free; recall uses val thresholds)
    grp = []
    for col in ("task_type", "model"):
        for g, sub in test.groupby(col):
            for n in [d for d in ("Lexical (TF-IDF + LR)", "NLI k=3", "NLI k=all", "NLI concat top-3") if d in detectors]:
                m = metrics(sub.y.values, sub[detectors[n]].values, thresholds[n])
                grp.append({"by": col, "group": g, "detector": n, "n": len(sub), "pos_rate": sub.y.mean(), **m})
    pd.DataFrame(grp).to_csv(TAB / "metrics_by_group.csv", index=False)

    # recall by annotated hallucination type
    resp = pd.read_pickle(DATA / "responses.pkl")
    resp["uid"] = resp.published_split + "-" + resp.id.astype(str)
    types = resp.set_index("uid").spans.map(lambda sp: sorted({s["label_type"] for s in sp}))
    test["types"] = test.uid.map(types)
    rt = []
    for t in sorted({t for ts in test.types for t in ts}):
        sub = test[test.types.map(lambda ts: t in ts)]
        for n in [d for d in ("Lexical (TF-IDF + LR)", "NLI k=3", "NLI k=all", "NLI concat top-3") if d in detectors]:
            rt.append({"type": t, "n": len(sub), "detector": n,
                       "recall": float((sub[detectors[n]] >= thresholds[n]).mean())})
    pd.DataFrame(rt).to_csv(TAB / "recall_by_type.csv", index=False)
    print(pd.DataFrame(rt).pivot(index="type", columns="detector", values="recall").round(3))

    # sentence-level discrimination: does low support pick out the annotated sentences?
    sl = {"TF-IDF max sim": []} | {f"NLI k={k}": [] for k in K_LABELS} | ({"NLI concat top-3": []} if concat else {})
    ys = []
    rr = resp.set_index("uid")
    for u in test.uid:
        ys += list(rr.at[u, "sent_y"])
        sim = ret[u]
        sl["TF-IDF max sim"] += list(-sim.max(axis=1))
        for k in K_LABELS:
            sl[f"NLI k={k}"] += list(-np.where(topk_mask(sim, k), nli[u]["ent"], -1).max(axis=1))
        if concat:
            sl["NLI concat top-3"] += list(-concat[u]["ent"])
    ys = np.array(ys)
    sent_tab = pd.DataFrame([{"scorer": n, "n_sents": len(ys), "pos_rate": ys.mean(),
                              "auroc": roc_auc_score(ys, v), "auprc": average_precision_score(ys, v)}
                             for n, v in sl.items()])
    print(sent_tab.round(3).to_string(index=False))
    sent_tab.to_csv(TAB / "sentence_level.csv", index=False)

    keep = ["uid", "split", "task_type", "model", "source_id", "y"] + list(detectors.values()) + \
           [c for c in ev.columns if c.startswith(("pairs_", "sup_mean", "con_max"))]
    pd.concat([val, test])[keep].to_pickle(DATA / "scores.pkl")
    (TAB / "thresholds.json").write_text(json.dumps(thresholds, indent=1))


if __name__ == "__main__":
    main()
