"""Step 2: lexical features, TF-IDF retrieval, and the lexical / control classifiers.

Writes
  data/features.pkl   per-response lexical features and classifier scores
  data/retrieval.pkl  {uid: [S x C] TF-IDF similarity of each answer sentence to each chunk}
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, SEED, numbers, words
from nli import clean_hyp, uid

LEX_FEATS = ["cov_min", "cov_mean", "frac_low_cov", "tfidf_min", "tfidf_mean", "num_cov", "has_num",
             "log_tokens", "n_sents"]
LEN_FEATS = ["log_tokens", "n_sents"]


def content(ws: list[str]) -> list[str]:
    return [w for w in ws if w not in ENGLISH_STOP_WORDS and len(w) > 1]


def fit_vectorizer(train: pd.DataFrame) -> TfidfVectorizer:
    docs = [c for cs in train.chunks for c in cs]
    docs += [train.output.iloc[i][b:e] for i in range(len(train)) for b, e in train.sents.iloc[i]]
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, token_pattern=r"(?u)\b\w+\b")
    vec.fit(docs)
    return vec


def response_features(r, vec: TfidfVectorizer) -> tuple[dict, np.ndarray]:
    sents = [clean_hyp(r.output[b:e]) for b, e in r.sents]
    ev_words = set(words(r.context)) | set(words(r.query))
    ev_nums = set(numbers(r.context)) | set(numbers(r.query))
    covs = []
    for s in sents:
        cw = content(words(s))
        covs.append(np.mean([w in ev_words for w in cw]) if cw else 1.0)
    covs = np.array(covs)
    S = vec.transform(sents)
    C = vec.transform(r.chunks)
    sim = (S @ C.T).toarray()                 # rows L2-normalised, so this is cosine
    best = sim.max(axis=1)
    nums = numbers(r.output)
    f = {
        "cov_min": covs.min(), "cov_mean": covs.mean(), "frac_low_cov": float(np.mean(covs < 0.5)),
        "tfidf_min": best.min(), "tfidf_mean": best.mean(),
        "num_cov": float(np.mean([n in ev_nums for n in nums])) if nums else 1.0, "has_num": float(bool(nums)),
        "log_tokens": np.log1p(len(words(r.output))), "n_sents": len(sents),
    }
    return f, sim.astype(np.float32)


def main() -> None:
    df = pd.read_pickle(DATA / "responses.pkl")
    vec = fit_vectorizer(df[df.split == "train"])
    rows, retrieval = [], {}
    t0 = time.time()
    for r in df.itertuples():
        f, sim = response_features(r, vec)
        f["uid"] = uid(r)
        rows.append(f)
        if r.split in ("val", "test"):
            retrieval[f["uid"]] = sim
    print(f"features for {len(df)} responses in {time.time() - t0:.0f}s")
    feats = pd.DataFrame(rows)
    df["uid"] = [uid(r) for r in df.itertuples()]
    out = df[["uid", "split", "task_type", "model", "source_id", "y"]].merge(feats, on="uid")

    tr = out[out.split == "train"]
    models, coefs = {}, {}
    for name, cols in [("lexical", LEX_FEATS), ("length", LEN_FEATS)]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
        clf.fit(tr[cols], tr.y)
        out[f"score_{name}"] = clf.predict_proba(out[cols])[:, 1]
        coefs[name] = dict(zip(cols, np.round(clf[-1].coef_[0], 3).tolist()))
        models[name] = clf
        print(name, coefs[name])
    with open(DATA / "lexical_models.pkl", "wb") as fh:
        pickle.dump(models, fh)
    (DATA.parent / "outputs" / "tables" / "lexical_coefs.json").write_text(json.dumps(coefs, indent=1))
    out["score_always_neg"] = 0.0

    out.to_pickle(DATA / "features.pkl")
    (DATA / "retrieval.pkl").write_bytes(pickle.dumps(retrieval))
    with open(DATA / "tfidf.pkl", "wb") as fh:
        pickle.dump(vec, fh)


if __name__ == "__main__":
    main()
