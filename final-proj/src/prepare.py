"""Step 1: download RAGTruth, run quality checks, build source-grouped splits.

Writes data/responses.pkl (one row per response, with sentence spans,
sentence labels and evidence chunks) and outputs/tables/data_checks.json.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from datasets import load_dataset

from common import DATA, DATASET, SEED, TAB, TASKS, chunk_evidence, split_sentences

N_VAL_SOURCES = 25    # per task, taken from the published training split
N_TEST_SOURCES = 50   # per task, taken from the published test split


def load() -> pd.DataFrame:
    ds = load_dataset(DATASET)
    frames = []
    for split in ("train", "test"):
        df = ds[split].to_pandas()
        df["published_split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["source_id"] = df.context.map(lambda s: hashlib.md5(s.encode()).hexdigest()[:12])
    df["spans"] = df.hallucination_labels.map(json.loads)
    df["y"] = df.spans.map(lambda s: int(len(s) > 0))
    return df


def checks(df: pd.DataFrame) -> dict:
    out: dict = {}
    for split, g in df.groupby("published_split"):
        out[split] = {
            "responses": len(g),
            "hallucinated": int(g.y.sum()),
            "rate": round(g.y.mean(), 4),
            "sources": int(g.source_id.nunique()),
            "quality": g.quality.value_counts().to_dict(),
            "task": g.task_type.value_counts().to_dict(),
        }
    out["missing_fields"] = {c: int(df[c].isna().sum()) for c in ["context", "output", "hallucination_labels"]}
    out["empty_outputs"] = int((df.output.str.strip() == "").sum())
    out["duplicate_ids_within_split"] = int(df.duplicated(["published_split", "id"]).sum())
    out["duplicate_source_output_pairs"] = int(df.duplicated(["source_id", "output"]).sum())
    tr = set(df.loc[df.published_split == "train", "source_id"])
    te = set(df.loc[df.published_split == "test", "source_id"])
    out["source_overlap_train_test"] = len(tr & te)
    # span offsets must reproduce the annotated text
    bad = total = 0
    for o, spans in zip(df.output, df.spans):
        for s in spans:
            total += 1
            bad += o[s["start"]:s["end"]] != s["text"]
    out["span_offset_mismatch"] = {"bad": bad, "total": total}
    lt = pd.Series([s["label_type"] for sp in df.spans for s in sp]).value_counts()
    out["span_label_types"] = lt.to_dict()
    out["implicit_true_spans"] = int(sum(s.get("implicit_true", False) for sp in df.spans for s in sp))
    return out


def sentence_labels(output: str, sents: list[tuple[int, int]], spans: list[dict]) -> list[int]:
    return [int(any(s["start"] < e and s["end"] > b for s in spans)) for b, e in sents]


def main() -> None:
    df = load()
    info = checks(df)

    keep = df.task_type.isin(TASKS) & (df.quality == "good")
    info["filtered"] = {
        "not_in_tasks": int((~df.task_type.isin(TASKS)).sum()),
        "truncated_in_tasks": int((df.task_type.isin(TASKS) & (df.quality == "truncated")).sum()),
        "incorrect_refusal_in_tasks": int((df.task_type.isin(TASKS) & (df.quality == "incorrect_refusal")).sum()),
    }
    df = df[keep].copy()
    df = df.drop_duplicates(["source_id", "output"]).reset_index(drop=True)

    df["sents"] = df.output.map(split_sentences)
    df = df[df.sents.map(len) > 0].copy()
    df["sent_y"] = [sentence_labels(o, s, sp) for o, s, sp in zip(df.output, df.sents, df.spans)]
    df["chunks"] = df.context.map(chunk_evidence)
    df["n_sents"] = df.sents.map(len)
    df["n_chunks"] = df.chunks.map(len)

    # source-grouped splits: every response that shares an evidence document stays together
    rng = np.random.default_rng(SEED)
    df["split"] = "train"
    for task in TASKS:
        tr_src = sorted(df.loc[(df.published_split == "train") & (df.task_type == task), "source_id"].unique())
        te_src = sorted(df.loc[(df.published_split == "test") & (df.task_type == task), "source_id"].unique())
        val = set(rng.choice(tr_src, N_VAL_SOURCES, replace=False))
        tst = set(rng.choice(te_src, N_TEST_SOURCES, replace=False))
        df.loc[df.source_id.isin(val), "split"] = "val"
        df.loc[df.source_id.isin(tst), "split"] = "test"
        df.loc[(df.published_split == "test") & ~df.source_id.isin(tst) & (df.task_type == task), "split"] = "test_rest"

    assert not set(df[df.split == "train"].source_id) & set(df[df.split.isin(["val", "test"])].source_id)
    assert not set(df[df.split == "val"].source_id) & set(df[df.split == "test"].source_id)

    summ = df.groupby(["split", "task_type"]).agg(
        responses=("y", "size"), sources=("source_id", "nunique"), pos_rate=("y", "mean"),
        sents=("n_sents", "mean"), chunks=("n_chunks", "mean")).round(3)
    print(summ)
    sub = df[df.split.isin(["val", "test"])]
    pairs = int((sub.n_sents * sub.n_chunks).sum())
    print("exhaustive NLI pairs (val+test):", pairs)
    info["splits"] = {f"{a}|{b}": r for (a, b), r in summ.to_dict("index").items()}
    info["exhaustive_pairs_val_test"] = pairs
    info["sentence_positive_rate"] = round(float(np.mean([v for l in df.sent_y for v in l])), 4)

    df.drop(columns=["input_str", "hallucination_labels"]).to_pickle(DATA / "responses.pkl")
    (TAB / "data_checks.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps({k: info[k] for k in ["missing_fields", "duplicate_source_output_pairs",
                                           "source_overlap_train_test", "span_offset_mismatch", "filtered"]}, indent=1))


if __name__ == "__main__":
    main()
