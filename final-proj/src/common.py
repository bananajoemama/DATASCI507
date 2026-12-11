"""Shared paths, constants and text utilities."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for p in (DATA, OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 507
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
DATASET = "wandb/RAGTruth-processed"
TASKS = ("QA", "Summary")          # plain-text evidence; Data2txt left as an extension
KS = (1, 3, 5)                     # evidence chunks per answer sentence; "all" added separately
CHUNK_SENTS = 3                    # sentences per evidence chunk
CHUNK_MAX_WORDS = 90
ENTAIL = 0.5                       # entailment probability counted as "supported" in diagnostics

_SENT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[.,'][A-Za-z0-9]+)*")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_MARKER_RE = re.compile(r"^(?:\d{1,2}[.)]|[-*•]|[A-Za-z][.)])$")


def split_sentences(text: str, min_words: int = 3) -> list[tuple[int, int]]:
    """Return (start, end) character offsets of sentences.

    Splits on line breaks and sentence-final punctuation; fragments shorter
    than `min_words` are merged into the previous sentence.
    """
    spans: list[tuple[int, int]] = []
    pending: int | None = None   # start of a bare list marker ("2.", "-") waiting for its item
    for line in re.finditer(r"[^\n]+", text):
        ls, le = line.span()
        seg = text[ls:le]
        cuts = [0] + [m.end() for m in _SENT_RE.finditer(seg)] + [len(seg)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            piece = seg[a:b]
            lead = len(piece) - len(piece.lstrip())
            s, e = ls + a + lead, ls + a + len(piece.rstrip())
            if e <= s:
                continue
            if _MARKER_RE.match(text[s:e]):
                pending = s if pending is None else pending
                continue
            if pending is not None:
                s, pending = pending, None
            if spans and len(_WORD_RE.findall(text[s:e])) < min_words:
                spans[-1] = (spans[-1][0], e)
            else:
                spans.append((s, e))
    # a short first fragment (e.g. "Sure!") is merged forward
    if len(spans) > 1 and len(_WORD_RE.findall(text[spans[0][0]:spans[0][1]])) < min_words:
        spans = [(spans[0][0], spans[1][1])] + spans[2:]
    return spans


def chunk_evidence(context: str) -> list[str]:
    """Split evidence into chunks of up to CHUNK_SENTS sentences / CHUNK_MAX_WORDS words.

    Chunks never cross a blank-line boundary, so separate retrieved passages
    in QA stay separate.
    """
    chunks: list[str] = []
    for para in re.split(r"\n\s*\n", context):
        para = para.strip()
        if not para:
            continue
        sents = [para[s:e] for s, e in split_sentences(para, min_words=1)]
        cur: list[str] = []
        for s in sents:
            words = sum(len(x.split()) for x in cur) + len(s.split())
            if cur and (len(cur) >= CHUNK_SENTS or words > CHUNK_MAX_WORDS):
                chunks.append(" ".join(cur))
                cur = []
            cur.append(s)
        if cur:
            chunks.append(" ".join(cur))
    return chunks


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUM_RE.findall(text)]
