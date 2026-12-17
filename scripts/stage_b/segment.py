"""Lossless source slices. Scope is confined to RED train or the locked full-resume comparison."""

import itertools
import json
import re
import sys

from app.ml.user2 import User2ResumeSegmenter
from data_b import OUT, dump, local, rows, sha
from tokenizers import Tokenizer

tok = Tokenizer.from_file("models/user2-base/tokenizer.json")
tok.no_truncation()
tok.no_padding()


def offsets(text):
    return tok.encode(text, add_special_tokens=False).offsets


def size(text):
    return len(offsets(text))


class Adapter:
    version = "stage_b"

    def tokenizer(self, text, **kwargs):
        return {"input_ids": range(size(text)), "offset_mapping": offsets(text)}

    def input_length(self, text, role):
        return len(tok.encode("search_document: " + text).ids)


def fixed(text, width):
    bounds = offsets(text)
    n = len(bounds)

    def safe(i):
        return i == 0 or i == n or bounds[i - 1][1] <= bounds[i][0]

    i = 0
    while i < n:
        a = 0 if not i else bounds[i][0]
        j = min(n, i + width)
        while j > i:
            b = len(text) if j == n else bounds[j][0]
            if safe(j) and size(text[a:b]) <= width:
                break
            j -= 1
        assert j > i and text[a:b].strip()
        yield a, b
        if j == n:
            break
        k = max(i + 1, j - width // 4)
        while k > i and not safe(k):
            k -= 1
        i = k if k > i else j


def semantic(text):
    cuts = (
        [0]
        + [m.end() for m in re.finditer(r"(?:\n+|(?<=[.!?;])[^\S\n]+|[ \t]+(?=[•▪●]))", text)]
        + [len(text)]
    )
    start = 0
    for a, b in itertools.pairwise(cuts):
        if not text[a:b].strip():
            continue
        if size(text[start:b]) <= 48:
            continue
        if text[start:a].strip() and (size(text[start:a]) >= 16 or size(text[start:b]) > 64):
            yield start, a
            start = a
        if size(text[start:b]) > 64:
            for i, j in fixed(text[start:b], 48):
                yield start + i, start + j
            start = b
    if text[start:].strip():
        yield start, len(text)


def segments(text, mode):
    if mode == "sem64":
        parts = list(semantic(text))
        width = 64
    else:
        width = int(mode[1:])
        parts = list(fixed(text, width))
        if mode == "w256":
            baseline = User2ResumeSegmenter(Adapter()).split(text)
            assert parts == [(f.span_start, f.span_end) for f in baseline]
    if parts and parts[-1][1] < len(text):
        parts[-1] = (parts[-1][0], len(text))
    assert parts[0][0] == 0 and parts[-1][1] == len(text)
    assert all(x[1] >= y[0] and x[0] < y[0] for x, y in itertools.pairwise(parts))
    assert all(
        0 <= a < b <= len(text)
        and text[a:b].strip()
        and 0 < size(text[a:b]) <= width
        and Adapter().input_length(text[a:b], "document") <= 512
        for a, b in parts
    )
    return parts


def dataset(stage):
    if stage == "red":
        texts = {r["resume_id"]: r["resume_text"] for r in local("chunk/pilot_resumes")}
        a = local("chunk/coverage_pilot")
        assert len(a) == 231 and all(
            r["split"] == "train" and r["resume_sha256"] == sha(texts[r["resume_id"]].encode()) for r in a
        )
        for r in a:
            r.update(
                requirement_type=r["requirement_class"],
                coverage_label=r["coverage"],
                evidence_spans=r["evidence"],
            )
    else:
        a = rows("validation_resume_coverage")
        texts = {r["resume_id"]: r["chunk_text"] for r in a}
        assert len(a) == 300 and all(r["chunk_text"] == texts[r["resume_id"]] for r in a)
    for r in a:
        t = texts[r["resume_id"]]
        for e in r["evidence_spans"]:
            assert e["text"] == t[e["start"] : e["end"]] and e["text"].strip()
    return a, texts


if __name__ == "__main__":
    stage = sys.argv[1]
    a, texts = dataset(stage)
    modes = (
        ["w256", "w32", "w64", "sem64"]
        if stage == "red"
        else ["w256", json.loads((OUT / "chunk_lock.json").read_text())["mode"]]
    )
    coords = {mode: {k: segments(t, mode) for k, t in texts.items()} for mode in modes}
    ctx = {
        k: [
            m.span()
            for m in re.finditer(
                r"(?m)^.*(?:^#|\b(?:19|20)\d{2}\b|опыт работы|должность|период работы).*$", t, re.IGNORECASE
            )
        ]
        for k, t in texts.items()
    }
    dump(stage + "_context_offsets.json", ctx)
    dump(stage + "_offsets.json", coords)
    inputs = [{"requirement_text": q} for q in sorted({r["requirement_text"] for r in a})]
    inputs.extend(
        {"chunk_text": t}
        for t in sorted({texts[k][i:j] for d in coords.values() for k, parts in d.items() for i, j in parts})
    )
    dump(stage + "_inputs.json", inputs)
    print(stage, len(a), len(texts), {m: sum(map(len, d.values())) for m, d in coords.items()}, len(inputs))
