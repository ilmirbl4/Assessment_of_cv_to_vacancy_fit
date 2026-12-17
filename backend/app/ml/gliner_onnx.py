"""Notebook-equivalent N13 preprocessing, ONNX inference and flat decoding."""

from __future__ import annotations

import bisect
from collections.abc import Iterator, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

from app.domain.ner_input import CLASSES, NerInput, Segment, make_text
from app.ml.ner_manifest import RUNTIME
from app.ml.ner_result import RawSpan

Candidate = tuple[int, int, str, float]
Offsets = list[tuple[int, int]]


def gl_windows(gm: Any, text: str, labels: list[str], limit: int, overlap: int) -> Iterator[tuple[list[str], Offsets]]:
    """Yield every word with the reference shrink-and-overlap policy."""
    proc = gm.data_processor
    tok = proc.transformer_tokenizer
    triples = list(proc.words_splitter(text))
    if not triples or not all(
        0 <= start < end <= len(text) and text[start:end] == word for word, start, end in triples
    ):
        raise ValueError("Некорректные координаты splitter GLiNER")
    words = [word for word, _, _ in triples]
    budget = min(limit, int(tok.model_max_length))

    def fits(a: int, b: int) -> bool:
        prepared, _ = proc.prepare_inputs([words[a:b]], labels)
        encoded = tok(prepared, is_split_into_words=True, add_special_tokens=True, truncation=False, verbose=False)
        return bool(len(encoded["input_ids"][0]) <= budget)

    a = 0
    while a < len(words):
        b = min(len(words), a + gm.config.max_len)
        while b > a and not fits(a, b):
            b -= max(1, (b - a) // 8)
        if b <= a:
            raise ValueError("Токен GLiNER превышает лимит encoder")
        yield words[a:b], [(start, end) for _, start, end in triples[a:b]]
        if b == len(words):
            break
        a = max(a + 1, b - overlap)


def flat_candidates(candidates: Sequence[Candidate], threshold: float) -> list[Candidate]:
    """Keep the highest-scoring exact duplicates, then greedily resolve overlaps."""
    best: dict[tuple[int, int, str], float] = {}
    for start, end, label, score in candidates:
        if score >= threshold:
            key = (start, end, label)
            best[key] = max(best.get(key, 0.0), score)
    accepted: list[Candidate] = []
    starts: list[int] = []
    for (start, end, label), score in sorted(best.items(), key=lambda item: (-item[1], item[0])):
        pos = bisect.bisect_left(starts, start)
        if (pos and accepted[pos - 1][1] > start) or (pos < len(starts) and starts[pos] < end):
            continue
        starts.insert(pos, start)
        accepted.insert(pos, (start, end, label, score))
    return accepted


class GlInerOnnx:
    """One FP32 CPU session running in the dedicated runtime environment."""

    def __init__(self, path: Path, config: dict[str, Any], threads: int) -> None:
        """Load the processor, tokenizer and ORT model entirely offline."""
        for name, expected in RUNTIME.items():
            if version(name).split("+", 1)[0] != expected:
                raise ValueError(f"Версия {name} для N13 должна быть {expected}")
        import onnxruntime as ort  # type: ignore[import-untyped]
        import torch
        from gliner import GLiNER
        from gliner.data_processing.collator import UniEncoderSpanDataCollator

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._gm = GLiNER.from_pretrained(
            str(path),
            load_onnx_model=True,
            onnx_model_file="model.onnx",
            map_location="cpu",
            session_options=options,
            local_files_only=True,
            max_length=config["word_limit"],
            max_width=config["width"],
        )
        self._session = self._gm.model.session
        if (
            self._session.get_providers() != ["CPUExecutionProvider"]
            or self._gm.config.span_mode != "markerV0"
            or self._gm.config.max_len != config["word_limit"]
            or self._gm.config.max_width != config["width"]
            or not any(out.name == "logits" and out.type == "tensor(float)" for out in self._session.get_outputs())
        ):
            raise ValueError("Сессия GLiNER не соответствует контракту N13 FP32")
        self._collate = UniEncoderSpanDataCollator(
            self._gm.config,
            data_processor=self._gm.data_processor,
            prepare_labels=False,
            return_id_to_classes=True,
        )
        self._config = config
        self._labels = [prompt for _, prompt in config["labels"]]
        self._torch = torch
        self.windows = 0

    def _window_predictions(self, words: list[str], offsets: Offsets) -> Iterator[Candidate]:
        batch = self._collate([{"tokenized_text": words, "ner": []}], entity_types=[self._labels])
        if int(batch["words_mask"][0].max()) != len(words):
            # The tokenizer can drop an entire control token. Compact only words
            # with no subword IDs, keeping their surviving original coordinates.
            processor = self._gm.data_processor
            prepared, prompt_lengths = processor.prepare_inputs([words], self._labels)
            encoded = processor.transformer_tokenizer(
                prepared, is_split_into_words=True, truncation=False, verbose=False
            )
            represented = set(encoded.word_ids(0))
            keep = [i for i in range(len(words)) if prompt_lengths[0] + i in represented]
            if not keep:
                return
            if len(keep) < len(words):
                words = [words[i] for i in keep]
                offsets = [offsets[i] for i in keep]
                batch = self._collate([{"tokenized_text": words, "ner": []}], entity_types=[self._labels])
        mappings = batch.pop("id_to_classes")
        mapping = mappings[0] if isinstance(mappings, list | tuple) else mappings
        limit = min(self._config["subword_limit"], int(self._gm.data_processor.transformer_tokenizer.model_max_length))
        if (
            mapping != dict(enumerate(self._labels, start=1))
            or batch["text_lengths"].reshape(-1).tolist() != [len(words)]
            or int(batch["words_mask"][0].max()) != len(words)
            or batch["input_ids"].shape[-1] > limit
        ):
            raise ValueError("Некорректный batch GLiNER или усечение токенов")
        feed = {spec.name: batch[spec.name].detach().cpu().contiguous().numpy() for spec in self._session.get_inputs()}
        array = self._session.run(["logits"], feed)[0]
        self.windows += 1
        idx = batch["span_idx"][0].reshape(-1, 2)
        mask = batch["span_mask"][0].reshape(-1).bool()
        if (
            array.dtype.name != "float32"
            or array.ndim not in (3, 4)
            or array.shape[0] != 1
            or array.shape[-1] != len(CLASSES)
            or array.size != len(idx) * len(CLASSES)
            or len(idx) != len(mask)
        ):
            raise ValueError("Некорректная форма или dtype logits GLiNER")
        scores = self._torch.from_numpy(array)
        if not self._torch.isfinite(scores).all():
            raise ValueError("Неконечные logits GLiNER")
        probs = scores.sigmoid().reshape(-1, len(CLASSES))
        values, classes = probs.max(-1)
        for k in self._torch.nonzero(mask & (values >= self._config["threshold"])).flatten().tolist():
            a, b = idx[k].tolist()
            if not 0 <= a <= b < len(offsets):
                raise ValueError("Некорректные индексы span_idx GLiNER")
            yield offsets[a][0], offsets[b][1], CLASSES[int(classes[k])], float(values[k])

    def predict(self, inp: NerInput) -> list[RawSpan]:
        """Run one vacancy sequentially, excluding synthetic or crossing spans."""
        self.windows = 0
        if inp.empty:
            return []
        text, segments = make_text(inp.requirements_raw, inp.skills_raw)
        starts = [segment.start for segment in segments]

        def segment_at(start: int, end: int) -> Segment | None:
            pos = bisect.bisect_right(starts, start) - 1
            if pos >= 0 and start < end <= segments[pos].end:
                return segments[pos]
            return None

        candidates: list[Candidate] = []
        with self._torch.inference_mode():
            for words, offsets in gl_windows(
                self._gm,
                text,
                self._labels,
                self._config["subword_limit"],
                self._config["overlap"],
            ):
                candidates.extend(
                    candidate
                    for candidate in self._window_predictions(words, offsets)
                    if segment_at(candidate[0], candidate[1]) is not None
                )
        result = []
        for start, end, label, score in flat_candidates(candidates, self._config["threshold"]):
            segment = segment_at(start, end)
            if segment is None:
                raise ValueError("Спан NER не принадлежит исходному полю")
            span = RawSpan(
                segment.field,
                segment.item_index,
                start - segment.start,
                end - segment.start,
                text[start:end],
                label,
                score,
            )
            span.validate(inp)
            result.append(span)
        return result
