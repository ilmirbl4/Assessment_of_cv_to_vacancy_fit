"""Final evaluation accepts a verified freeze and scores each synthetic split."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.domain.ner_input import NerInput
from app.ml.ner_manifest import file_digest
from app.ml.ner_result import RawSpan


@pytest.mark.unit
def test_final_protocol_with_synthetic_data(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate_ner as evaluation

    def row(ident):
        return {
            "vacancy_id": ident,
            "duplicate_group_id": ident,
            "requirements_raw": "Python",
            "skills_raw": [],
            "annotation": {
                "entities": [
                    {
                        "field": "requirements_raw",
                        "item_index": None,
                        "start_char": 0,
                        "end_char": 6,
                        "text": "Python",
                        "label": "HARD_SKILL",
                        "modality": "REQUIRED",
                    }
                ],
            },
        }

    def write(path, records):
        path.write_text("".join(json.dumps(record) + "\n" for record in records))

    main = [row(i) for i in range(30)]
    targeted = [row(i) for i in range(30, 34)]
    for split, dataset in (("main", main), ("targeted", targeted), ("all", main + targeted)):
        write(tmp_path / f"final_test_{split}.jsonl", dataset)
    validation, audit = (tmp_path / f"{split}.jsonl" for split in ("validation", "audit_dev"))
    write(validation, [row(3)])
    write(audit, [row(101)])
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text('{"status":"BLOCKED"}')
    args = SimpleNamespace(
        freeze=freeze_path,
        final_dir=tmp_path,
        output=tmp_path / "out",
        validation=validation,
        audit_dev=audit,
        train=None,
    )
    with pytest.raises(ValueError, match="freeze"):
        evaluation.final_eval(args)
    assert not args.output.exists()

    frozen = {
        "source": {},
        "raw": {"identity": "fixture"},
        "downstream": {"pipeline_id": "fixture"},
        "development": {
            "validation": {"sha256": file_digest(validation)},
            "audit_dev": {"sha256": file_digest(audit)},
        },
    }
    received = []

    class Adapter:
        def __init__(self, path, python, threads):
            assert threads == 4

        def predict_raw(self, inp):
            assert isinstance(inp, NerInput)
            received.append(inp)
            return [RawSpan("requirements_raw", None, 0, 6, "Python", "HARD_SKILL", 0.9)]

        def close(self):
            pass

    args.model, args.ner_python, args.threads = tmp_path, "python", 4
    monkeypatch.setattr(evaluation, "verify_freeze", lambda _: frozen)
    monkeypatch.setattr(evaluation, "N13RequirementExtractor", Adapter)
    evaluation.final_eval(args)
    assert received == [NerInput("Python")] * 34
    for split, n in evaluation.SPLITS.items():
        metrics = evaluation.read_json(args.output / f"final_metrics_{split}.json")
        assert metrics["documents"] == metrics["typed"]["tp"] == n
        assert metrics["modality"]["end_to_end"]["f1"] == 1
        assert metrics["provenance_preserved"]
    final = evaluation.read_json(args.output / "final_eval_manifest.json")
    assert final["overlaps"]["validation"]["main"] == {"groups": 1, "ids": 1, "inputs": 1}
    assert final["overlaps"]["main_targeted"] == {"groups": 0, "ids": 0, "inputs": 1}
    all_file = tmp_path / "final_test_all.jsonl"
    write(all_file, [*main, row(900), *targeted[1:]])
    with pytest.raises(ValueError, match="Разбиение"):
        evaluation.load_final(args)
