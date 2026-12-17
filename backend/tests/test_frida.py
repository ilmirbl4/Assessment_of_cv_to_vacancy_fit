"""FRIDA4-07 artifact, class aggregation, API, and scoring invariants."""

import hashlib
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from app.domain.models import Modality, RequirementStatus, RequirementType, RequirementVerdict, VacancyRequirement
from app.ml.frida_cross_encoder import LABELS, FridaPairScorer, PairClassification
from app.ml.matcher import aggregate_frida, coverage_summary
from tests.conftest import API, ROOT, create_seeker, login, upload_ready


def pred(label, confidence=0.85):
    scores = [(1 - confidence) / 3] * 4
    scores[LABELS.index(label)] = confidence
    return PairClassification(tuple(scores), tuple(scores))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("labels", "percent", "known"),
    [
        ("C" * 9 + "P", 95, 0.95),
        ("CN", 50, 0.5),
        ("CA", 50, 1.0),
        ("CC", 100, 1.0),
        ("AA", None, None),
        ("", None, None),
        ("C" * 124 + "P", 99, 0.996),
    ],
)
def test_coverage_by_requirement(labels, percent, known):
    status = {
        "C": RequirementStatus.COVERED,
        "P": RequirementStatus.PARTIALLY_COVERED,
        "N": RequirementStatus.NOT_COVERED,
        "A": RequirementStatus.NOT_ASSESSABLE,
    }
    rows = [RequirementVerdict(i, str(i), status[label], None) for i, label in enumerate(labels, 1)]
    result = coverage_summary(rows)
    assert result.percent == percent
    assert result.known == known
    assert result.unassessed == labels.count("A")
    assert result.lower == (0.5 if labels == "CA" else known)


@pytest.mark.unit
def test_preferred_duplicate_and_weights():
    hard = VacancyRequirement(RequirementType.HARD_SKILL, "SQL", "requirements", 0, 3)
    soft = VacancyRequirement(RequirementType.SOFT_SKILL, "Речь", "skills", 0, 4, True, modality=Modality.PREFERRED)
    rows = [
        RequirementVerdict(1, hard.text, RequirementStatus.COVERED, "SQL", hard),
        RequirementVerdict(2, soft.text, RequirementStatus.PARTIALLY_COVERED, "Речь", soft),
        RequirementVerdict(3, hard.text, RequirementStatus.COVERED, "Другой чанк", hard),
    ]
    assert coverage_summary(rows).percent == 75
    assert coverage_summary(rows, {hard.type: 3}).percent == 88
    with pytest.raises(ValueError):
        coverage_summary(rows, {hard.type: 0})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("labels", "expected", "mixed"),
    [
        (["NOT_COVERED", "PARTIALLY_COVERED", "COVERED"], "covered", False),
        (["NOT_ASSESSABLE", "PARTIALLY_COVERED", "NOT_COVERED"], "partially_covered", True),
        (["NOT_ASSESSABLE", "NOT_COVERED"], "not_covered", True),
        (["NOT_ASSESSABLE", "NOT_ASSESSABLE"], "not_assessable", False),
        (["PARTIALLY_COVERED", "PARTIALLY_COVERED"], "partially_covered", False),
    ],
)
def test_frida_priority(labels, expected, mixed):
    actual, _, _, conflict = aggregate_frida([(i, pred(label)) for i, label in enumerate(labels)])
    assert actual == expected
    assert conflict is mixed


@pytest.mark.unit
def test_frida_matching_evidence_and_unavailable():
    actual = aggregate_frida([(3, pred("COVERED", 0.7)), (2, pred("COVERED", 0.9)), (1, pred("COVERED", 0.9))])
    assert actual == (RequirementStatus.COVERED, 2, 0.9, False)
    with pytest.raises(ValueError, match="не вернул"):
        aggregate_frida([])


class FixedFrida(FridaPairScorer):
    version = "fixture-frida-classifications-v1"

    def __init__(self):
        self.config = {}

    def classify(self, pairs):
        labels = {
            "Python": "COVERED",
            "SQL": "PARTIALLY_COVERED",
            "Kubernetes": "NOT_COVERED",
        }
        return [pred(labels.get(requirement, "NOT_ASSESSABLE")) for requirement, _ in pairs]


@pytest.mark.integration
def test_four_statuses_and_null_coverage(make_stand, tmp_path, monkeypatch):
    import json

    from app.ml.factory import MlComponents
    from app.ml.fragments import RuleResumeSegmenter
    from tests.conftest import Encoder, Extractor
    from tests.data import vacancy

    source = tmp_path / "four.json"
    cases = [
        vacancy(1, requirements="Python; SQL; Kubernetes; Возможность переезда"),
        vacancy(2, requirements="Возможность переезда"),
        vacancy(3, requirements="Kubernetes"),
        vacancy(4, requirements="Python; Возможность переезда"),
    ]
    source.write_text(json.dumps({"vacancies": cases}))
    ml = MlComponents(Extractor(), RuleResumeSegmenter(), Encoder(), FixedFrida())
    with make_stand(test_ml=ml, overrides={"initial_vacancies_path": str(source)}) as stand:
        client = stand.client
        create_seeker(stand)
        login(client)
        upload_ready(client)
        with monkeypatch.context() as patch:
            patch.setattr(ml.scorer, "classify", lambda pairs: [])
            failure = client.post(API + "/matching/runs", json={"filters": {}})
            assert failure.status_code == 503 and "MATCHING_UNAVAILABLE" in failure.text
            assert stand.sql("SELECT count(*) FROM requirement_coverage") == 0
            assert stand.sql("SELECT count(*) FROM match_cache") == 0
        response = client.post(API + "/matching/runs", json={"filters": {}})
        assert response.status_code == 201
        page = response.json()
        assert [(row["id"], row["match_percent"]) for row in page["items"]] == [
            ("v004", 50),
            ("v001", 38),
            ("v003", 0),
            ("v002", None),
        ]
        # A saved run from the old policy must not restore a false 100%.
        stand.sql("UPDATE recommendation_item SET match_percent=100 WHERE match_percent=50", method="execute")
        current = client.get(API + "/matching/runs/current?page=1").json()
        assert current["items"] == page["items"]
        mixed = client.get(API + "/vacancies/v004").json()
        assert mixed["match_percent"] == mixed["score_lower"] == 50
        assert mixed["score_known"] == 100 and mixed["unassessed_count"] == 1
        detail = client.get(API + "/vacancies/v001").json()
        assert detail["match_percent"] == 38
        assert detail["score_lower"] == 37.5 and detail["score_known"] == 50
        assert detail["unassessed_count"] == page["items"][1]["unassessed_count"] == 1
        by_text = {r["text"]: r for r in detail["requirements"]}
        assert [by_text[key]["status"] for key in ("Python", "SQL", "Kubernetes", "Возможность переезда")] == [
            "covered",
            "partially_covered",
            "not_covered",
            "not_assessable",
        ]
        assert all(r["evaluated"] for r in by_text.values())
        assert by_text["Python"]["resume_quote_span"]["span_end"] > by_text["Python"]["resume_quote_span"]["span_start"]
        assert by_text["Возможность переезда"]["resume_quote"] is None
        assert by_text["Kubernetes"]["resume_quote"] is None
        assert by_text["SQL"]["resume_quote"] and by_text["SQL"]["resume_quote_span"]
        assert by_text["Возможность переезда"]["confidence"] == pytest.approx(0.85)
        unknown = client.get(API + "/vacancies/v002").json()
        assert unknown["match_percent"] is None
        assert unknown["requirements"][0]["evaluated"] is True
        assert stand.sql("SELECT count(*) FROM requirement_coverage WHERE status='not_assessable'") == 3


@pytest.mark.real_ml
def test_frida_offline_archive_equivalence(tmp_path):
    if os.environ.get("CVFIT_FRIDA") != "1":
        pytest.skip("Set CVFIT_FRIDA=1 and install the verified FRIDA4-07 ONNX artifact")
    root = ROOT / "models/rubert-mini-frida-stage2-onnx"
    scorer = FridaPairScorer(str(root), str(ROOT / "models/manifest.json"), 8, threads=6, sort_by_length=True)
    spec = importlib.util.spec_from_file_location("archive_inference", root / "inference.py")
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    reference = archive.FridaCrossEncoder(root)
    requirements = [
        "Три года опыта разработки на Python",
        "Владение SQL и PostgreSQL",
        "Опыт обслуживания станков",
        "Работа в офисе на территории работодателя",
        "Без вредных привычек",
        "Нужны права категории B",
    ]
    chunks = [
        "Три года разрабатывал API на Python, настраивал миграции PostgreSQL.",
        "Занимался анализом данных, отчётами и координацией работы.",
        "Проживаю в Казани. Водительское удостоверение категории B.",
        "Проектировал API. " * 480 + " Поддерживал работу с PostgreSQL. 🌐",
        "",
    ]
    app_pairs = [(req, chunk) for req in requirements for chunk in chunks]
    app_pairs.extend(
        [
            (
                "Высшее техническое образование",
                "Окончил МГТУ. Диплом магистра инженерных наук, высшее техническое образование.",
            ),
            ("Удостоверение электромонтера", "Имею действующее удостоверение электромонтёра IV группы допуска."),
            ("Права категории B", "Водительское удостоверение категории B."),
        ]
    )
    archive_pairs = [(chunk, req) for req, chunk in app_pairs]
    sorted_indices = []
    for indices, tensors in scorer._batches(app_pairs):
        sorted_indices.extend(indices)
        expected = reference.encode([archive_pairs[index] for index in indices])
        for key in tensors:
            np.testing.assert_array_equal(tensors[key], expected[key])
    assert sorted(sorted_indices) == list(range(len(app_pairs)))
    assert sorted_indices != list(range(len(app_pairs)))
    encoded_rows = []
    for begin in range(0, len(app_pairs), 8):
        actual = scorer.encode(app_pairs[begin : begin + 8])
        expected = reference.encode(archive_pairs[begin : begin + 8])
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])
            assert actual[key].shape[1] <= 256
        encoded_rows.extend(
            {key: hashlib.sha256(values[index].astype("<i8").tobytes()).hexdigest() for key, values in actual.items()}
            for index in range(len(actual["input_ids"]))
        )
    result = scorer.classify(app_pairs)
    expected = reference.predict(archive_pairs)
    assert [r.label for r in result] == [r["label"] for r in expected]
    np.testing.assert_allclose([r.logits for r in result], [r["logits"] for r in expected], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(
        [r.probabilities for r in result],
        [[r["probabilities"][label] for label in LABELS] for r in expected],
        atol=1e-4,
        rtol=1e-4,
    )
    reversed_p = scorer.classify(list(reversed(app_pairs)))
    np.testing.assert_allclose([r.logits for r in result], [r.logits for r in reversed_p[::-1]], atol=1e-4, rtol=1e-4)
    singleton = scorer.classify([app_pairs[0]])[0]
    np.testing.assert_allclose(singleton.logits, result[0].logits, atol=1e-4, rtol=1e-4)
    assert scorer.classify([]) == []
    output = os.environ.get("CVFIT_FRIDA_VERIFICATION_OUTPUT")
    if output:
        with Path(output).open("w", encoding="utf-8") as evidence:
            for index, (encoded, app, reference_result) in enumerate(zip(encoded_rows, result, expected, strict=True)):
                evidence.write(
                    json.dumps(
                        {
                            "id": index + 1,
                            "tensor_sha256": encoded,
                            "backend": {"label": app.label, "logits": app.logits, "probabilities": app.probabilities},
                            "reference": reference_result,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print("Predicted classes:", dict(Counter(r.label for r in result)))
    print(
        "Max logit delta:",
        float(np.max(np.abs(np.asarray([r.logits for r in result]) - [r["logits"] for r in expected]))),
    )
    with pytest.raises(FileNotFoundError):
        FridaPairScorer(str(tmp_path), str(ROOT / "models/manifest.json"), 8)


@pytest.mark.unit
@pytest.mark.parametrize("logits", [np.zeros((1, 3), np.float32), np.full((1, 4), np.nan, np.float32)])
def test_bad_logits_never_become_a_coverage_status(logits, monkeypatch):
    from types import SimpleNamespace

    scorer = FridaPairScorer.__new__(FridaPairScorer)
    scorer._batch_size = 8
    scorer._unpadded_tokenizer = None
    scorer._session = SimpleNamespace(run=lambda *_: [logits])
    monkeypatch.setattr(scorer, "encode", lambda *_: {})
    with pytest.raises(ValueError, match="логиты"):
        scorer.classify([("Python", "Разрабатывал API")])
