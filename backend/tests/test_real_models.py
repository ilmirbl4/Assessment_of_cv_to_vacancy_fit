"""Offline plumbing check using all three production ML artifacts."""

import os

import pytest

from tests.conftest import API, ROOT, create_seeker, login, upload_ready
from tests.data import RU_TEXT, docx, vacancy

pytestmark = pytest.mark.real_ml


def test_ML_07_offline_production_smoke(make_stand, tmp_path, record_property):
    if os.environ.get("CVFIT_REAL_ML") != "1":
        pytest.skip("Укажите CVFIT_REAL_ML=1 и установите локальные артефакты из models/README.md")
    if not (ROOT / "models/USER-bge-m3/model.safetensors").exists():
        pytest.skip("Отсутствуют локальные веса моделей")
    import json

    source = tmp_path / "real.json"
    cases = [vacancy(n, requirements="Опыт разработки на Python. Написание SQL-запросов.") for n in range(1, 4)]
    cases[0]["requirements"] += " Ответственность и коммуникабельность."
    cases[0]["duty"] = "Разработка REST API на Python. Поддержка CI/CD."
    cases.append(vacancy(4, requirements="", duty="Работа с PostgreSQL. Написание SQL-запросов."))
    source.write_text(json.dumps({"vacancies": cases}))
    resume_text = f"{RU_TEXT} Разработка REST API на Python."
    with make_stand(real_ml=True, overrides={"initial_vacancies_path": str(source)}) as stand:
        create_seeker(stand)
        login(stand.client)
        upload_ready(stand.client, content=docx(resume_text), timeout=35)
        assert stand.sql("SELECT dim FROM resume_analysis") == 1024
        requirements = stand.sql(
            """SELECT v.source_id, r.source_field, r.requirement_type, r.text
               FROM vacancy_requirement r JOIN vacancy v ON v.id=r.vacancy_id""",
            method="fetch",
        )
        assert {
            ("v001", "requirements", "SOFT_SKILL", "Ответственность"),
            ("v001", "duties", "HARD_SKILL", "Разработка REST API на Python"),
            ("v004", "duties", "HARD_SKILL", "Работа с PostgreSQL"),
        } <= {tuple(row) for row in requirements}
        page = stand.client.post(API + "/matching/runs", json={"filters": {}})
        assert page.status_code == 201
        record_property("result_count", page.json()["total"])
        observed = stand.client.get(API + "/vacancies/v001")
        assert observed.status_code == 200
        by_text = {r["text"]: r for r in observed.json()["requirements"]}
        assert "Ответственность" in by_text
        duty = by_text["Разработка REST API на Python"]
        assert duty["status"] == "covered"
        assert duty["resume_quote"] and duty["resume_quote"] in resume_text
        record_property("manual_expected_hit_v001_percent", observed.json()["match_percent"])
        record_property("manual_expected_hit_v001_statuses", [r["status"] for r in observed.json()["requirements"]])
        assert page.json()["items"], "Модель не вывела ни одной вакансии с совпадающими навыками"
        selected = page.json()["items"][0]
        detail = stand.client.get(API + f"/vacancies/{selected['id']}").json()
        record_property("top_percent", detail["match_percent"])
        assert detail["match_percent"] == selected["match_percent"]
        assert detail["requirements"]
        assert any(row["resume_quote"] and row["resume_quote"] in resume_text for row in detail["requirements"])
