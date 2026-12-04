"""Functional API checks using FastAPI, synthetic inference and a fresh PostgreSQL DB."""

from datetime import datetime
from threading import Event

import pytest

from app.db.migrate import MIGRATIONS_DIR
from app.services.security import PasswordService
from tests.conftest import API, create_seeker, eventually, login, register_payload, upload_ready
from tests.data import ADMIN, EMAIL, EN_TEXT, KAZAN, LIMIT, MOSCOW, NOW, PASSWORD, RU_TEXT, docx, pdf

pytestmark = pytest.mark.integration
AUTH = API + "/auth"
MATCH = API + "/matching/runs"
RESUME = API + "/resume"
FAVORITES = API + "/favorites"


def error(response, status, code):
    assert response.status_code == status
    body = response.json()["error"]
    assert body["code"] == code
    assert body["message"]
    return body


@pytest.mark.parametrize(
    ("password", "consent", "email", "field"),
    [
        ("Aa12345", True, EMAIL, "password"),
        ("Aa123456", True, EMAIL, None),
        ("Aa1234567", True, EMAIL, None),
        ("abcdefgh", True, EMAIL, "password"),
        ("12345678", True, EMAIL, "password"),
        (PASSWORD, False, EMAIL, "consent_accepted"),
        (PASSWORD, True, "bad-address", "email"),
    ],
    ids=["REG-01-7", "REG-02-8", "REG-03-9", "REG-04-letters", "REG-05-digits", "REG-06-consent", "REG-07-email"],
)
def test_registration_decisions(stand, password, consent, email, field):
    client = stand.client
    data = register_payload(client, email, password, consent)
    response = client.post(AUTH + "/register", json=data)
    credentials = {"email": email, "password": password}
    if field:
        assert error(response, 422, "VALIDATION_ERROR")["fields"].get(field)
        assert not stand.sql("SELECT EXISTS(SELECT FROM app_user WHERE email=$1)", email)
        assert client.post(AUTH + "/login", json=credentials).status_code == 401
        assert stand.mail.messages.empty()
        return
    assert response.status_code == 201
    row = stand.sql(
        "SELECT consent_version,consent_accepted_at,password_hash FROM app_user WHERE email=$1",
        email,
        method="fetchrow",
    )
    assert row["consent_version"] == data["consent_version"]
    assert row["consent_accepted_at"] == NOW
    assert row["password_hash"] != password
    assert PasswordService(fast=True).verify(row["password_hash"], password)
    assert client.post(AUTH + "/login", json=credentials).status_code == 403
    token = stand.mail.token(email, "/confirm-email")
    assert client.post(AUTH + "/confirm-email", json={"token": token}).status_code == 200
    assert client.post(AUTH + "/confirm-email", json={"token": token}).status_code == 400
    assert login(client, email, password)["role"] == "seeker"


def test_REG_08_stale_consent(stand):
    body = {**register_payload(stand.client), "consent_version": "fixture-outdated"}
    assert error(stand.client.post(AUTH + "/register", json=body), 422, "VALIDATION_ERROR")["fields"][
        "consent_accepted"
    ]
    assert not stand.sql("SELECT EXISTS(SELECT FROM app_user WHERE email=$1)", EMAIL)


def test_ACC_01_password_recovery_revokes_session(seeker):
    client = seeker.client
    assert client.get(AUTH + "/me").status_code == 200
    assert client.post(AUTH + "/password-reset/request", json={"email": EMAIL}).status_code == 202
    token = seeker.mail.token(EMAIL, "/reset-password")
    new_password = "NewSynthetic123"  # noqa: S105
    body = {"token": token, "new_password": new_password}
    assert client.post(AUTH + "/password-reset/confirm", json=body).status_code == 200
    assert client.post(AUTH + "/password-reset/confirm", json=body).status_code == 400
    assert client.get(AUTH + "/me").status_code == 401
    assert client.post(AUTH + "/login", json={"email": EMAIL, "password": PASSWORD}).status_code == 401
    assert login(client, password=new_password)["role"] == "seeker"


def test_ACC_02_roles(stand):
    client = stand.client
    admin = API + "/admin"
    for path in (AUTH + "/me", RESUME, FAVORITES, admin + "/collection", admin + "/matching-speed", admin + "/drift"):
        assert client.get(path).status_code == 401
    create_seeker(stand)
    login(client)
    for path in (admin + "/collection", admin + "/matching-speed", admin + "/drift", admin + "/status"):
        assert client.get(path).status_code == 403
    assert client.post(admin + "/collection/runs").status_code == 403
    assert client.post(AUTH + "/logout").status_code == 204
    assert client.get(RESUME).status_code == 401
    assert login(client, ADMIN)["role"] == "admin"
    assert client.get(admin + "/collection").status_code == 200
    assert client.get(RESUME).status_code == 403
    assert client.delete(API + "/account").status_code == 403


def test_ACC_03_delete_account_cascades_and_isolates(ready):
    client = ready.client
    primary = client.get(AUTH + "/me").json()["id"]
    resume = ready.sql("SELECT id FROM resume WHERE user_id=$1", primary)
    assert client.post(MATCH, json={"filters": {}}).status_code == 201
    assert client.post(FAVORITES, json={"vacancy_id": "v010"}).status_code == 201
    first_cookies = dict(client.cookies)
    client.cookies.clear()
    second = "second@example.test"
    create_seeker(ready, second)
    secondary = login(client, second)["id"]
    upload_ready(client, "second.docx")
    assert client.get(FAVORITES).json() == []
    assert client.get(MATCH + "/current").status_code == 404
    assert client.post(FAVORITES, json={"vacancy_id": "v011"}).status_code == 201
    second_cookies = dict(client.cookies)
    client.cookies.clear()
    client.cookies.update(first_cookies)
    assert client.delete(API + "/account").status_code == 204
    assert client.get(AUTH + "/me").status_code == 401
    for table, field in (
        ("app_user", "id"),
        ("user_session", "user_id"),
        ("auth_token", "user_id"),
        ("favorite", "user_id"),
        ("recommendation_set", "user_id"),
        ("recommendation_item", "user_id"),
        ("resume", "user_id"),
    ):
        assert ready.sql(f"SELECT count(*) FROM {table} WHERE {field}=$1", primary) == 0  # noqa: S608
    for table in ("resume_fragment", "resume_analysis", "requirement_coverage", "match_cache"):
        assert ready.sql(f"SELECT count(*) FROM {table} WHERE resume_id=$1", resume) == 0  # noqa: S608
    client.cookies.update(second_cookies)
    assert client.get(AUTH + "/me").json()["id"] == secondary
    assert client.get(RESUME).json()["file_name"] == "second.docx"
    assert [item["vacancy"]["id"] for item in client.get(FAVORITES).json()] == ["v011"]


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [("resume.docx", docx(), RU_TEXT), ("resume.pdf", pdf(), EN_TEXT)],
    ids=["RES-01-docx", "RES-02-pdf"],
)
def test_resume_ready(seeker, name, content, expected):
    uploaded = upload_ready(seeker.client, name, content)
    assert datetime.fromisoformat(uploaded["uploaded_at"]) == NOW
    assert uploaded["error_message"] is None
    row = seeker.sql(
        "SELECT normalized_text,fragments,dim,embedding::text,skills FROM resume_analysis", method="fetchrow"
    )
    assert row["normalized_text"] == expected
    assert row["dim"] == 3 and row["embedding"] == "[1,0,0]"
    assert len(row["fragments"]) >= 2
    assert all(expected[f["span_start"] : f["span_end"]] == f["text"] for f in row["fragments"])
    assert row["skills"] == []


@pytest.mark.parametrize("size", [LIMIT - 1, LIMIT, LIMIT + 1], ids=["RES-03-below", "RES-04-at", "RES-05-above"])
def test_resume_size_boundary(ready, size):
    client = ready.client
    content = docx(size=size)
    assert len(content) == size
    if size <= LIMIT:
        upload_ready(client, "boundary.docx", content)
    else:
        error(client.put(RESUME, files={"file": ("boundary.docx", content)}), 413, "FILE_TOO_LARGE")
        assert client.get(RESUME).json()["file_name"] == "resume.docx"
    assert ready.sql("SELECT count(*) FROM resume") == 1


@pytest.mark.parametrize(
    ("name", "content", "status", "code"),
    [
        ("resume.txt", b"Python", 415, "UNSUPPORTED_FORMAT"),
        ("resume.pdf", pdf(""), 422, "PDF_NO_TEXT_LAYER"),
        ("resume.pdf", b"%PDF-1.7\ntruncated", 422, "FILE_UNREADABLE"),
        ("resume.docx", pdf(), 415, "UNSUPPORTED_FORMAT"),
        ("resume.docx", docx(""), 422, "RESUME_EMPTY"),
    ],
    ids=["RES-06-extension", "RES-07-no-layer", "RES-08-broken", "RES-09-signature", "RES-10-empty"],
)
def test_invalid_resume_preserves_previous(ready, name, content, status, code):
    before = ready.sql("SELECT id FROM resume")
    error(ready.client.put(RESUME, files={"file": (name, content)}), status, code)
    assert ready.sql("SELECT id FROM resume") == before
    assert ready.client.get(RESUME).json()["status"] == "ready"


def test_RES_11_replace_while_processing_and_delete(seeker, monkeypatch):
    client = seeker.client
    encoder = seeker.app.state.container.ml.bi_encoder
    old_started = Event()
    release = Event()
    original = encoder.encode

    def controlled(texts):
        if texts[0] == RU_TEXT:
            old_started.set()
            assert release.wait(5)
        return original(texts)

    monkeypatch.setattr(encoder, "encode", controlled)
    try:
        assert client.put(RESUME, files={"file": ("old.docx", docx())}).status_code == 202
        assert old_started.wait(5)
        assert client.get(RESUME).json()["status"] == "processing"
        error(client.post(MATCH, json={"filters": {}}), 409, "RESUME_NOT_READY")
        assert client.put(RESUME, files={"file": ("new.pdf", pdf())}).status_code == 202
    finally:
        release.set()
    eventually(lambda: client.get(RESUME).json(), lambda r: r["file_name"] == "new.pdf" and r["status"] == "ready")
    assert seeker.sql("SELECT array_agg(normalized_text) FROM resume_analysis") == [EN_TEXT]
    assert client.delete(RESUME).status_code == 204
    assert client.get(RESUME).status_code == 404
    assert seeker.sql("SELECT count(*) FROM resume_analysis") == 0


def test_RES_12_background_failure(seeker, monkeypatch):
    def fail(_texts):
        raise RuntimeError("controlled inference failure")

    monkeypatch.setattr(seeker.app.state.container.ml.bi_encoder, "encode", fail)
    assert seeker.client.put(RESUME, files={"file": ("resume.docx", docx())}).status_code == 202
    state = eventually(lambda: seeker.client.get(RESUME).json(), lambda r: r["status"] == "failed")
    assert state["error_message"]
    error(seeker.client.post(MATCH, json={"filters": {}}), 409, "RESUME_FAILED")


def test_resume_timeout_while_encoder_is_running(seeker, monkeypatch):
    encoder = seeker.app.state.container.ml.bi_encoder
    encode = encoder.encode
    started, release = Event(), Event()

    def blocked(texts):
        started.set()
        assert release.wait(5)
        return encode(texts)

    monkeypatch.setattr(encoder, "encode", blocked)
    monkeypatch.setattr(seeker.settings, "resume_processing_timeout_s", 0.3)
    try:
        assert seeker.client.put(RESUME, files={"file": ("resume.docx", docx())}).status_code == 202
        assert started.wait(2)
        state = eventually(lambda: seeker.client.get(RESUME).json(), lambda r: r["status"] == "failed", timeout=2)
        assert "слишком много времени" in state["error_message"]
    finally:
        release.set()
    assert seeker.sql("SELECT count(*) FROM resume_analysis") == 0


def test_MAT_01_requires_resume(seeker):
    error(seeker.client.post(MATCH, json={"filters": {}}), 409, "RESUME_NOT_FOUND")


def expected_ids(count, excluded=()):
    numbers = sorted(range(1, count + 1), key=lambda n: (n != 10, -n))
    return [f"v{n:03}" for n in numbers if n not in excluded]


@pytest.mark.parametrize("count", [0, 1, 9, 10, 11, 99, 100, 101], ids=lambda n: f"MAT-02-count-{n}")
def test_result_count_sort_order_and_page_boundaries(ready, count, record_property, monkeypatch):
    monkeypatch.setattr(ready.settings, "match_rerank_top_n", 101)
    ready.use_vacancies(count)
    expected = expected_ids(count)[:100]
    started = ready.client.post(MATCH, json={"filters": {}})
    assert started.status_code == 201
    page = started.json()
    record_property("observed_total", page["total"])
    actual = []
    for index in range(1, page["total_pages"] + 1):
        response = ready.client.get(MATCH + "/current", params={"page": index})
        assert response.status_code == 200
        current = response.json()
        assert current["run_id"] == page["run_id"]
        assert current["page"] == index
        ids = [card["id"] for card in current["items"]]
        actual.extend(ids)
    assert page["page_size"] == 10
    assert page["total"] == len(expected)
    assert page["total_pages"] == (len(expected) + 9) // 10
    assert [card["id"] for card in page["items"]] == expected[:10]
    assert actual == expected


def test_matching_limits_from_environment(make_stand, monkeypatch):
    monkeypatch.setenv("MATCH_RERANK_TOP_N", "34")
    monkeypatch.setenv("MATCH_PHRASES_PER_REQUIREMENT", "1")
    with make_stand() as stand:
        stand.use_vacancies(40)
        create_seeker(stand)
        login(stand.client)
        upload_ready(stand.client)
        assert stand.sql("SELECT count(*) FROM resume_fragment") > 1

        scorer = stand.app.state.container.ml.scorer
        score = scorer.score
        scored_pairs = []

        def capture(pairs):
            scored_pairs.extend(pairs)
            return score(pairs)

        monkeypatch.setattr(scorer, "score", capture)
        response = stand.client.post(MATCH, json={"filters": {}})

        assert response.status_code == 201
        assert response.json()["total"] == 34
        assert stand.sql("SELECT candidates_k FROM recommendation_set") == 34
        assert sorted(requirement for requirement, _ in scored_pairs) == ["Kubernetes", "Python", "SQL"]


@pytest.mark.parametrize(
    ("filters", "excluded"),
    [
        ({}, ()),
        ({"region_code": MOSCOW}, (1,)),
        ({"min_salary": 50_000}, (2, 3)),
        ({"only_with_salary": True}, (3,)),
        ({"employment_type": "full"}, (4,)),
        ({"schedule": "fullDay"}, (5,)),
        ({"experience": "between1And3"}, (6,)),
        ({"region_codes": [MOSCOW, KAZAN]}, ()),
        (
            {
                "region_code": MOSCOW,
                "min_salary": 50_000,
                "only_with_salary": True,
                "employment_type": "full",
                "schedule": "fullDay",
                "experience": "between1And3",
            },
            (1, 2, 3, 4, 5, 6),
        ),
    ],
    ids=[
        "FLT-01-none",
        "FLT-02-region",
        "FLT-03-pay",
        "FLT-04-pay-known",
        "FLT-05-employment",
        "FLT-06-schedule",
        "FLT-07-experience",
        "FLT-08-regions",
        "FLT-09-combined",
    ],
)
def test_filter_decisions(ready, filters, excluded):
    response = ready.client.post(MATCH, json={"filters": filters})
    assert response.status_code == 201
    page = response.json()
    expected = expected_ids(11, excluded)
    assert page["total"] == len(expected)
    assert [card["id"] for card in page["items"]] == expected[:10]


def test_filters_recover_legacy_import(ready):
    ready.sql(
        """UPDATE vacancy SET employment_code='Полная занятость',
           schedule_code='Полный рабочий день', experience_code=NULL, experience_years=NULL,
           raw_payload=jsonb_set(raw_payload, '{requirement,experience}', '"от 0"')
           WHERE source_id='v001'""",
        method="execute",
    )
    ready.sql(
        """UPDATE vacancy SET experience_code=NULL WHERE source_id='v002'""",
        method="execute",
    )
    migration = (MIGRATIONS_DIR / "0003_normalize_vacancy_filters.sql").read_text(encoding="utf-8")
    ready.sql(migration, method="execute")
    assert ready.sql(migration, method="execute") == "UPDATE 0"

    filters = {
        "region_code": KAZAN,
        "employment_type": "full",
        "schedule": "fullDay",
        "experience": "noExperience",
    }
    response = ready.client.post(MATCH, json={"filters": filters})
    assert response.status_code == 201
    assert [card["id"] for card in response.json()["items"]] == ["v001"]
    assert ready.sql("SELECT experience_years FROM vacancy WHERE source_id='v001'") == 0
    assert ready.sql("SELECT experience_code FROM vacancy WHERE source_id='v002'") == "between1And3"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_salary", -1),
        ("min_salary", 10_000_001),
        ("min_salary", 1.5),
        ("only_with_salary", "yes"),
        ("region_code", "UNKNOWN"),
        ("employment_type", "UNKNOWN"),
        ("schedule", "UNKNOWN"),
        ("experience", "UNKNOWN"),
    ],
    ids=[
        "FLT-10-negative",
        "FLT-11-too-high",
        "FLT-12-fraction",
        "FLT-13-flag",
        "FLT-14-region",
        "FLT-15-employment",
        "FLT-16-schedule",
        "FLT-17-experience",
    ],
)
def test_reject_invalid_filter(ready, field, value):
    body = error(ready.client.post(MATCH, json={"filters": {field: value}}), 422, "VALIDATION_ERROR")
    assert body["fields"].get(field)


def test_MAT_03_latest_run_is_replaced_and_cleared_on_logout(ready):
    client = ready.client
    first = client.post(MATCH, json={"filters": {}}).json()
    assert first["total"] == 11
    assert client.get(MATCH + "/current").json()["run_id"] == first["run_id"]
    second = client.post(MATCH, json={"filters": {"min_salary": 10_000_000}}).json()
    assert second["run_id"] != first["run_id"]
    assert second["items"] == [] and second["total"] == 0
    assert client.get(MATCH + "/current").json()["run_id"] == second["run_id"]
    assert ready.sql("SELECT count(*) FROM recommendation_set") == 1
    assert client.post(AUTH + "/logout").status_code == 204
    assert client.get(MATCH + "/current").status_code == 401
    login(client)
    error(client.get(MATCH + "/current"), 404, "NO_MATCH_RUN")
    assert ready.sql("SELECT count(*) FROM recommendation_set") == 0
    assert ready.sql("SELECT count(*) FROM matching_event") == 2


def test_VAC_01_source_explanation_and_favorites(ready):
    client = ready.client
    assert client.post(MATCH, json={"filters": {}}).status_code == 201
    path = API + "/vacancies/v011"
    detail = client.get(path).json()
    assert detail["title"] == "Тестовая вакансия v011"
    assert detail["employer_name"] == "Учебный работодатель"
    assert detail["salary_from"] == 70_000 and detail["salary_to"] == 90_000
    assert detail["source_url"] == "https://trudvsem.ru/vacancy/card/1234567890123/v011"
    assert detail["match_percent"] == 50
    fields = {r["label"]: r["value"] for r in detail["source_fields"]}
    assert fields["Требования"] == "Python; SQL; Kubernetes"
    assert fields["Профессиональная область"] == "Информационные технологии"
    assert fields["График работы"] == "Полный рабочий день"
    assert fields["Тип занятости"] == "Полная занятость"
    assert fields["Дата изменения"] == "30.11.2026 12:00"
    rows = detail["requirements"]
    assert [(r["number"], r["text"], r["status"]) for r in rows] == [
        (1, "Python", "covered"),
        (2, "SQL", "partially_covered"),
        (3, "Kubernetes", "not_covered"),
    ]
    assert all(r["resume_quote"] and r["resume_quote"] in RU_TEXT for r in rows[:2])
    assert rows[2]["resume_quote"] is None
    assert client.post(FAVORITES, json={"vacancy_id": "v011"}).status_code == 201
    assert client.post(FAVORITES, json={"vacancy_id": "v011"}).status_code == 409
    assert client.get(path).json()["is_favorite"] is True
    ready.use_vacancies(10)
    (item,) = client.get(FAVORITES).json()
    assert item["vacancy"]["id"] == "v011" and item["is_active"] is False
    assert client.delete(FAVORITES + "/v011").status_code == 204
    assert client.get(FAVORITES).json() == []


def test_API_01_openapi(stand):
    response = stand.client.get(API + "/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["openapi"].startswith("3.")
    assert schema["paths"][RESUME]["put"]["requestBody"]["content"]["multipart/form-data"]
    assert "201" in schema["paths"][MATCH]["post"]["responses"]
    assert "get" in schema["paths"][API + "/admin/drift"]
