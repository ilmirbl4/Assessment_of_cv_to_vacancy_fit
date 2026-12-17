-- =====================================================================
-- Система интеллектуального подбора вакансий — актуальная схема БД (PostgreSQL 16+)
-- Требуется расширение pgvector >= 0.8 (halfvec, iterative index scan)
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- Упорядоченный тип: сравнение идёт по порядку объявления значений,
-- поэтому фильтр «требуемое образование не выше моего» — это education <= 'Высшее'
CREATE TYPE education_level AS ENUM (
    'Не требуется',
    'Среднее',
    'Среднее профессиональное',
    'Незаконченное высшее',
    'Высшее'
);

-- ---------------------------------------------------------------------
-- 1. Справочники
-- ---------------------------------------------------------------------

CREATE TABLE region (
    code        varchar(13)  PRIMARY KEY,
    name        text         NOT NULL
);

CREATE TABLE profession_category (
    id          integer      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text         NOT NULL UNIQUE
);

-- ---------------------------------------------------------------------
-- 2. ML-модели
-- ---------------------------------------------------------------------

CREATE TABLE ml_model (
    id             integer      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind           text         NOT NULL CHECK (kind IN ('bi_encoder', 'cross_encoder', 'ner')),
    name           text         NOT NULL,
    version        text         NOT NULL,
    artifact_uri   text         NOT NULL,
    embedding_dim  integer      CHECK (embedding_dim BETWEEN 1 AND 4000),
    config         jsonb        NOT NULL DEFAULT '{}'::jsonb,
    metrics        jsonb        NOT NULL DEFAULT '{}'::jsonb,
    status         text         NOT NULL DEFAULT 'staging'
                                CHECK (status IN ('staging', 'active', 'archived')),
    created_at     timestamptz  NOT NULL DEFAULT now(),
    UNIQUE (name, version),
    UNIQUE (id, embedding_dim),
    CHECK ((kind = 'bi_encoder') = (embedding_dim IS NOT NULL))
);
CREATE UNIQUE INDEX ux_ml_model_one_active ON ml_model (kind) WHERE status = 'active';

-- ---------------------------------------------------------------------
-- 3. Сбор данных
-- ---------------------------------------------------------------------

CREATE TABLE ingestion_run (
    id              uuid         PRIMARY KEY,
    mode            text         NOT NULL CHECK (mode IN ('incremental', 'full')),
    snapshot_at     timestamptz  NOT NULL,
    modified_from   timestamptz,
    complete        boolean      NOT NULL DEFAULT false,
    started_at      timestamptz  NOT NULL,
    finished_at     timestamptz,
    status          text         NOT NULL DEFAULT 'running'
                                 CHECK (status IN ('running', 'success', 'partial', 'failed')),
    pages_fetched   integer      NOT NULL DEFAULT 0,
    received        integer      NOT NULL DEFAULT 0,
    inserted        integer      NOT NULL DEFAULT 0,
    updated         integer      NOT NULL DEFAULT 0,
    unchanged       integer      NOT NULL DEFAULT 0,
    deactivated     integer      NOT NULL DEFAULT 0,
    failed          integer      NOT NULL DEFAULT 0,
    error_message   text,
    CHECK (finished_at IS NULL OR finished_at >= started_at)
);

-- ---------------------------------------------------------------------
-- 4. Работодатели и вакансии
-- ---------------------------------------------------------------------

CREATE TABLE company (
    id           bigint       GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_code  text         NOT NULL UNIQUE,
    name         text         NOT NULL,
    inn          varchar(12),
    ogrn         varchar(15),
    kpp          varchar(9),
    site_url     text,
    updated_at   timestamptz  NOT NULL DEFAULT now()
);
CREATE INDEX ix_company_inn ON company (inn);

CREATE TABLE vacancy (
    id                    bigint           GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id             text             NOT NULL UNIQUE,
    company_id            bigint           NOT NULL REFERENCES company (id),
    region_code           varchar(13)      REFERENCES region (code),
    category_id           integer          REFERENCES profession_category (id),
    employment_code       text,
    schedule_code         text,
    experience_code       text,
    education             education_level,
    title                 text             NOT NULL,
    requirements          text,
    duties                text,
    qualification         text,
    experience_years      smallint         CHECK (experience_years >= 0),
    salary_min            integer          CHECK (salary_min > 0),
    salary_max            integer          CHECK (salary_max > 0),
    currency              char(3)          NOT NULL DEFAULT 'RUB',
    vacancy_url           text             NOT NULL,
    published_at          date             NOT NULL,
    source_modified_at    timestamptz      NOT NULL,
    first_seen_at         timestamptz      NOT NULL,
    last_seen_at          timestamptz      NOT NULL,
    updated_at            timestamptz      NOT NULL,
    is_active             boolean          NOT NULL DEFAULT true,
    closed_at             timestamptz,
    content_hash          bytea            NOT NULL,
    embedding_input_hash  bytea            CHECK (octet_length(embedding_input_hash) = 32),
    raw_payload           jsonb            NOT NULL,
    source_fields         jsonb            NOT NULL DEFAULT '[]'::jsonb,
    model_version         text             NOT NULL,
    last_ingestion_id     uuid             REFERENCES ingestion_run (id) ON DELETE SET NULL,
    CHECK (salary_max IS NULL OR salary_min IS NULL OR salary_min <= salary_max),
    CHECK (is_active OR closed_at IS NOT NULL)
);
CREATE INDEX ix_vacancy_company   ON vacancy (company_id);
CREATE INDEX ix_vacancy_filters   ON vacancy (region_code, employment_code, schedule_code, experience_code) WHERE is_active;
CREATE INDEX ix_vacancy_salary    ON vacancy (salary_max, salary_min)  WHERE is_active;
CREATE INDEX ix_vacancy_last_seen ON vacancy (last_seen_at)            WHERE is_active;

CREATE TABLE vacancy_requirement (
    id                   bigint            GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    vacancy_id           bigint            NOT NULL REFERENCES vacancy (id) ON DELETE CASCADE,
    requirement_type     text              NOT NULL CHECK (requirement_type IN
                         ('HARD_SKILL', 'SOFT_SKILL', 'EXPERIENCE', 'EDUCATION', 'CERTIFICATE', 'LANGUAGE')),
    is_preferred         boolean           NOT NULL DEFAULT false,
    extractor_model_id   integer           NOT NULL REFERENCES ml_model (id),
    text                 text              NOT NULL,
    source_field         text              NOT NULL CHECK (source_field IN ('requirements', 'duties', 'skills')),
    source_item_index    integer,
    span_start           integer           NOT NULL CHECK (span_start >= 0),
    span_end             integer           NOT NULL,
    confidence           double precision  CHECK (confidence BETWEEN 0 AND 1),
    offset_schema        text              NOT NULL DEFAULT 'normalized-codepoints-v1',
    modality             text              CHECK (modality IN ('REQUIRED', 'PREFERRED', 'NOT_REQUIRED', 'UNSPECIFIED')),
    logical_group        integer           CHECK (logical_group >= 0),
    is_representative    boolean           NOT NULL DEFAULT true,
    review               jsonb,
    created_at           timestamptz       NOT NULL DEFAULT now(),
    CHECK (span_end > span_start),
    CHECK (span_end - span_start = char_length(text)),
    CHECK (CASE WHEN source_field = 'skills'
                THEN source_item_index IS NOT NULL AND source_item_index >= 0
                ELSE source_item_index IS NULL END),
    CHECK (is_representative OR logical_group IS NOT NULL),
    CHECK (CASE WHEN offset_schema = 'raw-codepoints-v1'
                THEN source_field <> 'duties' AND confidence IS NOT NULL AND modality IS NOT NULL
                     AND logical_group IS NOT NULL AND is_preferred = (modality = 'PREFERRED')
                ELSE offset_schema = 'normalized-codepoints-v1' AND source_field <> 'skills' END)
);
CREATE INDEX ix_vreq_vacancy ON vacancy_requirement (vacancy_id, extractor_model_id);
CREATE UNIQUE INDEX ux_vreq_occurrence ON vacancy_requirement
    (vacancy_id, extractor_model_id, source_field, coalesce(source_item_index, -1), span_start, span_end);
CREATE UNIQUE INDEX ux_vreq_logical_representative ON vacancy_requirement
    (vacancy_id, extractor_model_id, logical_group) WHERE is_representative AND logical_group IS NOT NULL;

CREATE TABLE ner_result_cache (
    extractor_version text        NOT NULL,
    hash_version      text        NOT NULL,
    input_hash        bytea       NOT NULL CHECK (octet_length(input_hash) = 32),
    requirements_raw  text        NOT NULL,
    skills_raw        jsonb       NOT NULL CHECK (jsonb_typeof(skills_raw) = 'array'),
    entities          jsonb       NOT NULL CHECK (jsonb_typeof(entities) = 'array'),
    created_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (extractor_version, hash_version, input_hash)
);

CREATE TABLE vacancy_embedding (
    vacancy_id            bigint       NOT NULL REFERENCES vacancy (id) ON DELETE CASCADE,
    model_id              integer      NOT NULL,
    dim                   integer      NOT NULL,
    embedding             halfvec      NOT NULL,
    content_hash          bytea        NOT NULL,
    embedding_input_hash  bytea        CHECK (octet_length(embedding_input_hash) = 32),
    created_at            timestamptz  NOT NULL DEFAULT now(),
    PRIMARY KEY (vacancy_id, model_id),
    FOREIGN KEY (model_id, dim) REFERENCES ml_model (id, embedding_dim),
    CHECK (vector_dims(embedding) = dim)
);

CREATE TABLE candidate_document (
    model_id    integer  NOT NULL,
    vacancy_id  bigint   NOT NULL,
    source_id   text     COLLATE "C" NOT NULL,
    r03         text     NOT NULL,
    input_hash  bytea    NOT NULL CHECK (octet_length(input_hash) = 32),
    doc_length  integer  NOT NULL CHECK (doc_length >= 0),
    PRIMARY KEY (model_id, vacancy_id),
    UNIQUE (model_id, source_id),
    FOREIGN KEY (vacancy_id, model_id) REFERENCES vacancy_embedding (vacancy_id, model_id) ON DELETE CASCADE
);
CREATE INDEX ix_candidate_document_vacancy ON candidate_document (vacancy_id);

CREATE TABLE candidate_posting (
    model_id    integer  NOT NULL,
    term        bytea    NOT NULL,
    vacancy_id  bigint   NOT NULL,
    tf          integer  NOT NULL CHECK (tf > 0),
    PRIMARY KEY (model_id, term, vacancy_id),
    FOREIGN KEY (model_id, vacancy_id) REFERENCES candidate_document (model_id, vacancy_id) ON DELETE CASCADE
);
CREATE INDEX ix_candidate_posting_document ON candidate_posting (model_id, vacancy_id);

CREATE TABLE candidate_corpus (
    model_id      integer  PRIMARY KEY REFERENCES ml_model (id) ON DELETE CASCADE,
    doc_count     bigint   NOT NULL CHECK (doc_count >= 0),
    total_length  bigint   NOT NULL CHECK (total_length >= 0)
);

CREATE FUNCTION update_candidate_corpus() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        INSERT INTO candidate_corpus(model_id, doc_count, total_length)
        VALUES (NEW.model_id, 1, NEW.doc_length)
        ON CONFLICT (model_id) DO UPDATE SET doc_count = candidate_corpus.doc_count + 1,
            total_length = candidate_corpus.total_length + excluded.total_length;
    ELSIF TG_OP = 'UPDATE' THEN
        UPDATE candidate_corpus SET total_length = total_length + NEW.doc_length - OLD.doc_length
        WHERE model_id = NEW.model_id;
    ELSE
        UPDATE candidate_corpus SET doc_count = doc_count - 1, total_length = total_length - OLD.doc_length
        WHERE model_id = OLD.model_id;
    END IF;
    RETURN NULL;
END;
$$;

CREATE TRIGGER candidate_document_corpus AFTER INSERT OR UPDATE OF doc_length OR DELETE ON candidate_document
FOR EACH ROW EXECUTE FUNCTION update_candidate_corpus();

CREATE FUNCTION remove_closed_candidate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    DELETE FROM candidate_document WHERE vacancy_id = NEW.id;
    RETURN NULL;
END;
$$;

CREATE TRIGGER vacancy_closed_candidate AFTER UPDATE OF is_active ON vacancy
FOR EACH ROW WHEN (OLD.is_active AND NOT NEW.is_active) EXECUTE FUNCTION remove_closed_candidate();

-- ---------------------------------------------------------------------
-- 5. Пользователи и резюме
-- ---------------------------------------------------------------------

CREATE TABLE app_user (
    id                   uuid         PRIMARY KEY,
    email                text         NOT NULL,
    password_hash        text         NOT NULL,
    role                 text         NOT NULL DEFAULT 'seeker' CHECK (role IN ('seeker', 'admin')),
    is_active            boolean      NOT NULL DEFAULT true,
    filter_settings      jsonb        NOT NULL DEFAULT '{}'::jsonb,
    email_confirmed_at   timestamptz,
    consent_version      text,
    consent_accepted_at  timestamptz,
    created_at           timestamptz  NOT NULL,
    last_login_at        timestamptz,
    CHECK ((consent_version IS NULL) = (consent_accepted_at IS NULL))
);
CREATE UNIQUE INDEX ux_app_user_email ON app_user (lower(email));

CREATE TABLE user_session (
    token_hash  text         PRIMARY KEY,
    user_id     uuid         NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    created_at  timestamptz  NOT NULL,
    expires_at  timestamptz  NOT NULL
);
CREATE INDEX ix_session_user    ON user_session (user_id);
CREATE INDEX ix_session_expires ON user_session (expires_at);

CREATE TABLE auth_token (
    token_hash  text         PRIMARY KEY,
    user_id     uuid         NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    purpose     text         NOT NULL CHECK (purpose IN ('confirm_email', 'reset_password')),
    created_at  timestamptz  NOT NULL,
    expires_at  timestamptz  NOT NULL,
    used_at     timestamptz
);
CREATE INDEX ix_auth_token_user ON auth_token (user_id, purpose, created_at DESC);

CREATE TABLE resume (
    id                  uuid         PRIMARY KEY,
    user_id             uuid         NOT NULL UNIQUE REFERENCES app_user (id) ON DELETE CASCADE,
    file_name           text         NOT NULL,
    file_type           text         NOT NULL CHECK (file_type IN ('pdf', 'docx')),
    text                text         NOT NULL,
    char_count          integer      NOT NULL CHECK (char_count >= 0),
    status              text         NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    error_message       text,
    embedding_model_id  integer,
    embedding_dim       integer,
    embedding           halfvec,
    model_version       text,
    uploaded_at         timestamptz  NOT NULL,
    processed_at        timestamptz,
    FOREIGN KEY (embedding_model_id, embedding_dim) REFERENCES ml_model (id, embedding_dim),
    CHECK ((embedding IS NULL) = (embedding_model_id IS NULL)),
    CHECK ((embedding IS NULL) = (embedding_dim IS NULL)),
    CHECK (embedding IS NULL OR vector_dims(embedding) = embedding_dim),
    CHECK (status <> 'ready' OR embedding IS NOT NULL)
);
CREATE INDEX ix_resume_emb_model ON resume (embedding_model_id);
CREATE INDEX ix_resume_processing ON resume (uploaded_at) WHERE status = 'processing';

CREATE TABLE resume_fragment (
    id           bigint   GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    resume_id    uuid     NOT NULL REFERENCES resume (id) ON DELETE CASCADE,
    ord          integer  NOT NULL CHECK (ord >= 0),
    text         text     NOT NULL,
    span_start   integer  NOT NULL CHECK (span_start >= 0),
    span_end     integer  NOT NULL,
    CHECK (span_end > span_start),
    UNIQUE (resume_id, ord)
);

-- ---------------------------------------------------------------------
-- 6. Подбор: оценки покрытия, текущая выдача, избранное
-- ---------------------------------------------------------------------

CREATE TABLE requirement_gate_cache (
    gate_version  text              NOT NULL,
    text_hash     text              NOT NULL,
    p_na          double precision  NOT NULL CHECK (p_na BETWEEN 0 AND 1),
    is_assessable boolean           NOT NULL,
    computed_at   timestamptz       NOT NULL DEFAULT now(),
    PRIMARY KEY (gate_version, text_hash)
);

CREATE TABLE requirement_coverage (
    resume_id         uuid         NOT NULL REFERENCES resume (id) ON DELETE CASCADE,
    requirement_id    bigint       NOT NULL REFERENCES vacancy_requirement (id) ON DELETE CASCADE,
    model_id          integer      NOT NULL REFERENCES ml_model (id),
    status            text         NOT NULL
                                   CHECK (status IN ('covered', 'partial', 'not_covered', 'not_assessable')),
    score             real         NOT NULL CHECK (score BETWEEN 0 AND 1),
    confidence        real         CHECK (confidence BETWEEN 0 AND 1),
    best_fragment_id  bigint       REFERENCES resume_fragment (id) ON DELETE CASCADE,
    quote_text        text,
    quote_spans       jsonb,
    decision_source   text,
    computed_at       timestamptz  NOT NULL DEFAULT now(),
    PRIMARY KEY (resume_id, requirement_id, model_id),
    CONSTRAINT requirement_coverage_fragment_check
        CHECK ((status IN ('not_covered', 'not_assessable')) = (best_fragment_id IS NULL))
);
CREATE INDEX ix_cov_requirement ON requirement_coverage (requirement_id);
CREATE INDEX ix_cov_fragment    ON requirement_coverage (best_fragment_id) WHERE best_fragment_id IS NOT NULL;

CREATE TABLE recommendation_set (
    user_id           uuid         PRIMARY KEY REFERENCES app_user (id) ON DELETE CASCADE,
    run_id            uuid         NOT NULL UNIQUE,
    resume_id         uuid         NOT NULL REFERENCES resume (id) ON DELETE CASCADE,
    bi_encoder_id     integer      NOT NULL REFERENCES ml_model (id),
    cross_encoder_id  integer      NOT NULL REFERENCES ml_model (id),
    filters           jsonb        NOT NULL DEFAULT '{}'::jsonb,
    candidates_k      integer      NOT NULL CHECK (candidates_k > 0),
    top_n             integer      NOT NULL CHECK (top_n > 0),
    computed_at       timestamptz  NOT NULL DEFAULT now(),
    CHECK (top_n <= candidates_k)
);
CREATE INDEX ix_recset_resume ON recommendation_set (resume_id);

CREATE TABLE recommendation_item (
    user_id          uuid      NOT NULL REFERENCES recommendation_set (user_id) ON DELETE CASCADE,
    rank             integer   NOT NULL CHECK (rank >= 1),
    vacancy_id       bigint    NOT NULL REFERENCES vacancy (id) ON DELETE CASCADE,
    retrieval_score  real      NOT NULL,
    coverage_score   real      CHECK (coverage_score BETWEEN 0 AND 1),
    final_score      real,
    match_percent    smallint  CHECK (match_percent BETWEEN 0 AND 100),
    PRIMARY KEY (user_id, rank),
    UNIQUE (user_id, vacancy_id)
);
CREATE INDEX ix_item_vacancy ON recommendation_item (vacancy_id);

CREATE TABLE favorite (
    user_id     uuid         NOT NULL REFERENCES app_user (id) ON DELETE CASCADE,
    vacancy_id  bigint       NOT NULL REFERENCES vacancy (id) ON DELETE CASCADE,
    created_at  timestamptz  NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, vacancy_id)
);
CREATE INDEX ix_favorite_vacancy ON favorite (vacancy_id);

-- ---------------------------------------------------------------------
-- 7. Мониторинг и runtime-состояние
-- ---------------------------------------------------------------------

CREATE TABLE quality_daily_stat (
    day               date     NOT NULL,
    bi_encoder_id     integer  NOT NULL REFERENCES ml_model (id),
    cross_encoder_id  integer  NOT NULL REFERENCES ml_model (id),
    rank              integer  NOT NULL CHECK (rank >= 1),
    impressions       integer  NOT NULL DEFAULT 0 CHECK (impressions >= 0),
    favorites         integer  NOT NULL DEFAULT 0 CHECK (favorites >= 0),
    clicks            integer  NOT NULL DEFAULT 0 CHECK (clicks >= 0),
    PRIMARY KEY (day, bi_encoder_id, cross_encoder_id, rank)
);

CREATE TABLE resume_stat (
    id              bigint     GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id        integer    NOT NULL REFERENCES ml_model (id),
    uploaded_on     date       NOT NULL,
    char_count      integer    NOT NULL CHECK (char_count >= 0),
    fragment_count  integer    NOT NULL CHECK (fragment_count >= 0),
    emb_projection  real[]     NOT NULL CHECK (cardinality(emb_projection) BETWEEN 1 AND 64)
);
CREATE INDEX ix_resume_stat_day ON resume_stat (model_id, uploaded_on);

CREATE TABLE drift_metric (
    id              bigint            GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entity_type     text              NOT NULL CHECK (entity_type IN ('vacancy', 'resume')),
    checked_at      timestamptz       NOT NULL,
    model_id        integer           REFERENCES ml_model (id),
    reference_from  timestamptz       NOT NULL,
    reference_to    timestamptz       NOT NULL,
    current_from    timestamptz       NOT NULL,
    current_to      timestamptz       NOT NULL,
    reference_uri   text,
    metric          text              NOT NULL CHECK (metric IN ('psi', 'ks', 'adversarial_auc')),
    feature         text              NOT NULL,
    value           double precision  NOT NULL,
    p_value         double precision,
    threshold       double precision  NOT NULL,
    is_alert        boolean           NOT NULL,
    CHECK (reference_from < reference_to AND current_from < current_to),
    UNIQUE (entity_type, checked_at, metric, feature)
);
CREATE INDEX ix_drift_time ON drift_metric (entity_type, checked_at DESC);

CREATE TABLE matching_event (
    run_id         uuid         PRIMARY KEY,
    at             timestamptz  NOT NULL,
    duration_ms    integer      NOT NULL CHECK (duration_ms >= 0),
    results_count  integer      NOT NULL CHECK (results_count >= 0),
    pipeline_id    text
);
CREATE INDEX ix_matching_event_at ON matching_event (at);

CREATE TABLE favorite_from_run_event (
    run_id  uuid         PRIMARY KEY,
    at      timestamptz  NOT NULL
);
CREATE INDEX ix_favorite_event_at ON favorite_from_run_event (at);

CREATE TABLE pipeline_state (
    singleton           boolean      PRIMARY KEY DEFAULT true CHECK (singleton),
    pipeline_id         text,
    phase               text         NOT NULL DEFAULT 'pending',
    progress            bigint       NOT NULL DEFAULT 0,
    total               bigint       NOT NULL DEFAULT 0,
    error               text,
    updated_at          timestamptz  NOT NULL DEFAULT now(),
    initial_complete    boolean      NOT NULL DEFAULT false,
    next_collection_at  timestamptz  NOT NULL DEFAULT now(),
    next_full_at        timestamptz  NOT NULL DEFAULT now()
);
INSERT INTO pipeline_state(singleton) VALUES(true);

CREATE TABLE processing_job (
    id          text         PRIMARY KEY,
    kind        text         NOT NULL,
    status      text         NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'success', 'failed')),
    cursor      bigint       NOT NULL DEFAULT 0,
    total       bigint       NOT NULL DEFAULT 0,
    metadata    jsonb        NOT NULL DEFAULT '{}',
    error       text,
    updated_at  timestamptz  NOT NULL DEFAULT now()
);

CREATE TABLE vacancy_analysis (
    vacancy_id            bigint  NOT NULL REFERENCES vacancy (id) ON DELETE CASCADE,
    pipeline_id           text    NOT NULL,
    content_hash          bytea   NOT NULL,
    ner_id                integer NOT NULL REFERENCES ml_model (id),
    bi_id                 integer NOT NULL REFERENCES ml_model (id),
    ner_input_hash        bytea   CHECK (octet_length(ner_input_hash) = 32),
    ner_runtime_version   text,
    ner_input             jsonb   CHECK (jsonb_typeof(ner_input) = 'array'),
    embedding_input_hash  bytea   CHECK (octet_length(embedding_input_hash) = 32),
    PRIMARY KEY (vacancy_id, pipeline_id),
    CHECK ((ner_input IS NULL) = (ner_runtime_version IS NULL))
);
CREATE INDEX ix_analysis_ner_input ON vacancy_analysis (ner_runtime_version, ner_input_hash)
    WHERE ner_input_hash IS NOT NULL;

CREATE TABLE staged_vacancy (
    job_id           text    NOT NULL REFERENCES processing_job (id) ON DELETE CASCADE,
    vacancy_id       bigint  NOT NULL REFERENCES vacancy (id) ON DELETE CASCADE,
    content_hash     bytea   NOT NULL,
    source_revision  bytea   CHECK (octet_length(source_revision) = 32),
    analysis         jsonb   NOT NULL,
    PRIMARY KEY (job_id, vacancy_id)
);

CREATE TABLE resume_analysis (
    resume_id        uuid     NOT NULL REFERENCES resume (id) ON DELETE CASCADE,
    pipeline_id      text     NOT NULL,
    model_id         integer  NOT NULL,
    dim              integer  NOT NULL,
    embedding        halfvec  NOT NULL,
    fragments        jsonb    NOT NULL,
    skills           jsonb    NOT NULL,
    normalized_text  text     NOT NULL,
    PRIMARY KEY (resume_id, pipeline_id),
    FOREIGN KEY (model_id, dim) REFERENCES ml_model (id, embedding_dim),
    CHECK (vector_dims(embedding) = dim)
);

CREATE TABLE match_cache (
    resume_id     uuid    NOT NULL REFERENCES resume (id) ON DELETE CASCADE,
    vacancy_id    bigint  NOT NULL REFERENCES vacancy (id) ON DELETE CASCADE,
    pipeline_id   text    NOT NULL,
    content_hash  bytea   NOT NULL,
    result        jsonb   NOT NULL,
    PRIMARY KEY (resume_id, vacancy_id, pipeline_id)
);

CREATE TABLE source_batch (
    checksum   text     PRIMARY KEY,
    file_name  text     NOT NULL,
    run_id     uuid     NOT NULL REFERENCES ingestion_run (id),
    cursor     bigint   NOT NULL DEFAULT 0,
    complete   boolean  NOT NULL DEFAULT false
);

CREATE TABLE feature_observation (
    event_key     text         PRIMARY KEY,
    source_id     text         NOT NULL,
    content_hash  text         NOT NULL,
    pipeline_id   text         NOT NULL,
    reference_id  text         NOT NULL,
    batch_id      uuid         REFERENCES ingestion_run (id) ON DELETE SET NULL,
    observed_at   timestamptz  NOT NULL DEFAULT now(),
    features      jsonb        NOT NULL
);
CREATE INDEX ix_features_period ON feature_observation (pipeline_id, observed_at);

CREATE TABLE reference_features (
    reference_id  text   NOT NULL,
    pipeline_id   text   NOT NULL,
    source_id     text   NOT NULL,
    content_hash  text   NOT NULL,
    features      jsonb  NOT NULL,
    PRIMARY KEY (reference_id, pipeline_id, source_id)
);

CREATE TABLE monitoring_cache (
    cache_key    text         PRIMARY KEY,
    computed_at  timestamptz  NOT NULL DEFAULT now(),
    payload      jsonb        NOT NULL
);

CREATE TABLE resume_observation (
    id           bigint       GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    observed_at  timestamptz  NOT NULL DEFAULT now(),
    pipeline_id  text         NOT NULL,
    features     jsonb        NOT NULL
);

CREATE TABLE score_observation (
    run_id       uuid    PRIMARY KEY REFERENCES matching_event (run_id) ON DELETE CASCADE,
    pipeline_id  text    NOT NULL,
    score        real    NOT NULL CHECK (score BETWEEN 0 AND 1)
);

CREATE TABLE requirement_embedding (
    text_hash  text     NOT NULL,
    model_id   integer  NOT NULL,
    dim        integer  NOT NULL,
    embedding  halfvec  NOT NULL,
    PRIMARY KEY (text_hash, model_id),
    FOREIGN KEY (model_id, dim) REFERENCES ml_model (id, embedding_dim),
    CHECK (vector_dims(embedding) = dim)
);
