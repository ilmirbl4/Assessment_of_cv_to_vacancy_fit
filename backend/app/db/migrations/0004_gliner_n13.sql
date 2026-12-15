-- Source positions and logical groups coexist with existing BIO occurrences.
ALTER TABLE vacancy_requirement
    DROP CONSTRAINT vacancy_requirement_source_field_check,
    ADD COLUMN source_item_index integer,
    ADD COLUMN confidence double precision CHECK (confidence BETWEEN 0 AND 1),
    ADD COLUMN offset_schema text NOT NULL DEFAULT 'normalized-codepoints-v1',
    ADD COLUMN modality text CHECK (modality IN ('REQUIRED','PREFERRED','NOT_REQUIRED','UNSPECIFIED')),
    ADD COLUMN logical_group integer CHECK (logical_group >= 0),
    ADD COLUMN is_representative boolean NOT NULL DEFAULT true,
    ADD CHECK (source_field IN ('requirements','duties','skills')),
    ADD CHECK (CASE WHEN source_field = 'skills'
                    THEN source_item_index IS NOT NULL AND source_item_index >= 0
                    ELSE source_item_index IS NULL END),
    ADD CHECK (is_representative OR logical_group IS NOT NULL),
    ADD CHECK (CASE WHEN offset_schema = 'raw-codepoints-v1'
                    THEN source_field <> 'duties' AND confidence IS NOT NULL AND modality IS NOT NULL
                         AND logical_group IS NOT NULL AND is_preferred = (modality = 'PREFERRED')
                    ELSE offset_schema = 'normalized-codepoints-v1' AND source_field <> 'skills' END);

DO $$
DECLARE old_key text;
BEGIN
    SELECT conname INTO STRICT old_key FROM pg_constraint
    WHERE conrelid = 'vacancy_requirement'::regclass AND contype = 'u';
    EXECUTE format('ALTER TABLE vacancy_requirement DROP CONSTRAINT %I', old_key);
END $$;

CREATE UNIQUE INDEX ux_vreq_occurrence ON vacancy_requirement
    (vacancy_id, extractor_model_id, source_field, coalesce(source_item_index,-1), span_start, span_end);
CREATE UNIQUE INDEX ux_vreq_logical_representative ON vacancy_requirement
    (vacancy_id, extractor_model_id, logical_group) WHERE is_representative AND logical_group IS NOT NULL;

CREATE TABLE ner_result_cache (
    extractor_version text NOT NULL,
    hash_version text NOT NULL,
    input_hash bytea NOT NULL CHECK (octet_length(input_hash) = 32),
    requirements_raw text NOT NULL,
    skills_raw jsonb NOT NULL CHECK (jsonb_typeof(skills_raw) = 'array'),
    entities jsonb NOT NULL CHECK (jsonb_typeof(entities) = 'array'),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (extractor_version, hash_version, input_hash)
);

ALTER TABLE vacancy ADD COLUMN embedding_input_hash bytea CHECK (octet_length(embedding_input_hash) = 32);
ALTER TABLE vacancy_embedding ADD COLUMN embedding_input_hash bytea
    CHECK (octet_length(embedding_input_hash) = 32);
ALTER TABLE vacancy_analysis
    ADD COLUMN ner_input_hash bytea CHECK (octet_length(ner_input_hash) = 32),
    ADD COLUMN ner_runtime_version text,
    ADD COLUMN ner_input jsonb CHECK (jsonb_typeof(ner_input) = 'array'),
    ADD COLUMN embedding_input_hash bytea CHECK (octet_length(embedding_input_hash) = 32),
    ADD CHECK ((ner_input IS NULL) = (ner_runtime_version IS NULL));
CREATE INDEX ix_analysis_ner_input ON vacancy_analysis(ner_runtime_version, ner_input_hash)
    WHERE ner_input_hash IS NOT NULL;
ALTER TABLE staged_vacancy ADD COLUMN source_revision bytea CHECK (octet_length(source_revision) = 32);
