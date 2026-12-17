-- E4 coverage architecture: versioned Gate LR cache and lossless rule/multi-span quote persistence.
CREATE TABLE IF NOT EXISTS requirement_gate_cache (
    gate_version text NOT NULL,
    text_hash text NOT NULL,
    p_na double precision NOT NULL CHECK (p_na BETWEEN 0 AND 1),
    is_assessable boolean NOT NULL,
    computed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (gate_version, text_hash)
);

ALTER TABLE requirement_coverage
    ADD COLUMN IF NOT EXISTS quote_text text,
    ADD COLUMN IF NOT EXISTS quote_spans jsonb,
    ADD COLUMN IF NOT EXISTS decision_source text;
