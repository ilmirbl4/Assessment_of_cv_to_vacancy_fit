-- Historical scalar verdicts remain valid, including their original model IDs.
ALTER TABLE requirement_coverage
    DROP CONSTRAINT requirement_coverage_status_check,
    DROP CONSTRAINT requirement_coverage_check,
    ADD CONSTRAINT requirement_coverage_status_check
        CHECK (status IN ('covered', 'partial', 'not_covered', 'not_assessable')),
    ADD CONSTRAINT requirement_coverage_fragment_check
        CHECK ((status IN ('not_covered', 'not_assessable')) = (best_fragment_id IS NULL));

ALTER TABLE requirement_coverage ADD COLUMN confidence real CHECK (confidence BETWEEN 0 AND 1);
ALTER TABLE recommendation_item
    ALTER COLUMN match_percent DROP NOT NULL,
    ALTER COLUMN coverage_score DROP NOT NULL,
    ALTER COLUMN final_score DROP NOT NULL;
