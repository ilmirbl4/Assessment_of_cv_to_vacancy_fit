-- Each document has a vector for the same model. Keep lexical publication in
-- the same transaction as the vector and the active vacancy.
CREATE TABLE candidate_document (
    model_id integer NOT NULL,
    vacancy_id bigint NOT NULL,
    source_id text COLLATE "C" NOT NULL,
    r03 text NOT NULL,
    input_hash bytea NOT NULL CHECK (octet_length(input_hash) = 32),
    doc_length integer NOT NULL CHECK (doc_length >= 0),
    PRIMARY KEY (model_id, vacancy_id),
    UNIQUE (model_id, source_id),
    FOREIGN KEY (vacancy_id, model_id) REFERENCES vacancy_embedding(vacancy_id, model_id) ON DELETE CASCADE
);

CREATE TABLE candidate_posting (
    model_id integer NOT NULL,
    term bytea NOT NULL,
    vacancy_id bigint NOT NULL,
    tf integer NOT NULL CHECK (tf > 0),
    PRIMARY KEY (model_id, term, vacancy_id),
    FOREIGN KEY (model_id, vacancy_id) REFERENCES candidate_document(model_id, vacancy_id) ON DELETE CASCADE
);
CREATE INDEX ix_candidate_posting_document ON candidate_posting(model_id, vacancy_id);

CREATE TABLE candidate_corpus (
    model_id integer PRIMARY KEY REFERENCES ml_model(id) ON DELETE CASCADE,
    doc_count bigint NOT NULL CHECK (doc_count >= 0),
    total_length bigint NOT NULL CHECK (total_length >= 0)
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

CREATE INDEX ix_candidate_document_vacancy ON candidate_document(vacancy_id);
CREATE TRIGGER vacancy_closed_candidate AFTER UPDATE OF is_active ON vacancy
FOR EACH ROW WHEN (OLD.is_active AND NOT NEW.is_active) EXECUTE FUNCTION remove_closed_candidate();
