-- PostgreSQL 17 & Neon Serverless Postgres Bi-Temporal pgvector Schema
-- temporal-gaba-memory: 2D SQL:2011 [valid_from, valid_until) x [tx_from, tx_until)
-- Zero dollar-quoting (SQL:2021 BEGIN ATOMIC ... END; standard syntax)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE TABLE IF NOT EXISTS branches_bitemporal (
    branch_id         TEXT PRIMARY KEY,
    parent_branch_id  TEXT REFERENCES branches_bitemporal(branch_id),
    fork_as_of_tx     BIGINT,
    neon_branch_name  TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO branches_bitemporal (branch_id, parent_branch_id, fork_as_of_tx)
VALUES ('main', NULL, NULL)
ON CONFLICT (branch_id) DO NOTHING;

CREATE TABLE IF NOT EXISTS episodes_bitemporal (
    episode_id          TEXT NOT NULL,
    branch_id           TEXT NOT NULL DEFAULT 'main' REFERENCES branches_bitemporal(branch_id),
    subject_key         TEXT NOT NULL,
    valid_from          BIGINT NOT NULL,
    valid_until         BIGINT,
    valid_range         INT8RANGE GENERATED ALWAYS AS (int8range(valid_from, valid_until, '[)')) STORED,
    tx_from             BIGINT NOT NULL,
    tx_until            BIGINT,
    superseded_by       TEXT,
    revision_parent_id  TEXT,
    source_agent        TEXT NOT NULL DEFAULT 'system',
    payload             JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding           vector(384),
    secrecy_mask        INTEGER NOT NULL DEFAULT 0,
    integrity_level     INTEGER NOT NULL DEFAULT 1,
    jcs_sha256          CHAR(64) NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (branch_id, episode_id),
    CONSTRAINT chk_valid_interval CHECK (valid_until IS NULL OR valid_from < valid_until),
    CONSTRAINT chk_tx_interval CHECK (tx_until IS NULL OR tx_from <= tx_until),
    CONSTRAINT chk_superseded_pair CHECK ((tx_until IS NULL) = (superseded_by IS NULL)),
    CONSTRAINT chk_secrecy_nonneg CHECK (secrecy_mask >= 0),
    CONSTRAINT chk_integrity_nonneg CHECK (integrity_level >= 0),
    CONSTRAINT chk_jcs_sha256_hex CHECK (
        char_length(jcs_sha256) = 64
        AND jcs_sha256 = lower(jcs_sha256)
        AND length(translate(jcs_sha256, '0123456789abcdef', '')) = 0
    ),
    CONSTRAINT excl_active_valid_range EXCLUDE USING gist (
        branch_id WITH =,
        subject_key WITH =,
        valid_range WITH &&
    ) WHERE (tx_until IS NULL)
);

-- Partial HNSW index over active (non-tombstoned) heads only, eliminating
-- supersession crowding in vector ANN candidate selection.
CREATE INDEX IF NOT EXISTS idx_episodes_bitemporal_active_hnsw
    ON episodes_bitemporal USING hnsw (embedding vector_cosine_ops)
    WHERE tx_until IS NULL;

-- B-tree indexes for 2D bi-temporal point-in-time (as_of) & branch queries.
CREATE INDEX IF NOT EXISTS idx_episodes_bitemporal_asof
    ON episodes_bitemporal (branch_id, subject_key, tx_from, tx_until, valid_from, valid_until);

CREATE INDEX IF NOT EXISTS idx_episodes_bitemporal_branch_tx
    ON episodes_bitemporal (branch_id, tx_from, tx_until);

CREATE TABLE IF NOT EXISTS merkle_receipts_bitemporal (
    receipt_id           TEXT PRIMARY KEY,
    branch_id            TEXT NOT NULL REFERENCES branches_bitemporal(branch_id),
    as_of_tx             BIGINT,
    episode_count        INTEGER NOT NULL CHECK (episode_count >= 0),
    merkle_root_sha256   CHAR(64) NOT NULL,
    all_proofs_verified  BOOLEAN NOT NULL,
    receipt_json         JSONB NOT NULL,
    recorded_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_merkle_root_hex CHECK (
        char_length(merkle_root_sha256) = 64
        AND merkle_root_sha256 = lower(merkle_root_sha256)
        AND length(translate(merkle_root_sha256, '0123456789abcdef', '')) = 0
    )
);

-- SQL:2021 standard point-in-time 2D bi-temporal snapshot query (zero future-write leakage).
CREATE OR REPLACE FUNCTION query_bitemporal_as_of(
    p_branch_id TEXT,
    p_subject_key TEXT,
    p_valid_at BIGINT,
    p_tx_at BIGINT,
    p_max_secrecy INTEGER DEFAULT 2147483647,
    p_min_integrity INTEGER DEFAULT 0
)
RETURNS SETOF episodes_bitemporal
LANGUAGE sql
STABLE
BEGIN ATOMIC
    SELECT e.*
    FROM episodes_bitemporal AS e
    WHERE e.branch_id = p_branch_id
      AND (p_subject_key IS NULL OR e.subject_key = p_subject_key)
      AND e.valid_from <= p_valid_at
      AND (e.valid_until IS NULL OR p_valid_at < e.valid_until)
      AND e.tx_from <= p_tx_at
      AND (e.tx_until IS NULL OR p_tx_at < e.tx_until)
      AND e.secrecy_mask <= p_max_secrecy
      AND e.integrity_level >= p_min_integrity
    ORDER BY e.tx_from ASC, e.valid_from ASC, e.episode_id ASC;
END;

-- Partial HNSW active-head cosine search with over-fetch limit and lattice filtering.
CREATE OR REPLACE FUNCTION search_active_pgvector(
    p_branch_id TEXT,
    p_query_embedding vector(384),
    p_overfetch_k INTEGER DEFAULT 20,
    p_max_secrecy INTEGER DEFAULT 2147483647,
    p_min_integrity INTEGER DEFAULT 0
)
RETURNS TABLE (
    episode_id TEXT,
    subject_key TEXT,
    valid_from BIGINT,
    valid_until BIGINT,
    tx_from BIGINT,
    payload JSONB,
    secrecy_mask INTEGER,
    integrity_level INTEGER,
    jcs_sha256 CHAR(64),
    cosine_distance DOUBLE PRECISION
)
LANGUAGE sql
STABLE
BEGIN ATOMIC
    SELECT
        c.episode_id,
        c.subject_key,
        c.valid_from,
        c.valid_until,
        c.tx_from,
        c.payload,
        c.secrecy_mask,
        c.integrity_level,
        c.jcs_sha256,
        c.cosine_distance
    FROM (
        SELECT
            e.episode_id,
            e.subject_key,
            e.valid_from,
            e.valid_until,
            e.tx_from,
            e.payload,
            e.secrecy_mask,
            e.integrity_level,
            e.jcs_sha256,
            (e.embedding <=> p_query_embedding)::DOUBLE PRECISION AS cosine_distance
        FROM episodes_bitemporal AS e
        WHERE e.tx_until IS NULL
          AND e.embedding IS NOT NULL
          AND e.branch_id = p_branch_id
        ORDER BY e.embedding <=> p_query_embedding ASC
        LIMIT GREATEST(1, p_overfetch_k)
    ) AS c
    WHERE c.secrecy_mask <= p_max_secrecy
      AND c.integrity_level >= p_min_integrity
    ORDER BY c.cosine_distance ASC, c.episode_id ASC;
END;
