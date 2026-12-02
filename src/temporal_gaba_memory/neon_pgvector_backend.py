"""Serverless PostgreSQL & Neon (pgvector + Copy-on-Write Branching) Bi-Temporal Backend.

Provides a zero-mandatory-dependency PostgreSQL 17 / Neon Serverless adapter for
2D SQL:2011 bi-temporal agent memory (`[valid_from, valid_until) x [tx_from, tx_until)`),
partial HNSW active-head indexing (`WHERE tx_until IS NULL`), Binomial-KL crowding-safe
over-fetching, copy-on-write branch isolation, and RFC 8785 / RFC 6962 Merkle provenance.

At runtime:
- Runs out-of-the-box with zero external packages via an embedded, wire-compatible
  offline SQLite transaction executor (`dsn=None` or `sqlite://...`).
- Seamlessly binds to live Neon Serverless PostgreSQL / PostgreSQL 17 via optional
  `psycopg` v3 (`pip install "temporal-gaba-memory[neon]"`) with automatic
  `-pooler.` PgBouncer transaction-mode detection (`prepare_threshold=None`)
  and mandatory TLS (`sslmode=require`) for non-loopback hosts.

License: MIT
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import importlib
import json
import math
import pathlib
import re
import sqlite3
from types import MappingProxyType
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit, urlunsplit

from .bitemporal_agm import (
    _freeze_json_value,
    _half_open_contains,
    _half_open_overlaps,
    _thaw_json_value,
)
from .crowding_consolidation import (
    MerkleInclusionProof,
    binomial_kl_tail_bound,
    build_rfc6962_merkle_root,
    compute_safe_overfetch_k,
    generate_rfc6962_inclusion_proof,
    jcs_canonicalize,
    theoretical_unfiltered_recall_at_k,
    verify_rfc6962_inclusion_proof,
)
from .engine import vec_dot, vec_normalize

__all__ = [
    "NEON_BACKEND_VERSION",
    "DEFAULT_EMBEDDING_DIM",
    "ALLOWED_SSL_MODES",
    "TLS_ENFORCED_SSL_MODES",
    "NeonConnectionConfig",
    "NeonEpisodeRecord",
    "NeonBranchRecord",
    "NeonRevisionReceipt",
    "NeonScoredCandidate",
    "NeonRetrievalReport",
    "NeonMerkleSnapshotReceipt",
    "NeonInvariantAuditReport",
    "NeonBitemporalAdapter",
    "load_neon_schema_sql",
]

NEON_BACKEND_VERSION = "1.0.0"
DEFAULT_EMBEDDING_DIM = 384
ALLOWED_SSL_MODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})
TLS_ENFORCED_SSL_MODES = frozenset({"require", "verify-ca", "verify-full"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_AUTO_EP_RE = re.compile(r"^ep_(\d+)\Z")
_SENSITIVE_QUERY_TOKENS = (
    "password",
    "passfile",
    "sslpassword",
    "sslkey",
    "api_key",
    "apikey",
    "access_token",
    "token",
    "auth",
    "secret",
    "key",
    "credential",
)


def _is_sensitive_query_key(key: str) -> bool:
    lk = key.strip().lower()
    return any(tok in lk for tok in _SENSITIVE_QUERY_TOKENS)


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _require_int_nonbool(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer (bool is rejected).")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite (got {value!r}).")
        if not value.is_integer():
            raise ValueError(f"{name} must be an exact integer timestamp (got {value!r}).")
        return int(value)
    raise TypeError(f"{name} must be an integer (got {type(value).__name__}).")


def _require_nonneg_int(value: Any, name: str) -> int:
    ival = _require_int_nonbool(value, name)
    if ival < 0:
        raise ValueError(f"{name} must be >= 0 (got {ival}).")
    return ival


def _require_finite_float_nonbool(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number (bool is rejected).")
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric (got {type(value).__name__}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    return 0.0 if fval == 0.0 else fval


def _validate_embedding(
    vec: Optional[Sequence[float]],
    expected_dim: int,
    *,
    allow_none: bool = True,
    name: str = "embedding",
) -> Tuple[float, ...]:
    if vec is None:
        if allow_none:
            return ()
        raise ValueError(f"{name} must not be None.")
    if isinstance(vec, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a numeric sequence, not {type(vec).__name__}.")
    items = list(vec)
    if not items:
        if allow_none:
            return ()
        raise ValueError(f"{name} must be a non-empty {expected_dim}-D vector.")
    if len(items) != expected_dim:
        raise ValueError(f"{name} dimension mismatch: expected {expected_dim}, got {len(items)}.")
    out: List[float] = []
    for idx, raw in enumerate(items):
        out.append(_require_finite_float_nonbool(raw, f"{name}[{idx}]"))
    return tuple(out)


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower().strip("[]")
    return normalized in _LOOPBACK_HOSTS


def _is_neon_pooler_host(host: str) -> bool:
    normalized = host.strip().lower()
    return ("-pooler." in normalized) or (".pooler." in normalized) or normalized.endswith("-pooler")


def _compute_snapshot_jcs_sha256(snapshot_fact: Mapping[str, Any]) -> str:
    canonical_bytes = jcs_canonicalize(_thaw_json_value(snapshot_fact))
    return hashlib.sha256(canonical_bytes).hexdigest()


def _format_pgvector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _parse_embedding_value(raw: Any) -> Tuple[float, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return ()
        parsed = json.loads(stripped)
        return tuple(float(x) for x in parsed)
    if isinstance(raw, (list, tuple)):
        return tuple(float(x) for x in raw)
    raise TypeError(f"Unsupported stored embedding representation: {type(raw).__name__}")


def load_neon_schema_sql() -> str:
    """Load the canonical PostgreSQL 17 / Neon Serverless pgvector DDL script."""
    repo_sql = pathlib.Path(__file__).resolve().parents[2] / "sql" / "001_neon_bitemporal_pgvector.sql"
    if repo_sql.is_file():
        return repo_sql.read_text(encoding="utf-8")
    return _EMBEDDED_POSTGRES_SCHEMA_SQL


_EMBEDDED_POSTGRES_SCHEMA_SQL = """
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

CREATE INDEX IF NOT EXISTS idx_episodes_bitemporal_active_hnsw
    ON episodes_bitemporal USING hnsw (embedding vector_cosine_ops)
    WHERE tx_until IS NULL;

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
""".strip()


_SQLITE_COMPAT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS branches_bitemporal (
    branch_id         TEXT PRIMARY KEY,
    parent_branch_id  TEXT REFERENCES branches_bitemporal(branch_id),
    fork_as_of_tx     INTEGER,
    neon_branch_name  TEXT,
    created_seq       INTEGER NOT NULL
);

INSERT OR IGNORE INTO branches_bitemporal (branch_id, parent_branch_id, fork_as_of_tx, neon_branch_name, created_seq)
VALUES ('main', NULL, NULL, 'main', 0);

CREATE TABLE IF NOT EXISTS episodes_bitemporal (
    episode_id          TEXT NOT NULL,
    branch_id           TEXT NOT NULL DEFAULT 'main' REFERENCES branches_bitemporal(branch_id),
    subject_key         TEXT NOT NULL,
    valid_from          INTEGER NOT NULL,
    valid_until         INTEGER,
    tx_from             INTEGER NOT NULL,
    tx_until            INTEGER,
    superseded_by       TEXT,
    revision_parent_id  TEXT,
    source_agent        TEXT NOT NULL DEFAULT 'system',
    payload_json        TEXT NOT NULL DEFAULT '{}',
    embedding_json      TEXT,
    secrecy_mask        INTEGER NOT NULL DEFAULT 0,
    integrity_level     INTEGER NOT NULL DEFAULT 1,
    jcs_sha256          TEXT NOT NULL,
    seq_no              INTEGER NOT NULL,
    PRIMARY KEY (branch_id, episode_id),
    CHECK (valid_until IS NULL OR valid_from < valid_until),
    CHECK (tx_until IS NULL OR tx_from <= tx_until),
    CHECK ((tx_until IS NULL) = (superseded_by IS NULL)),
    CHECK (secrecy_mask >= 0),
    CHECK (integrity_level >= 0),
    CHECK (length(jcs_sha256) = 64)
);

CREATE INDEX IF NOT EXISTS idx_episodes_bitemporal_asof
    ON episodes_bitemporal (branch_id, subject_key, tx_from, tx_until, valid_from, valid_until);

CREATE INDEX IF NOT EXISTS idx_episodes_bitemporal_active
    ON episodes_bitemporal (branch_id, tx_until)
    WHERE tx_until IS NULL;

CREATE TABLE IF NOT EXISTS merkle_receipts_bitemporal (
    receipt_id           TEXT PRIMARY KEY,
    branch_id            TEXT NOT NULL REFERENCES branches_bitemporal(branch_id),
    as_of_tx             INTEGER,
    episode_count        INTEGER NOT NULL CHECK (episode_count >= 0),
    merkle_root_sha256   TEXT NOT NULL CHECK (length(merkle_root_sha256) = 64),
    all_proofs_verified  INTEGER NOT NULL CHECK (all_proofs_verified IN (0, 1)),
    receipt_json         TEXT NOT NULL
);
""".strip()


@dataclass(frozen=True)
class NeonConnectionConfig:
    """Validated, secret-redacting connection configuration for Neon / PostgreSQL 17.

    Automatically detects Neon `-pooler.` PgBouncer transaction-pooling endpoints and
    enforces `prepare_threshold=None` alongside TLS (`sslmode=require`) for all
    non-loopback hosts. Credentials are never revealed in `repr()`, `str()`, or
    `to_dict()`.
    """

    host: str
    database: str
    port: int = 5432
    username: str = ""
    password: Optional[str] = field(default=None, repr=False, compare=False)
    scheme: str = "postgresql"
    sslmode: str = "require"
    pgbouncer_transaction_mode: bool = False
    prepare_threshold: Optional[int] = 5
    connect_timeout: float = 10.0
    application_name: str = "temporal-gaba-memory"
    extra_params: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.scheme not in {"postgresql", "postgres"}:
            raise ValueError(f"Unsupported DSN scheme {self.scheme!r}; expected 'postgresql' or 'postgres'.")
        _require_nonempty_str(self.host, "host")
        _require_nonempty_str(self.database, "database")
        _require_nonempty_str(self.application_name, "application_name")

        if isinstance(self.pgbouncer_transaction_mode, bool) is False:
            raise TypeError("pgbouncer_transaction_mode must be a bool.")

        port_val = _require_int_nonbool(self.port, "port")
        if port_val < 1 or port_val > 65535:
            raise ValueError(f"port must lie in [1, 65535] (got {port_val}).")
        object.__setattr__(self, "port", port_val)

        timeout_val = _require_finite_float_nonbool(self.connect_timeout, "connect_timeout")
        if timeout_val <= 0.0:
            raise ValueError(f"connect_timeout must be > 0 (got {timeout_val}).")
        object.__setattr__(self, "connect_timeout", timeout_val)

        if self.sslmode not in ALLOWED_SSL_MODES:
            raise ValueError(f"Invalid sslmode {self.sslmode!r}; expected one of {sorted(ALLOWED_SSL_MODES)}.")
        if not _is_loopback_host(self.host) and self.sslmode not in TLS_ENFORCED_SSL_MODES:
            raise ValueError(
                f"TLS sslmode in {sorted(TLS_ENFORCED_SSL_MODES)} is required for non-loopback host "
                f"{self.host!r} (got {self.sslmode!r})."
            )

        if self.pgbouncer_transaction_mode and self.prepare_threshold is not None:
            raise ValueError(
                "PgBouncer transaction pooling (pgbouncer_transaction_mode=True) requires prepare_threshold=None."
            )
        if self.prepare_threshold is not None:
            prep = _require_nonneg_int(self.prepare_threshold, "prepare_threshold")
            object.__setattr__(self, "prepare_threshold", prep)

        clean_extra: Dict[str, str] = {}
        for k, v in dict(self.extra_params).items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise TypeError("extra_params keys and values must be strings.")
            if k.strip().lower() in {"password", "passfile"}:
                continue
            clean_extra[k] = v
        object.__setattr__(self, "extra_params", MappingProxyType(clean_extra))

    @classmethod
    def from_dsn(
        cls,
        dsn: str,
        *,
        sslmode: Optional[str] = None,
        connect_timeout: float = 10.0,
        application_name: str = "temporal-gaba-memory",
        prepare_threshold: Optional[int] = None,
    ) -> "NeonConnectionConfig":
        """Parse a `postgresql://` DSN with `-pooler.` PgBouncer & TLS enforcement."""
        _require_nonempty_str(dsn, "dsn")
        parsed = urlsplit(dsn.strip())
        scheme = parsed.scheme.lower()
        if scheme not in {"postgresql", "postgres"}:
            raise ValueError(f"Unsupported PostgreSQL DSN scheme {scheme!r}.")

        host = parsed.hostname
        if not host:
            raise ValueError("PostgreSQL DSN is missing a valid host.")
        try:
            port = parsed.port if parsed.port is not None else 5432
        except ValueError as exc:
            raise ValueError("PostgreSQL DSN contains an invalid port.") from exc

        database = parsed.path.lstrip("/")
        if not database:
            raise ValueError("PostgreSQL DSN is missing a database name.")

        username = unquote(parsed.username) if parsed.username is not None else ""
        password = unquote(parsed.password) if parsed.password is not None else None

        qs = parse_qs(parsed.query, keep_blank_values=False)
        for qk, qvals in qs.items():
            if qk.strip().lower() == "password" and qvals:
                if password is not None:
                    raise ValueError("PostgreSQL DSN specifies password in both userinfo and query parameters.")
                password = qvals[-1]

        dsn_sslmode = qs.get("sslmode", [None])[0]
        if sslmode is not None:
            effective_sslmode = sslmode
        elif dsn_sslmode is not None:
            effective_sslmode = dsn_sslmode
        else:
            effective_sslmode = "prefer" if _is_loopback_host(host) else "require"

        pgbouncer_param = (qs.get("pgbouncer", [""])[0]).strip().lower()
        is_pooler = _is_neon_pooler_host(host) or (pgbouncer_param in {"1", "true", "yes"})

        if is_pooler:
            if prepare_threshold is not None:
                raise ValueError(
                    "Pooled Neon/PgBouncer host detected; prepare_threshold must remain None."
                )
            effective_prepare_threshold: Optional[int] = None
        else:
            effective_prepare_threshold = 5 if prepare_threshold is None else prepare_threshold

        dsn_app_name = qs.get("application_name", [None])[0]
        effective_app_name = dsn_app_name or application_name

        extra: Dict[str, str] = {}
        for k, vals in qs.items():
            lk = k.strip().lower()
            if lk in {"sslmode", "application_name", "connect_timeout", "pgbouncer", "password", "passfile"}:
                continue
            if vals:
                extra[k] = vals[-1]

        return cls(
            host=host,
            database=database,
            port=port,
            username=username,
            password=password,
            scheme=scheme,
            sslmode=effective_sslmode,
            pgbouncer_transaction_mode=is_pooler,
            prepare_threshold=effective_prepare_threshold,
            connect_timeout=connect_timeout,
            application_name=effective_app_name,
            extra_params=MappingProxyType(extra),
        )

    def _build_dsn(self, *, include_password: bool) -> str:
        host_fmt = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
        auth = ""
        if self.username:
            user_q = quote(self.username, safe="")
            if self.password is not None:
                pw_part = quote(self.password, safe="") if include_password else "***"
                auth = f"{user_q}:{pw_part}@"
            else:
                auth = f"{user_q}@"
        elif self.password is not None:
            pw_part = quote(self.password, safe="") if include_password else "***"
            auth = f":{pw_part}@"

        netloc = f"{auth}{host_fmt}:{self.port}"
        query_items: List[Tuple[str, str]] = [
            ("sslmode", self.sslmode),
            ("application_name", self.application_name),
        ]
        for k in sorted(self.extra_params.keys()):
            val = "***" if (not include_password and _is_sensitive_query_key(k)) else self.extra_params[k]
            query_items.append((k, val))
        safe_chars = "" if include_password else "*"
        return urlunsplit((self.scheme, netloc, f"/{self.database}", urlencode(query_items, safe=safe_chars), ""))

    def redacted_dsn(self) -> str:
        """Return DSN with any password replaced by `***`."""
        return self._build_dsn(include_password=False)

    def to_psycopg_kwargs(self) -> Dict[str, Any]:
        """Build safe keyword arguments for `psycopg.connect(...)`."""
        return {
            "conninfo": self._build_dsn(include_password=True),
            "prepare_threshold": self.prepare_threshold,
            "connect_timeout": self.connect_timeout,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-safe configuration dictionary with credentials redacted."""
        return {
            "redacted_dsn": self.redacted_dsn(),
            "host": self.host,
            "port": self.port,
            "database": self.database,
            "username": self.username,
            "has_password": self.password is not None,
            "sslmode": self.sslmode,
            "pgbouncer_transaction_mode": self.pgbouncer_transaction_mode,
            "prepare_threshold": self.prepare_threshold,
            "connect_timeout": self.connect_timeout,
            "application_name": self.application_name,
        }

    def __repr__(self) -> str:
        return (
            f"NeonConnectionConfig(dsn={self.redacted_dsn()!r}, "
            f"pgbouncer_transaction_mode={self.pgbouncer_transaction_mode!r}, "
            f"prepare_threshold={self.prepare_threshold!r})"
        )

    def __str__(self) -> str:
        return self.redacted_dsn()


@dataclass(frozen=True)
class NeonEpisodeRecord:
    """Immutable 2D bi-temporal episode persisted in `episodes_bitemporal`."""

    episode_id: str
    branch_id: str
    subject_key: str
    valid_from: int
    valid_until: Optional[int]
    tx_from: int
    tx_until: Optional[int]
    superseded_by: Optional[str]
    revision_parent_id: Optional[str]
    source_agent: str
    payload: Mapping[str, Any]
    embedding: Tuple[float, ...]
    secrecy_mask: int
    integrity_level: int
    jcs_sha256: str

    def __post_init__(self) -> None:
        _require_nonempty_str(self.episode_id, "episode_id")
        _require_nonempty_str(self.branch_id, "branch_id")
        _require_nonempty_str(self.subject_key, "subject_key")
        _require_nonempty_str(self.source_agent, "source_agent")
        vf = _require_int_nonbool(self.valid_from, "valid_from")
        object.__setattr__(self, "valid_from", vf)
        if self.valid_until is not None:
            vu = _require_int_nonbool(self.valid_until, "valid_until")
            if vu <= vf:
                raise ValueError(f"valid_until ({vu}) must exceed valid_from ({vf}).")
            object.__setattr__(self, "valid_until", vu)
        tf = _require_int_nonbool(self.tx_from, "tx_from")
        object.__setattr__(self, "tx_from", tf)
        if self.tx_until is not None:
            tu = _require_int_nonbool(self.tx_until, "tx_until")
            if tu < tf:
                raise ValueError(f"tx_until ({tu}) cannot precede tx_from ({tf}).")
            object.__setattr__(self, "tx_until", tu)
        if (self.tx_until is None) != (self.superseded_by is None):
            raise ValueError("tx_until and superseded_by must both be None or both populated.")
        _require_nonneg_int(self.secrecy_mask, "secrecy_mask")
        _require_nonneg_int(self.integrity_level, "integrity_level")
        if not isinstance(self.jcs_sha256, str) or not _HEX64_RE.match(self.jcs_sha256):
            raise ValueError("jcs_sha256 must be a 64-character lowercase hex digest.")
        frozen_payload = _freeze_json_value(dict(self.payload) if self.payload is not None else {}, "payload")
        object.__setattr__(self, "payload", frozen_payload)
        emb = tuple(_require_finite_float_nonbool(x, f"embedding[{i}]") for i, x in enumerate(self.embedding))
        object.__setattr__(self, "embedding", emb)

    @property
    def is_active(self) -> bool:
        return self.tx_until is None

    def contains_valid(self, valid_at: int) -> bool:
        return _half_open_contains(self.valid_from, self.valid_until, _require_int_nonbool(valid_at, "valid_at"))

    def contains_tx(self, tx_at: int) -> bool:
        return _half_open_contains(self.tx_from, self.tx_until, _require_int_nonbool(tx_at, "tx_at"))

    def is_visible_as_of(self, valid_at: int, tx_at: int) -> bool:
        return self.contains_valid(valid_at) and self.contains_tx(tx_at)

    def to_snapshot_fact(self) -> Dict[str, Any]:
        """Branch-independent observable snapshot projection hashed into `jcs_sha256`."""
        return {
            "episode_id": self.episode_id,
            "subject_key": self.subject_key,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "tx_from": self.tx_from,
            "revision_parent_id": self.revision_parent_id,
            "source_agent": self.source_agent,
            "payload": _thaw_json_value(self.payload),
            "embedding": list(self.embedding),
            "secrecy_mask": self.secrecy_mask,
            "integrity_level": self.integrity_level,
        }

    def verify_jcs_sha256(self) -> bool:
        return _compute_snapshot_jcs_sha256(self.to_snapshot_fact()) == self.jcs_sha256

    def to_dict(self) -> Dict[str, Any]:
        out = self.to_snapshot_fact()
        out["branch_id"] = self.branch_id
        out["tx_until"] = self.tx_until
        out["superseded_by"] = self.superseded_by
        out["jcs_sha256"] = self.jcs_sha256
        return out


@dataclass(frozen=True)
class NeonBranchRecord:
    """Lineage metadata for a copy-on-write bi-temporal branch."""

    branch_id: str
    parent_branch_id: Optional[str]
    fork_as_of_tx: Optional[int]
    neon_branch_name: Optional[str]


@dataclass(frozen=True)
class NeonRevisionReceipt:
    """Atomic 2D split-revision or retraction commit receipt."""

    branch_id: str
    tx_timestamp: int
    subject_key: str
    inserted_head_id: Optional[str]
    closed_episode_ids: Tuple[str, ...]
    residual_episode_ids: Tuple[str, ...]
    head_episode: Optional[NeonEpisodeRecord]
    closed_episodes: Tuple[NeonEpisodeRecord, ...]
    residual_episodes: Tuple[NeonEpisodeRecord, ...]
    receipt_sha256: str


@dataclass(frozen=True)
class NeonScoredCandidate:
    """Ranked candidate episode returned by crowding-safe pgvector retrieval."""

    episode: NeonEpisodeRecord
    cosine_similarity: float
    cosine_distance: float


@dataclass(frozen=True)
class NeonRetrievalReport:
    """Telemetry and ranked results from Binomial-KL crowding-safe active retrieval."""

    branch_id: str
    valid_at: Optional[int]
    tx_at: Optional[int]
    k_requested: int
    k_effective_overfetch: int
    tombstone_ratio: float
    theoretical_unfiltered_recall: float
    kl_failure_bound: float
    candidate_pool_size: int
    stale_trap_count: int
    selected: Tuple[NeonScoredCandidate, ...]


@dataclass(frozen=True)
class NeonMerkleSnapshotReceipt:
    """RFC 8785 + RFC 6962 cryptographic Merkle snapshot receipt for a branch."""

    receipt_id: str
    branch_id: str
    as_of_tx: Optional[int]
    episode_count: int
    merkle_root_sha256: str
    all_proofs_verified: bool
    inclusion_proofs: Mapping[str, MerkleInclusionProof]

    def verify_episode_inclusion(self, episode: NeonEpisodeRecord) -> bool:
        proof = self.inclusion_proofs.get(episode.episode_id)
        if proof is None:
            return False
        leaf_bytes = jcs_canonicalize(episode.to_snapshot_fact())
        return verify_rfc6962_inclusion_proof(
            leaf_bytes,
            proof,
            self.merkle_root_sha256,
            expected_tree_size=self.episode_count,
        )


@dataclass(frozen=True)
class NeonInvariantAuditReport:
    """Integrity and 2D bi-temporal exclusion audit result for a branch."""

    branch_id: str
    all_passed: bool
    episode_count: int
    active_count: int
    tombstone_count: int
    violations: Tuple[str, ...]


class NeonBitemporalAdapter:
    """PostgreSQL 17 / Neon Serverless pgvector 2D bi-temporal memory adapter.

    Executes real SQL transactions on either:
    - Live Neon Serverless PostgreSQL / PostgreSQL 17 via optional `psycopg` v3
      (with `-pooler.` `prepare_threshold=None` and TLS enforcement), or
    - An embedded wire-compatible SQLite transaction engine when `dsn_or_config=None`.
    """

    def __init__(
        self,
        dsn_or_config: Optional[Union[str, NeonConnectionConfig]] = None,
        *,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        connection: Optional[Any] = None,
        auto_apply_schema: bool = True,
        sqlite_path: str = ":memory:",
    ) -> None:
        self._embedding_dim = _require_nonneg_int(embedding_dim, "embedding_dim")
        if self._embedding_dim == 0:
            raise ValueError("embedding_dim must be >= 1.")

        self._config: Optional[NeonConnectionConfig] = None
        self._owns_connection = False
        self._seq_counter = 0
        self._seq_synced = False
        self._row_seq_no = 0
        self._branch_seq = 0
        self._branch_seq_synced = False
        self._closed = False

        if dsn_or_config is not None:
            if isinstance(dsn_or_config, NeonConnectionConfig):
                self._config = dsn_or_config
            elif isinstance(dsn_or_config, str):
                if dsn_or_config.startswith("sqlite://") or dsn_or_config == ":memory:":
                    sqlite_path = ":memory:" if dsn_or_config == ":memory:" else dsn_or_config[len("sqlite://") :]
                else:
                    self._config = NeonConnectionConfig.from_dsn(dsn_or_config)
            else:
                raise TypeError("dsn_or_config must be None, a DSN string, or a NeonConnectionConfig.")

        if connection is not None:
            self._conn = connection
            self._dialect = "sqlite" if isinstance(connection, sqlite3.Connection) else "postgres"
        elif self._config is not None:
            try:
                psycopg_mod = importlib.import_module("psycopg")
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "Live PostgreSQL/Neon DSN supplied, but 'psycopg' is not installed. "
                    "Install optional support via: pip install \"temporal-gaba-memory[neon]\""
                ) from exc
            self._conn = psycopg_mod.connect(**self._config.to_psycopg_kwargs())
            self._owns_connection = True
            self._dialect = "postgres"
        else:
            self._conn = sqlite3.connect(sqlite_path, isolation_level=None)
            self._owns_connection = True
            self._dialect = "sqlite"

        if auto_apply_schema:
            self.apply_schema()

    @property
    def config(self) -> Optional[NeonConnectionConfig]:
        return self._config

    @property
    def dialect(self) -> str:
        return self._dialect

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def close(self) -> None:
        if not self._closed and self._owns_connection and self._conn is not None:
            self._conn.close()
        self._closed = True

    def __enter__(self) -> "NeonBitemporalAdapter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ph(self) -> str:
        return "?" if self._dialect == "sqlite" else "%s"

    @contextmanager
    def _tx(self) -> Iterator[Any]:
        if self._closed:
            raise RuntimeError("NeonBitemporalAdapter connection is closed.")
        if self._dialect == "sqlite":
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
            except Exception:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()
            finally:
                cur.close()
        else:
            if hasattr(self._conn, "transaction"):
                with self._conn.transaction():
                    with self._conn.cursor() as cur:
                        yield cur
            else:
                cur = self._conn.cursor()
                try:
                    yield cur
                except Exception:
                    self._conn.rollback()
                    raise
                else:
                    self._conn.commit()
                finally:
                    cur.close()

    def apply_schema(self) -> None:
        """Idempotently apply the bi-temporal schema on SQLite or PostgreSQL/Neon."""
        if self._dialect == "sqlite":
            self._conn.executescript(_SQLITE_COMPAT_SCHEMA_SQL)
            return
        ddl = load_neon_schema_sql()
        if self._embedding_dim != DEFAULT_EMBEDDING_DIM:
            ddl = ddl.replace(f"vector({DEFAULT_EMBEDDING_DIM})", f"vector({self._embedding_dim})")
        with self._tx() as cur:
            cur.execute(ddl)

    def _ensure_branch_exists(self, cur: Any, branch_id: str) -> None:
        ph = self._ph()
        cur.execute(f"SELECT branch_id FROM branches_bitemporal WHERE branch_id = {ph}", (branch_id,))
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"Unknown branch_id {branch_id!r}; fork or register branch first.")

    def _sync_seq_counter(self, cur: Any) -> None:
        if self._seq_synced:
            return
        cur.execute("SELECT episode_id FROM episodes_bitemporal WHERE episode_id LIKE 'ep_%'")
        max_id = self._seq_counter
        for row in cur.fetchall():
            if not row:
                continue
            m = _AUTO_EP_RE.match(str(row[0]))
            if m:
                val = int(m.group(1))
                if val > max_id:
                    max_id = val
        self._seq_counter = max_id
        self._seq_synced = True

    def _next_episode_id(self, cur: Any, requested: Optional[str]) -> str:
        if requested is not None:
            return _require_nonempty_str(requested, "episode_id")
        self._sync_seq_counter(cur)
        self._seq_counter += 1
        return f"ep_{self._seq_counter:06d}"

    def _row_to_episode(self, row: Sequence[Any]) -> NeonEpisodeRecord:
        payload_raw = row[10]
        payload_obj = json.loads(payload_raw) if isinstance(payload_raw, str) else (payload_raw or {})
        emb = _parse_embedding_value(row[11])
        return NeonEpisodeRecord(
            episode_id=str(row[0]),
            branch_id=str(row[1]),
            subject_key=str(row[2]),
            valid_from=int(row[3]),
            valid_until=None if row[4] is None else int(row[4]),
            tx_from=int(row[5]),
            tx_until=None if row[6] is None else int(row[6]),
            superseded_by=row[7],
            revision_parent_id=row[8],
            source_agent=str(row[9]),
            payload=payload_obj,
            embedding=emb,
            secrecy_mask=int(row[12]),
            integrity_level=int(row[13]),
            jcs_sha256=str(row[14]),
        )

    def _insert_episode_row(self, cur: Any, ep: NeonEpisodeRecord) -> None:
        ph = self._ph()
        payload_str = json.dumps(_thaw_json_value(ep.payload), sort_keys=True, separators=(",", ":"))
        if self._dialect == "sqlite":
            self._row_seq_no += 1
            emb_val = json.dumps(list(ep.embedding)) if ep.embedding else None
            cur.execute(
                f"""
                INSERT INTO episodes_bitemporal (
                    episode_id, branch_id, subject_key, valid_from, valid_until,
                    tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                    payload_json, embedding_json, secrecy_mask, integrity_level, jcs_sha256, seq_no
                ) VALUES ({', '.join([ph] * 16)})
                """,
                (
                    ep.episode_id,
                    ep.branch_id,
                    ep.subject_key,
                    ep.valid_from,
                    ep.valid_until,
                    ep.tx_from,
                    ep.tx_until,
                    ep.superseded_by,
                    ep.revision_parent_id,
                    ep.source_agent,
                    payload_str,
                    emb_val,
                    ep.secrecy_mask,
                    ep.integrity_level,
                    ep.jcs_sha256,
                    self._row_seq_no,
                ),
            )
        else:
            emb_val = _format_pgvector_literal(ep.embedding) if ep.embedding else None
            cur.execute(
                f"""
                INSERT INTO episodes_bitemporal (
                    episode_id, branch_id, subject_key, valid_from, valid_until,
                    tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                    payload, embedding, secrecy_mask, integrity_level, jcs_sha256
                ) VALUES (
                    {ph}, {ph}, {ph}, {ph}, {ph},
                    {ph}, {ph}, {ph}, {ph}, {ph},
                    {ph}::jsonb, {ph}::vector, {ph}, {ph}, {ph}
                )
                """,
                (
                    ep.episode_id,
                    ep.branch_id,
                    ep.subject_key,
                    ep.valid_from,
                    ep.valid_until,
                    ep.tx_from,
                    ep.tx_until,
                    ep.superseded_by,
                    ep.revision_parent_id,
                    ep.source_agent,
                    payload_str,
                    emb_val,
                    ep.secrecy_mask,
                    ep.integrity_level,
                    ep.jcs_sha256,
                ),
            )

    def _select_active_for_subject(self, cur: Any, branch_id: str, subject_key: str) -> List[NeonEpisodeRecord]:
        ph = self._ph()
        payload_col = "payload_json" if self._dialect == "sqlite" else "payload"
        emb_col = "embedding_json" if self._dialect == "sqlite" else "embedding"
        cur.execute(
            f"""
            SELECT episode_id, branch_id, subject_key, valid_from, valid_until,
                   tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                   {payload_col}, {emb_col}, secrecy_mask, integrity_level, jcs_sha256
            FROM episodes_bitemporal
            WHERE branch_id = {ph} AND subject_key = {ph} AND tx_until IS NULL
            ORDER BY valid_from ASC, episode_id ASC
            """,
            (branch_id, subject_key),
        )
        return [self._row_to_episode(r) for r in cur.fetchall()]

    def _make_episode(
        self,
        *,
        episode_id: str,
        branch_id: str,
        subject_key: str,
        valid_from: int,
        valid_until: Optional[int],
        tx_from: int,
        tx_until: Optional[int] = None,
        superseded_by: Optional[str] = None,
        revision_parent_id: Optional[str] = None,
        source_agent: str = "system",
        payload: Optional[Mapping[str, Any]] = None,
        embedding: Optional[Sequence[float]] = None,
        secrecy_mask: int = 0,
        integrity_level: int = 1,
    ) -> NeonEpisodeRecord:
        frozen_payload = _freeze_json_value(dict(payload) if payload is not None else {}, "payload")
        emb_tuple = _validate_embedding(embedding, self._embedding_dim, allow_none=True)
        fact = {
            "episode_id": episode_id,
            "subject_key": subject_key,
            "valid_from": valid_from,
            "valid_until": valid_until,
            "tx_from": tx_from,
            "revision_parent_id": revision_parent_id,
            "source_agent": source_agent,
            "payload": _thaw_json_value(frozen_payload),
            "embedding": list(emb_tuple),
            "secrecy_mask": secrecy_mask,
            "integrity_level": integrity_level,
        }
        digest = _compute_snapshot_jcs_sha256(fact)
        return NeonEpisodeRecord(
            episode_id=episode_id,
            branch_id=branch_id,
            subject_key=subject_key,
            valid_from=valid_from,
            valid_until=valid_until,
            tx_from=tx_from,
            tx_until=tx_until,
            superseded_by=superseded_by,
            revision_parent_id=revision_parent_id,
            source_agent=source_agent,
            payload=frozen_payload,
            embedding=emb_tuple,
            secrecy_mask=secrecy_mask,
            integrity_level=integrity_level,
            jcs_sha256=digest,
        )

    def insert_fact(
        self,
        subject_key: str,
        valid_from: int,
        valid_until: Optional[int] = None,
        *,
        tx_from: int,
        payload: Optional[Mapping[str, Any]] = None,
        embedding: Optional[Sequence[float]] = None,
        episode_id: Optional[str] = None,
        branch_id: str = "main",
        secrecy_mask: int = 0,
        integrity_level: int = 1,
        source_agent: str = "system",
    ) -> NeonEpisodeRecord:
        """Insert a non-overlapping active episode into `episodes_bitemporal`."""
        _require_nonempty_str(subject_key, "subject_key")
        _require_nonempty_str(branch_id, "branch_id")
        _require_nonempty_str(source_agent, "source_agent")
        vf = _require_int_nonbool(valid_from, "valid_from")
        vu = None if valid_until is None else _require_int_nonbool(valid_until, "valid_until")
        if vu is not None and vu <= vf:
            raise ValueError(f"valid_until ({vu}) must exceed valid_from ({vf}).")
        tf = _require_int_nonbool(tx_from, "tx_from")
        sec = _require_nonneg_int(secrecy_mask, "secrecy_mask")
        integ = _require_nonneg_int(integrity_level, "integrity_level")
        if episode_id is not None:
            _require_nonempty_str(episode_id, "episode_id")

        with self._tx() as cur:
            self._ensure_branch_exists(cur, branch_id)
            ep_id = self._next_episode_id(cur, episode_id)
            ep = self._make_episode(
                episode_id=ep_id,
                branch_id=branch_id,
                subject_key=subject_key,
                valid_from=vf,
                valid_until=vu,
                tx_from=tf,
                source_agent=source_agent,
                payload=payload,
                embedding=embedding,
                secrecy_mask=sec,
                integrity_level=integ,
            )
            active_rows = self._select_active_for_subject(cur, branch_id, subject_key)
            for old in active_rows:
                if _half_open_overlaps(old.valid_from, old.valid_until, vf, vu):
                    raise ValueError(
                        f"Active valid-time overlap on ({branch_id!r}, {subject_key!r}) with "
                        f"episode {old.episode_id!r}; use revise_split() instead."
                    )
            self._insert_episode_row(cur, ep)
        return ep

    def revise_split(
        self,
        subject_key: str,
        valid_from: int,
        valid_until: Optional[int] = None,
        *,
        tx_from: int,
        payload: Optional[Mapping[str, Any]] = None,
        embedding: Optional[Sequence[float]] = None,
        episode_id: Optional[str] = None,
        branch_id: str = "main",
        secrecy_mask: int = 0,
        integrity_level: int = 1,
        source_agent: str = "system",
    ) -> NeonRevisionReceipt:
        """Atomically close overlapping active intervals and emit split residuals + new head."""
        _require_nonempty_str(subject_key, "subject_key")
        _require_nonempty_str(branch_id, "branch_id")
        _require_nonempty_str(source_agent, "source_agent")
        vf = _require_int_nonbool(valid_from, "valid_from")
        vu = None if valid_until is None else _require_int_nonbool(valid_until, "valid_until")
        if vu is not None and vu <= vf:
            raise ValueError(f"valid_until ({vu}) must exceed valid_from ({vf}).")
        tf = _require_int_nonbool(tx_from, "tx_from")
        sec = _require_nonneg_int(secrecy_mask, "secrecy_mask")
        integ = _require_nonneg_int(integrity_level, "integrity_level")
        if episode_id is not None:
            _require_nonempty_str(episode_id, "episode_id")

        tentative_emb = _validate_embedding(embedding, self._embedding_dim, allow_none=True)
        tentative_payload = _freeze_json_value(dict(payload) if payload is not None else {}, "payload")

        ph = self._ph()
        with self._tx() as cur:
            self._ensure_branch_exists(cur, branch_id)
            head_id = self._next_episode_id(cur, episode_id)
            active_rows = self._select_active_for_subject(cur, branch_id, subject_key)
            overlapping = [r for r in active_rows if _half_open_overlaps(r.valid_from, r.valid_until, vf, vu)]

            for old in overlapping:
                if tf < old.tx_from:
                    raise ValueError(
                        f"Out-of-order tx_from ({tf}) precedes overlapping active episode "
                        f"{old.episode_id!r} tx_from ({old.tx_from})."
                    )

            closed_eps: List[NeonEpisodeRecord] = []
            residual_eps: List[NeonEpisodeRecord] = []
            for old in overlapping:
                cur.execute(
                    f"""
                    UPDATE episodes_bitemporal
                    SET tx_until = {ph}, superseded_by = {ph}
                    WHERE branch_id = {ph} AND episode_id = {ph} AND tx_until IS NULL
                    """,
                    (tf, head_id, branch_id, old.episode_id),
                )
                closed_eps.append(
                    NeonEpisodeRecord(
                        episode_id=old.episode_id,
                        branch_id=old.branch_id,
                        subject_key=old.subject_key,
                        valid_from=old.valid_from,
                        valid_until=old.valid_until,
                        tx_from=old.tx_from,
                        tx_until=tf,
                        superseded_by=head_id,
                        revision_parent_id=old.revision_parent_id,
                        source_agent=old.source_agent,
                        payload=old.payload,
                        embedding=old.embedding,
                        secrecy_mask=old.secrecy_mask,
                        integrity_level=old.integrity_level,
                        jcs_sha256=old.jcs_sha256,
                    )
                )

                if old.valid_from < vf:
                    left_id = f"{head_id}_resL_{len(residual_eps)}"
                    left_ep = self._make_episode(
                        episode_id=left_id,
                        branch_id=branch_id,
                        subject_key=subject_key,
                        valid_from=old.valid_from,
                        valid_until=vf,
                        tx_from=tf,
                        revision_parent_id=old.episode_id,
                        source_agent=old.source_agent,
                        payload=old.payload,
                        embedding=old.embedding if old.embedding else None,
                        secrecy_mask=old.secrecy_mask,
                        integrity_level=old.integrity_level,
                    )
                    residual_eps.append(left_ep)
                    self._insert_episode_row(cur, left_ep)

                if vu is not None and (old.valid_until is None or vu < old.valid_until):
                    right_id = f"{head_id}_resR_{len(residual_eps)}"
                    right_ep = self._make_episode(
                        episode_id=right_id,
                        branch_id=branch_id,
                        subject_key=subject_key,
                        valid_from=vu,
                        valid_until=old.valid_until,
                        tx_from=tf,
                        revision_parent_id=old.episode_id,
                        source_agent=old.source_agent,
                        payload=old.payload,
                        embedding=old.embedding if old.embedding else None,
                        secrecy_mask=old.secrecy_mask,
                        integrity_level=old.integrity_level,
                    )
                    residual_eps.append(right_ep)
                    self._insert_episode_row(cur, right_ep)

            parent_id = closed_eps[0].episode_id if closed_eps else None
            head_ep = self._make_episode(
                episode_id=head_id,
                branch_id=branch_id,
                subject_key=subject_key,
                valid_from=vf,
                valid_until=vu,
                tx_from=tf,
                revision_parent_id=parent_id,
                source_agent=source_agent,
                payload=tentative_payload,
                embedding=tentative_emb if tentative_emb else None,
                secrecy_mask=sec,
                integrity_level=integ,
            )
            self._insert_episode_row(cur, head_ep)

        closed_ids = tuple(e.episode_id for e in closed_eps)
        residual_ids = tuple(e.episode_id for e in residual_eps)
        receipt_sha = _compute_snapshot_jcs_sha256(
            {
                "branch_id": branch_id,
                "tx_timestamp": tf,
                "subject_key": subject_key,
                "inserted_head_id": head_id,
                "closed_episode_ids": list(closed_ids),
                "residual_episode_ids": list(residual_ids),
            }
        )
        return NeonRevisionReceipt(
            branch_id=branch_id,
            tx_timestamp=tf,
            subject_key=subject_key,
            inserted_head_id=head_id,
            closed_episode_ids=closed_ids,
            residual_episode_ids=residual_ids,
            head_episode=head_ep,
            closed_episodes=tuple(closed_eps),
            residual_episodes=tuple(residual_eps),
            receipt_sha256=receipt_sha,
        )

    def retract_split(
        self,
        subject_key: str,
        valid_from: int,
        valid_until: Optional[int] = None,
        *,
        tx_from: int,
        branch_id: str = "main",
    ) -> NeonRevisionReceipt:
        """Atomically contract active knowledge over `[valid_from, valid_until)` at `tx_from`."""
        _require_nonempty_str(subject_key, "subject_key")
        _require_nonempty_str(branch_id, "branch_id")
        vf = _require_int_nonbool(valid_from, "valid_from")
        vu = None if valid_until is None else _require_int_nonbool(valid_until, "valid_until")
        if vu is not None and vu <= vf:
            raise ValueError(f"valid_until ({vu}) must exceed valid_from ({vf}).")
        tf = _require_int_nonbool(tx_from, "tx_from")

        ph = self._ph()
        with self._tx() as cur:
            self._ensure_branch_exists(cur, branch_id)
            sentinel_id = self._next_episode_id(cur, None) + "_retract"
            active_rows = self._select_active_for_subject(cur, branch_id, subject_key)
            overlapping = [r for r in active_rows if _half_open_overlaps(r.valid_from, r.valid_until, vf, vu)]

            for old in overlapping:
                if tf < old.tx_from:
                    raise ValueError(
                        f"Out-of-order tx_from ({tf}) precedes overlapping active episode "
                        f"{old.episode_id!r} tx_from ({old.tx_from})."
                    )

            closed_eps: List[NeonEpisodeRecord] = []
            residual_eps: List[NeonEpisodeRecord] = []
            for old in overlapping:
                cur.execute(
                    f"""
                    UPDATE episodes_bitemporal
                    SET tx_until = {ph}, superseded_by = {ph}
                    WHERE branch_id = {ph} AND episode_id = {ph} AND tx_until IS NULL
                    """,
                    (tf, sentinel_id, branch_id, old.episode_id),
                )
                closed_eps.append(
                    NeonEpisodeRecord(
                        episode_id=old.episode_id,
                        branch_id=old.branch_id,
                        subject_key=old.subject_key,
                        valid_from=old.valid_from,
                        valid_until=old.valid_until,
                        tx_from=old.tx_from,
                        tx_until=tf,
                        superseded_by=sentinel_id,
                        revision_parent_id=old.revision_parent_id,
                        source_agent=old.source_agent,
                        payload=old.payload,
                        embedding=old.embedding,
                        secrecy_mask=old.secrecy_mask,
                        integrity_level=old.integrity_level,
                        jcs_sha256=old.jcs_sha256,
                    )
                )

                if old.valid_from < vf:
                    left_id = f"{sentinel_id}_resL_{len(residual_eps)}"
                    left_ep = self._make_episode(
                        episode_id=left_id,
                        branch_id=branch_id,
                        subject_key=subject_key,
                        valid_from=old.valid_from,
                        valid_until=vf,
                        tx_from=tf,
                        revision_parent_id=old.episode_id,
                        source_agent=old.source_agent,
                        payload=old.payload,
                        embedding=old.embedding if old.embedding else None,
                        secrecy_mask=old.secrecy_mask,
                        integrity_level=old.integrity_level,
                    )
                    residual_eps.append(left_ep)
                    self._insert_episode_row(cur, left_ep)

                if vu is not None and (old.valid_until is None or vu < old.valid_until):
                    right_id = f"{sentinel_id}_resR_{len(residual_eps)}"
                    right_ep = self._make_episode(
                        episode_id=right_id,
                        branch_id=branch_id,
                        subject_key=subject_key,
                        valid_from=vu,
                        valid_until=old.valid_until,
                        tx_from=tf,
                        revision_parent_id=old.episode_id,
                        source_agent=old.source_agent,
                        payload=old.payload,
                        embedding=old.embedding if old.embedding else None,
                        secrecy_mask=old.secrecy_mask,
                        integrity_level=old.integrity_level,
                    )
                    residual_eps.append(right_ep)
                    self._insert_episode_row(cur, right_ep)

        closed_ids = tuple(e.episode_id for e in closed_eps)
        residual_ids = tuple(e.episode_id for e in residual_eps)
        receipt_sha = _compute_snapshot_jcs_sha256(
            {
                "branch_id": branch_id,
                "tx_timestamp": tf,
                "subject_key": subject_key,
                "inserted_head_id": None,
                "closed_episode_ids": list(closed_ids),
                "residual_episode_ids": list(residual_ids),
            }
        )
        return NeonRevisionReceipt(
            branch_id=branch_id,
            tx_timestamp=tf,
            subject_key=subject_key,
            inserted_head_id=None,
            closed_episode_ids=closed_ids,
            residual_episode_ids=residual_ids,
            head_episode=None,
            closed_episodes=tuple(closed_eps),
            residual_episodes=tuple(residual_eps),
            receipt_sha256=receipt_sha,
        )

    def query_as_of(
        self,
        valid_at: int,
        tx_at: int,
        *,
        subject_key: Optional[str] = None,
        branch_id: str = "main",
        max_secrecy_mask: Optional[int] = None,
        min_integrity_level: int = 0,
    ) -> List[NeonEpisodeRecord]:
        """2D SQL:2011 point-in-time query over `[valid_from, valid_until) x [tx_from, tx_until)`."""
        _require_nonempty_str(branch_id, "branch_id")
        v_at = _require_int_nonbool(valid_at, "valid_at")
        t_at = _require_int_nonbool(tx_at, "tx_at")
        min_int = _require_nonneg_int(min_integrity_level, "min_integrity_level")
        max_sec = 2147483647 if max_secrecy_mask is None else _require_nonneg_int(max_secrecy_mask, "max_secrecy_mask")
        if subject_key is not None:
            _require_nonempty_str(subject_key, "subject_key")

        ph = self._ph()
        payload_col = "payload_json" if self._dialect == "sqlite" else "payload"
        emb_col = "embedding_json" if self._dialect == "sqlite" else "embedding"

        clauses = [
            f"branch_id = {ph}",
            f"valid_from <= {ph}",
            f"(valid_until IS NULL OR {ph} < valid_until)",
            f"tx_from <= {ph}",
            f"(tx_until IS NULL OR {ph} < tx_until)",
            f"secrecy_mask <= {ph}",
            f"integrity_level >= {ph}",
        ]
        params: List[Any] = [branch_id, v_at, v_at, t_at, t_at, max_sec, min_int]
        if subject_key is not None:
            clauses.append(f"subject_key = {ph}")
            params.append(subject_key)

        sql = (
            f"SELECT episode_id, branch_id, subject_key, valid_from, valid_until, "
            f"tx_from, tx_until, superseded_by, revision_parent_id, source_agent, "
            f"{payload_col}, {emb_col}, secrecy_mask, integrity_level, jcs_sha256 "
            f"FROM episodes_bitemporal WHERE {' AND '.join(clauses)} "
            f"ORDER BY tx_from ASC, valid_from ASC, episode_id ASC"
        )
        with self._tx() as cur:
            self._ensure_branch_exists(cur, branch_id)
            cur.execute(sql, tuple(params))
            return [self._row_to_episode(r) for r in cur.fetchall()]

    def fork_branch(
        self,
        parent_branch: str,
        child_branch: str,
        *,
        as_of_tx: Optional[int] = None,
        neon_branch_name: Optional[str] = None,
    ) -> NeonBranchRecord:
        """Create an isolated copy-on-write branch snapshot of `parent_branch` at `as_of_tx`."""
        _require_nonempty_str(parent_branch, "parent_branch")
        _require_nonempty_str(child_branch, "child_branch")
        if child_branch == parent_branch:
            raise ValueError("child_branch must differ from parent_branch.")
        if neon_branch_name is not None:
            _require_nonempty_str(neon_branch_name, "neon_branch_name")

        ph = self._ph()
        payload_col = "payload_json" if self._dialect == "sqlite" else "payload"
        emb_col = "embedding_json" if self._dialect == "sqlite" else "embedding"

        with self._tx() as cur:
            self._ensure_branch_exists(cur, parent_branch)
            cur.execute(f"SELECT branch_id FROM branches_bitemporal WHERE branch_id = {ph}", (child_branch,))
            if cur.fetchone() is not None:
                raise ValueError(f"Branch {child_branch!r} already exists.")

            if as_of_tx is None:
                cur.execute(
                    f"""
                    SELECT COALESCE(
                        MAX(CASE WHEN tx_until IS NOT NULL AND tx_until > tx_from THEN tx_until ELSE tx_from END),
                        0
                    )
                    FROM episodes_bitemporal
                    WHERE branch_id = {ph}
                    """,
                    (parent_branch,),
                )
                row_tx = cur.fetchone()
                fork_tx = int(row_tx[0]) if row_tx is not None and row_tx[0] is not None else 0
            else:
                fork_tx = _require_int_nonbool(as_of_tx, "as_of_tx")

            if self._dialect == "sqlite" and not self._branch_seq_synced:
                cur.execute("SELECT COALESCE(MAX(created_seq), 0) FROM branches_bitemporal")
                b_row = cur.fetchone()
                self._branch_seq = max(self._branch_seq, int(b_row[0]) if b_row and b_row[0] is not None else 0)
                self._branch_seq_synced = True
            self._branch_seq += 1
            eff_neon_name = neon_branch_name or child_branch
            if self._dialect == "sqlite":
                cur.execute(
                    f"""
                    INSERT INTO branches_bitemporal
                      (branch_id, parent_branch_id, fork_as_of_tx, neon_branch_name, created_seq)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
                    """,
                    (child_branch, parent_branch, fork_tx, eff_neon_name, self._branch_seq),
                )
            else:
                cur.execute(
                    f"""
                    INSERT INTO branches_bitemporal
                      (branch_id, parent_branch_id, fork_as_of_tx, neon_branch_name)
                    VALUES ({ph}, {ph}, {ph}, {ph})
                    """,
                    (child_branch, parent_branch, fork_tx, eff_neon_name),
                )

            cur.execute(
                f"""
                SELECT episode_id, branch_id, subject_key, valid_from, valid_until,
                       tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                       {payload_col}, {emb_col}, secrecy_mask, integrity_level, jcs_sha256
                FROM episodes_bitemporal
                WHERE branch_id = {ph} AND tx_from <= {ph}
                ORDER BY tx_from ASC, valid_from ASC, episode_id ASC
                """,
                (parent_branch, fork_tx),
            )
            parent_rows = [self._row_to_episode(r) for r in cur.fetchall()]
            for src in parent_rows:
                # Future closures after `fork_tx` had not occurred yet in the snapshot at `fork_tx`.
                was_closed_at_fork = src.tx_until is not None and src.tx_until <= fork_tx
                cloned = NeonEpisodeRecord(
                    episode_id=src.episode_id,
                    branch_id=child_branch,
                    subject_key=src.subject_key,
                    valid_from=src.valid_from,
                    valid_until=src.valid_until,
                    tx_from=src.tx_from,
                    tx_until=src.tx_until if was_closed_at_fork else None,
                    superseded_by=src.superseded_by if was_closed_at_fork else None,
                    revision_parent_id=src.revision_parent_id,
                    source_agent=src.source_agent,
                    payload=src.payload,
                    embedding=src.embedding,
                    secrecy_mask=src.secrecy_mask,
                    integrity_level=src.integrity_level,
                    jcs_sha256=src.jcs_sha256,
                )
                self._insert_episode_row(cur, cloned)

        return NeonBranchRecord(
            branch_id=child_branch,
            parent_branch_id=parent_branch,
            fork_as_of_tx=fork_tx,
            neon_branch_name=eff_neon_name,
        )

    def list_branches(self) -> List[NeonBranchRecord]:
        with self._tx() as cur:
            cur.execute(
                "SELECT branch_id, parent_branch_id, fork_as_of_tx, neon_branch_name "
                "FROM branches_bitemporal ORDER BY branch_id ASC"
            )
            return [
                NeonBranchRecord(
                    branch_id=str(r[0]),
                    parent_branch_id=r[1],
                    fork_as_of_tx=None if r[2] is None else int(r[2]),
                    neon_branch_name=r[3],
                )
                for r in cur.fetchall()
            ]

    def retrieve_topk_crowding_safe(
        self,
        query_embedding: Sequence[float],
        *,
        valid_at: Optional[int] = None,
        tx_at: Optional[int] = None,
        branch_id: str = "main",
        top_k: int = 5,
        confidence_z: float = 3.0,
        max_secrecy_mask: Optional[int] = None,
        min_integrity_level: int = 0,
    ) -> NeonRetrievalReport:
        """Crowding-safe cosine Top-K retrieval with Binomial-KL over-fetching.

        When `tx_at is None`, targets active heads (`tx_until IS NULL`) matching the
        partial HNSW index predicate `WHERE tx_until IS NULL`. When `tx_at` is
        provided, performs 2D bi-temporal point-in-time retrieval with exact KL
        tombstone-density over-fetching.
        """
        _require_nonempty_str(branch_id, "branch_id")
        k_req = _require_nonneg_int(top_k, "top_k")
        if k_req == 0:
            raise ValueError("top_k must be >= 1.")
        z_val = _require_finite_float_nonbool(confidence_z, "confidence_z")
        if z_val < 0.0:
            raise ValueError(f"confidence_z must be >= 0 (got {z_val}).")
        v_at = None if valid_at is None else _require_int_nonbool(valid_at, "valid_at")
        t_at = None if tx_at is None else _require_int_nonbool(tx_at, "tx_at")
        min_int = _require_nonneg_int(min_integrity_level, "min_integrity_level")
        max_sec = 2147483647 if max_secrecy_mask is None else _require_nonneg_int(max_secrecy_mask, "max_secrecy_mask")

        q_vec = _validate_embedding(query_embedding, self._embedding_dim, allow_none=False, name="query_embedding")
        q_norm_sq = sum(x * x for x in q_vec)
        if not math.isfinite(q_norm_sq) or q_norm_sq <= 0.0:
            raise ValueError("query_embedding must have strictly positive L2 norm (non-zero vector).")
        q_norm = vec_normalize(q_vec)

        ph = self._ph()
        payload_col = "payload_json" if self._dialect == "sqlite" else "payload"
        emb_col = "embedding_json" if self._dialect == "sqlite" else "embedding"

        with self._tx() as cur:
            self._ensure_branch_exists(cur, branch_id)
            scored: List[NeonScoredCandidate] = []
            eligible_count = 0

            if self._dialect == "postgres" and t_at is None and v_at is None:
                cur.execute(
                    f"""
                    SELECT
                        COUNT(*),
                        COALESCE(SUM(CASE WHEN tx_until IS NOT NULL THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN tx_until IS NULL AND secrecy_mask <= {ph} AND integrity_level >= {ph} THEN 1 ELSE 0 END), 0)
                    FROM episodes_bitemporal
                    WHERE branch_id = {ph} AND embedding IS NOT NULL
                    """,
                    (max_sec, min_int, branch_id),
                )
                agg = cur.fetchone()
                total_with_emb = int(agg[0] or 0) if agg is not None else 0
                tombstone_count = int(agg[1] or 0) if agg is not None else 0
                eligible_count = int(agg[2] or 0) if agg is not None else 0

                rho = float(tombstone_count) / float(total_with_emb) if total_with_emb > 0 else 0.0
                rho_clamped = min(rho, 1.0 - 1e-9) if total_with_emb > 0 else 0.0
                k_eff = (
                    compute_safe_overfetch_k(k_req, rho_clamped, confidence_z=z_val, max_corpus_size=max(1, total_with_emb))
                    if total_with_emb > 0
                    else k_req
                )
                kl_bound = (
                    binomial_kl_tail_bound(k_eff, min(k_req, eligible_count), max(1e-9, 1.0 - rho_clamped))
                    if eligible_count > 0 and k_req > 0
                    else 0.0
                )
                avg_chain = int(round(tombstone_count / max(1, eligible_count))) if eligible_count > 0 else tombstone_count
                unfiltered_recall = theoretical_unfiltered_recall_at_k(k_req, avg_chain)

                cur.execute(
                    f"""
                    SELECT episode_id, branch_id, subject_key, valid_from, valid_until,
                           tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                           payload, embedding, secrecy_mask, integrity_level, jcs_sha256,
                           (embedding <=> {ph}::vector)::DOUBLE PRECISION AS cosine_distance
                    FROM episodes_bitemporal
                    WHERE tx_until IS NULL
                      AND embedding IS NOT NULL
                      AND branch_id = {ph}
                      AND secrecy_mask <= {ph}
                      AND integrity_level >= {ph}
                    ORDER BY embedding <=> {ph}::vector ASC, episode_id ASC
                    LIMIT {ph}
                    """,
                    (
                        _format_pgvector_literal(q_vec),
                        branch_id,
                        max_sec,
                        min_int,
                        _format_pgvector_literal(q_vec),
                        k_eff,
                    ),
                )
                for row in cur.fetchall():
                    ep = self._row_to_episode(row[:15])
                    dist = float(row[15])
                    sim = 1.0 - dist
                    scored.append(NeonScoredCandidate(episode=ep, cosine_similarity=sim, cosine_distance=dist))
            else:
                cur.execute(
                    f"""
                    SELECT episode_id, branch_id, subject_key, valid_from, valid_until,
                           tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                           {payload_col}, {emb_col}, secrecy_mask, integrity_level, jcs_sha256
                    FROM episodes_bitemporal
                    WHERE branch_id = {ph}
                    ORDER BY tx_from ASC, valid_from ASC, episode_id ASC
                    """,
                    (branch_id,),
                )
                all_rows = [self._row_to_episode(r) for r in cur.fetchall()]

                eligible_pool: List[NeonEpisodeRecord] = []
                tombstone_count = 0
                total_with_emb = 0
                for ep in all_rows:
                    if not ep.embedding:
                        continue
                    if t_at is not None and ep.tx_from > t_at:
                        continue
                    total_with_emb += 1
                    tx_active = ep.is_active if t_at is None else ep.contains_tx(t_at)
                    if not tx_active:
                        tombstone_count += 1
                        continue
                    if v_at is not None and not ep.contains_valid(v_at):
                        continue
                    if ep.secrecy_mask > max_sec or ep.integrity_level < min_int:
                        continue
                    eligible_pool.append(ep)

                eligible_count = len(eligible_pool)
                rho = float(tombstone_count) / float(total_with_emb) if total_with_emb > 0 else 0.0
                rho_clamped = min(rho, 1.0 - 1e-9) if total_with_emb > 0 else 0.0
                k_eff = (
                    compute_safe_overfetch_k(k_req, rho_clamped, confidence_z=z_val, max_corpus_size=max(1, total_with_emb))
                    if total_with_emb > 0
                    else k_req
                )
                kl_bound = (
                    binomial_kl_tail_bound(k_eff, min(k_req, eligible_count), max(1e-9, 1.0 - rho_clamped))
                    if eligible_count > 0 and k_req > 0
                    else 0.0
                )
                avg_chain = int(round(tombstone_count / max(1, eligible_count))) if eligible_count > 0 else tombstone_count
                unfiltered_recall = theoretical_unfiltered_recall_at_k(k_req, avg_chain)

                for ep in eligible_pool:
                    sim = vec_dot(q_norm, vec_normalize(ep.embedding))
                    dist = max(0.0, 1.0 - sim)
                    scored.append(NeonScoredCandidate(episode=ep, cosine_similarity=sim, cosine_distance=dist))
                scored.sort(key=lambda item: (-item.cosine_similarity, item.episode.episode_id))

        selected = tuple(scored[:k_req])
        stale_traps = sum(1 for item in selected if not (item.episode.is_active if t_at is None else item.episode.contains_tx(t_at)))
        return NeonRetrievalReport(
            branch_id=branch_id,
            valid_at=v_at,
            tx_at=t_at,
            k_requested=k_req,
            k_effective_overfetch=k_eff,
            tombstone_ratio=rho,
            theoretical_unfiltered_recall=unfiltered_recall,
            kl_failure_bound=kl_bound,
            candidate_pool_size=eligible_count,
            stale_trap_count=stale_traps,
            selected=selected,
        )

    def build_merkle_snapshot_receipt(
        self,
        branch_id: str = "main",
        *,
        as_of_tx: Optional[int] = None,
        persist: bool = True,
    ) -> NeonMerkleSnapshotReceipt:
        """Build and verify an RFC 8785 JCS + RFC 6962 SHA-256 Merkle snapshot receipt."""
        _require_nonempty_str(branch_id, "branch_id")
        tx_limit = None if as_of_tx is None else _require_int_nonbool(as_of_tx, "as_of_tx")

        ph = self._ph()
        payload_col = "payload_json" if self._dialect == "sqlite" else "payload"
        emb_col = "embedding_json" if self._dialect == "sqlite" else "embedding"

        with self._tx() as cur:
            self._ensure_branch_exists(cur, branch_id)
            if tx_limit is None:
                cur.execute(
                    f"""
                    SELECT episode_id, branch_id, subject_key, valid_from, valid_until,
                           tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                           {payload_col}, {emb_col}, secrecy_mask, integrity_level, jcs_sha256
                    FROM episodes_bitemporal
                    WHERE branch_id = {ph}
                    ORDER BY episode_id ASC
                    """,
                    (branch_id,),
                )
            else:
                cur.execute(
                    f"""
                    SELECT episode_id, branch_id, subject_key, valid_from, valid_until,
                           tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                           {payload_col}, {emb_col}, secrecy_mask, integrity_level, jcs_sha256
                    FROM episodes_bitemporal
                    WHERE branch_id = {ph} AND tx_from <= {ph}
                    ORDER BY episode_id ASC
                    """,
                    (branch_id, tx_limit),
                )
            rows = [self._row_to_episode(r) for r in cur.fetchall()]

            leaves = [jcs_canonicalize(ep.to_snapshot_fact()) for ep in rows]
            root_hex = build_rfc6962_merkle_root(leaves)
            proofs: Dict[str, MerkleInclusionProof] = {}
            all_ok = True
            for idx, ep in enumerate(rows):
                pf = generate_rfc6962_inclusion_proof(idx, leaves)
                proofs[ep.episode_id] = pf
                if not verify_rfc6962_inclusion_proof(
                    leaves[idx], pf, root_hex, expected_tree_size=len(rows)
                ):
                    all_ok = False

            receipt_id = hashlib.sha256(
                f"{branch_id}:{tx_limit}:{len(rows)}:{root_hex}".encode("utf-8")
            ).hexdigest()[:24]
            receipt_id = f"rcpt_{receipt_id}"

            if persist:
                receipt_payload = json.dumps(
                    {
                        "receipt_id": receipt_id,
                        "branch_id": branch_id,
                        "as_of_tx": tx_limit,
                        "episode_count": len(rows),
                        "merkle_root_sha256": root_hex,
                        "proof_ids": sorted(proofs.keys()),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if self._dialect == "sqlite":
                    cur.execute(
                        f"""
                        INSERT OR REPLACE INTO merkle_receipts_bitemporal
                          (receipt_id, branch_id, as_of_tx, episode_count,
                           merkle_root_sha256, all_proofs_verified, receipt_json)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                        """,
                        (receipt_id, branch_id, tx_limit, len(rows), root_hex, 1 if all_ok else 0, receipt_payload),
                    )
                else:
                    cur.execute(
                        f"""
                        INSERT INTO merkle_receipts_bitemporal
                          (receipt_id, branch_id, as_of_tx, episode_count,
                           merkle_root_sha256, all_proofs_verified, receipt_json)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}::jsonb)
                        ON CONFLICT (receipt_id) DO UPDATE SET
                          merkle_root_sha256 = EXCLUDED.merkle_root_sha256,
                          all_proofs_verified = EXCLUDED.all_proofs_verified,
                          receipt_json = EXCLUDED.receipt_json
                        """,
                        (receipt_id, branch_id, tx_limit, len(rows), root_hex, all_ok, receipt_payload),
                    )

        return NeonMerkleSnapshotReceipt(
            receipt_id=receipt_id,
            branch_id=branch_id,
            as_of_tx=tx_limit,
            episode_count=len(rows),
            merkle_root_sha256=root_hex,
            all_proofs_verified=all_ok,
            inclusion_proofs=MappingProxyType(proofs),
        )

    def audit_branch_invariants(self, branch_id: str = "main") -> NeonInvariantAuditReport:
        """Audit bi-temporal exclusion, JCS digest integrity, and active-head uniqueness."""
        _require_nonempty_str(branch_id, "branch_id")
        ph = self._ph()
        payload_col = "payload_json" if self._dialect == "sqlite" else "payload"
        emb_col = "embedding_json" if self._dialect == "sqlite" else "embedding"

        with self._tx() as cur:
            self._ensure_branch_exists(cur, branch_id)
            cur.execute(
                f"""
                SELECT episode_id, branch_id, subject_key, valid_from, valid_until,
                       tx_from, tx_until, superseded_by, revision_parent_id, source_agent,
                       {payload_col}, {emb_col}, secrecy_mask, integrity_level, jcs_sha256
                FROM episodes_bitemporal
                WHERE branch_id = {ph}
                ORDER BY subject_key ASC, valid_from ASC, tx_from ASC, episode_id ASC
                """,
                (branch_id,),
            )
            rows = [self._row_to_episode(r) for r in cur.fetchall()]

        violations: List[str] = []
        active_by_subject: Dict[str, List[NeonEpisodeRecord]] = {}
        active_count = 0
        tombstone_count = 0

        for ep in rows:
            if not ep.verify_jcs_sha256():
                violations.append(f"jcs_sha256 mismatch on episode {ep.episode_id!r}")
            if ep.is_active:
                active_count += 1
                active_by_subject.setdefault(ep.subject_key, []).append(ep)
            else:
                tombstone_count += 1

        for subj, eps in active_by_subject.items():
            eps_sorted = sorted(eps, key=lambda e: (e.valid_from, e.episode_id))
            for idx in range(len(eps_sorted) - 1):
                a = eps_sorted[idx]
                b = eps_sorted[idx + 1]
                if _half_open_overlaps(a.valid_from, a.valid_until, b.valid_from, b.valid_until):
                    violations.append(
                        f"Active valid-time overlap on subject {subj!r}: {a.episode_id!r} and {b.episode_id!r}"
                    )

        return NeonInvariantAuditReport(
            branch_id=branch_id,
            all_passed=(len(violations) == 0),
            episode_count=len(rows),
            active_count=active_count,
            tombstone_count=tombstone_count,
            violations=tuple(violations),
        )
