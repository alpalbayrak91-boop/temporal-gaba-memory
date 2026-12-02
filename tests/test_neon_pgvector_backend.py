"""Unit & property tests for the Neon Serverless PostgreSQL (pgvector) bi-temporal backend."""
from __future__ import annotations

import pathlib
import random
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

import temporal_gaba_memory as tgm
from temporal_gaba_memory import (
    DEFAULT_EMBEDDING_DIM,
    NeonBitemporalAdapter,
    NeonConnectionConfig,
    NeonEpisodeRecord,
    load_neon_schema_sql,
)
from temporal_gaba_memory.neon_pgvector_backend import _EMBEDDED_POSTGRES_SCHEMA_SQL

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class _FakePgCursor:
    def __init__(self, executed: list[tuple[str, tuple[object, ...]]]) -> None:
        self._executed = executed
        self._rows: list[tuple[object, ...]] = []

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> None:
        self._executed.append((sql, params))
        if "SELECT branch_id FROM branches_bitemporal" in sql:
            self._rows = [("main",)]
        elif "WHERE branch_id =" in sql and "tx_until IS NULL" in sql:
            self._rows = []
        else:
            self._rows = []

    def fetchall(self) -> list[tuple[object, ...]]:
        return list(self._rows)

    def fetchone(self) -> tuple[object, ...] | None:
        return self._rows[0] if self._rows else None

    def __enter__(self) -> "_FakePgCursor":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _FakeTxContext:
    def __enter__(self) -> "_FakeTxContext":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _FakePgConnection:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[object, ...]]] = []
        self.closed = False

    def transaction(self) -> _FakeTxContext:
        return _FakeTxContext()

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self.executed)

    def close(self) -> None:
        self.closed = True


class TestNeonPgvectorBackend(unittest.TestCase):
    def test_01_direct_neon_dsn_defaults_tls_and_preserves_prepared_statements(self) -> None:
        cfg = NeonConnectionConfig.from_dsn(
            "postgresql://agent_rw:s3cr3t_pw@ep-autumn-pond-123456.us-east-2.aws.neon.tech/neondb"
        )
        self.assertEqual(cfg.host, "ep-autumn-pond-123456.us-east-2.aws.neon.tech")
        self.assertEqual(cfg.database, "neondb")
        self.assertEqual(cfg.port, 5432)
        self.assertEqual(cfg.sslmode, "require")
        self.assertFalse(cfg.pgbouncer_transaction_mode)
        self.assertEqual(cfg.prepare_threshold, 5)

    def test_02_pooled_neon_dsn_auto_detects_pgbouncer_and_enforces_prepare_threshold_none(self) -> None:
        cfg = NeonConnectionConfig.from_dsn(
            "postgresql://agent_rw:s3cr3t_pw@ep-autumn-pond-123456-pooler.us-east-2.aws.neon.tech/neondb"
        )
        self.assertTrue(cfg.pgbouncer_transaction_mode)
        self.assertIsNone(cfg.prepare_threshold)
        self.assertEqual(cfg.sslmode, "require")
        kwargs = cfg.to_psycopg_kwargs()
        self.assertIsNone(kwargs["prepare_threshold"])

    def test_03_pgbouncer_explicit_prepare_threshold_rejected_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            NeonConnectionConfig.from_dsn(
                "postgresql://u:pw@ep-x-pooler.eu-central-1.aws.neon.tech/db",
                prepare_threshold=5,
            )
        with self.assertRaises(ValueError):
            NeonConnectionConfig(
                host="ep-x-pooler.eu-central-1.aws.neon.tech",
                database="db",
                pgbouncer_transaction_mode=True,
                prepare_threshold=0,
            )

    def test_04_non_loopback_insecure_sslmode_rejected_fail_closed(self) -> None:
        for bad_mode in ("disable", "allow", "prefer"):
            with self.assertRaises(ValueError):
                NeonConnectionConfig.from_dsn(
                    f"postgresql://u:pw@ep-demo.us-east-2.aws.neon.tech/db?sslmode={bad_mode}"
                )

    def test_05_loopback_allows_local_sslmode_disable(self) -> None:
        cfg = NeonConnectionConfig.from_dsn("postgresql://postgres:localpw@127.0.0.1:5432/tgm?sslmode=disable")
        self.assertEqual(cfg.sslmode, "disable")
        self.assertEqual(cfg.host, "127.0.0.1")

    def test_06_credentials_redacted_in_repr_str_dict_and_errors(self) -> None:
        secret = "neon_top_secret_987654"
        cfg = NeonConnectionConfig.from_dsn(
            f"postgresql://svc_user:{secret}@ep-cool-pooler.us-east-2.aws.neon.tech/prod"
        )
        self.assertNotIn(secret, repr(cfg))
        self.assertNotIn(secret, str(cfg))
        self.assertNotIn(secret, cfg.redacted_dsn())
        self.assertNotIn(secret, str(cfg.to_dict()))
        self.assertIn("***", cfg.redacted_dsn())
        self.assertTrue(cfg.to_dict()["has_password"])
        self.assertIn(secret, cfg.to_psycopg_kwargs()["conninfo"])

    def test_07_invalid_dsn_scheme_port_host_timeout_rejected(self) -> None:
        for bad_dsn in (
            "",
            "mysql://u:p@host/db",
            "postgresql:///db_no_host",
            "postgresql://u:p@ep-host.neon.tech/",
            "postgresql://u:p@ep-host.neon.tech:99999/db",
        ):
            with self.assertRaises(ValueError):
                NeonConnectionConfig.from_dsn(bad_dsn)

        with self.assertRaises(TypeError):
            NeonConnectionConfig.from_dsn(
                "postgresql://u:p@127.0.0.1/db",
                connect_timeout=True,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            NeonConnectionConfig.from_dsn(
                "postgresql://u:p@127.0.0.1/db",
                connect_timeout=float("nan"),
            )

    def test_08_sql_schema_hygiene_and_pgvector_gist_partial_hnsw_clauses(self) -> None:
        sql_path = _REPO_ROOT / "sql" / "001_neon_bitemporal_pgvector.sql"
        self.assertTrue(sql_path.is_file())
        raw = sql_path.read_bytes()
        self.assertEqual(raw.count(36), 0)
        sql_text = load_neon_schema_sql()
        self.assertIn("CREATE EXTENSION IF NOT EXISTS vector;", sql_text)
        self.assertIn("CREATE EXTENSION IF NOT EXISTS btree_gist;", sql_text)
        self.assertIn("vector(384)", sql_text)
        self.assertIn("int8range(valid_from, valid_until, '[)')", sql_text)
        self.assertIn("EXCLUDE USING gist", sql_text)
        self.assertIn("USING hnsw (embedding vector_cosine_ops)", sql_text)
        self.assertIn("WHERE tx_until IS NULL", sql_text)
        self.assertIn("BEGIN ATOMIC", sql_text)

    def test_09_psycopg_driver_binding_passes_prepare_threshold_none_for_pooler(self) -> None:
        captured_kwargs: dict[str, object] = {}
        fake_conn = _FakePgConnection()

        def _fake_connect(**kwargs: object) -> _FakePgConnection:
            captured_kwargs.update(kwargs)
            return fake_conn

        fake_psycopg = types.ModuleType("psycopg")
        fake_psycopg.connect = _fake_connect  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"psycopg": fake_psycopg}):
            with NeonBitemporalAdapter(
                "postgresql://agent:pw@ep-test-pooler.us-east-2.aws.neon.tech/neondb",
                embedding_dim=3,
            ) as adapter:
                self.assertEqual(adapter.dialect, "postgres")
                self.assertIsNone(captured_kwargs["prepare_threshold"])
                self.assertIn("sslmode=require", str(captured_kwargs["conninfo"]))
                adapter.insert_fact(
                    "slot:pg",
                    0,
                    100,
                    tx_from=10,
                    payload={"ok": True},
                    embedding=[1.0, 0.0, 0.0],
                    episode_id="ep_pg_1",
                )
        self.assertTrue(fake_conn.closed)
        self.assertTrue(any("INSERT INTO episodes_bitemporal" in sql for sql, _ in fake_conn.executed))

    def test_10_missing_psycopg_raises_actionable_optional_extra_error(self) -> None:
        with mock.patch.dict(sys.modules, {"psycopg": None}):
            with self.assertRaises(RuntimeError) as ctx:
                NeonBitemporalAdapter("postgresql://agent:pw@ep-test.us-east-2.aws.neon.tech/neondb")
        self.assertIn("temporal-gaba-memory[neon]", str(ctx.exception))

    def test_11_rejects_bool_inputs_across_timestamps_masks_and_embeddings(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            with self.assertRaises(TypeError):
                db.insert_fact("s", True, 10, tx_from=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                db.insert_fact("s", 0, False, tx_from=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                db.insert_fact("s", 0, 10, tx_from=True)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                db.insert_fact("s", 0, 10, tx_from=1, secrecy_mask=True)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                db.insert_fact("s", 0, 10, tx_from=1, embedding=[1.0, True, 0.0])  # type: ignore[list-item]
            with self.assertRaises(TypeError):
                db.retrieve_topk_crowding_safe([1.0, 0.0, 0.0], top_k=True)  # type: ignore[arg-type]

    def test_12_rejects_nan_inf_and_dimension_mismatch_embeddings(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            for bad_vec in (
                [1.0, float("nan"), 0.0],
                [1.0, float("inf"), 0.0],
                [1.0, float("-inf"), 0.0],
                [1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ):
                with self.assertRaises(ValueError):
                    db.insert_fact("s", 0, 10, tx_from=1, embedding=bad_vec)
            with self.assertRaises(ValueError):
                db.retrieve_topk_crowding_safe([1.0, float("nan"), 0.0], top_k=2)

    def test_13_insert_fact_rejects_invalid_interval_and_active_overlap(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            with self.assertRaises(ValueError):
                db.insert_fact("s", 50, 50, tx_from=1)
            with self.assertRaises(ValueError):
                db.insert_fact("s", 60, 50, tx_from=1)
            db.insert_fact("s", 0, 50, tx_from=1, payload={"v": 1})
            with self.assertRaises(ValueError):
                db.insert_fact("s", 40, 80, tx_from=2, payload={"v": 2})
            # Non-overlapping adjacent half-open [50, 80) is allowed
            db.insert_fact("s", 50, 80, tx_from=2, payload={"v": 2})
            self.assertTrue(db.audit_branch_invariants("main").all_passed)

    def test_14_revise_split_full_replacement_zero_gap_continuity(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            r1 = db.revise_split("slot:a", 0, 100, tx_from=10, payload={"v": 1}, embedding=[1.0, 0.0, 0.0])
            r2 = db.revise_split("slot:a", 0, 100, tx_from=25, payload={"v": 2}, embedding=[0.9, 0.1, 0.0])
            self.assertEqual(r1.inserted_head_id, r2.closed_episode_ids[0])
            self.assertEqual(r2.closed_episodes[0].tx_until, 25)
            self.assertEqual(r2.closed_episodes[0].superseded_by, r2.inserted_head_id)
            self.assertEqual(r2.residual_episode_ids, ())
            self.assertEqual(db.query_as_of(50, 15, subject_key="slot:a")[0].payload["v"], 1)
            self.assertEqual(db.query_as_of(50, 25, subject_key="slot:a")[0].payload["v"], 2)

    def test_15_revise_split_three_way_allen_partition(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("rate:limit", 0, 100, tx_from=10, payload={"rps": 500})
            rcpt = db.revise_split("rate:limit", 30, 60, tx_from=20, payload={"rps": 120})
            self.assertEqual(len(rcpt.residual_episodes), 2)
            self.assertEqual(db.query_as_of(15, 25, subject_key="rate:limit")[0].payload["rps"], 500)
            self.assertEqual(db.query_as_of(30, 25, subject_key="rate:limit")[0].payload["rps"], 120)
            self.assertEqual(db.query_as_of(59, 25, subject_key="rate:limit")[0].payload["rps"], 120)
            self.assertEqual(db.query_as_of(60, 25, subject_key="rate:limit")[0].payload["rps"], 500)
            self.assertEqual(db.query_as_of(45, 15, subject_key="rate:limit")[0].payload["rps"], 500)
            self.assertTrue(db.audit_branch_invariants("main").all_passed)

    def test_16_revise_split_unbounded_valid_until_none(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("open:slot", 0, None, tx_from=5, payload={"mode": "baseline"})
            rcpt = db.revise_split("open:slot", 50, 80, tx_from=10, payload={"mode": "maintenance"})
            self.assertEqual(len(rcpt.residual_episodes), 2)
            self.assertEqual(db.query_as_of(10_000, 12, subject_key="open:slot")[0].payload["mode"], "baseline")
            self.assertEqual(db.query_as_of(65, 12, subject_key="open:slot")[0].payload["mode"], "maintenance")
            self.assertTrue(db.audit_branch_invariants("main").all_passed)

    def test_17_retract_split_agm_contraction_leaves_active_gap(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("cfg:tls", 0, 100, tx_from=10, payload={"cipher": "legacy"})
            rcpt = db.retract_split("cfg:tls", 40, 70, tx_from=20)
            self.assertIsNone(rcpt.inserted_head_id)
            self.assertEqual(len(rcpt.residual_episodes), 2)
            # Historical snapshot at tx=15 still sees legacy over [40, 70)
            self.assertEqual(db.query_as_of(55, 15, subject_key="cfg:tls")[0].payload["cipher"], "legacy")
            # At tx=25, [40, 70) is contracted (empty), while [0, 40) and [70, 100) persist
            self.assertEqual(db.query_as_of(55, 25, subject_key="cfg:tls"), [])
            self.assertEqual(db.query_as_of(20, 25, subject_key="cfg:tls")[0].payload["cipher"], "legacy")
            self.assertEqual(db.query_as_of(80, 25, subject_key="cfg:tls")[0].payload["cipher"], "legacy")
            self.assertTrue(db.audit_branch_invariants("main").all_passed)

    def test_18_query_as_of_zero_future_leakage_across_25_random_splits(self) -> None:
        rng = random.Random(20261202)
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            for s in range(4):
                db.revise_split(f"k:{s}", 0, 100, tx_from=s + 1, payload={"gen": 0})
            checkpoints: list[tuple[int, int, str, int]] = []
            for step in range(25):
                tx = 10 + step * 3
                slot = f"k:{step % 4}"
                lo = rng.randint(0, 70)
                hi = lo + rng.randint(10, 25)
                probe_v = lo + 2
                before = db.query_as_of(probe_v, tx - 1, subject_key=slot)
                checkpoints.append((probe_v, tx - 1, slot, before[0].payload["gen"]))
                db.revise_split(slot, lo, hi, tx_from=tx, payload={"gen": step + 1})
            for probe_v, prev_tx, slot, expected_gen in checkpoints:
                res = db.query_as_of(probe_v, prev_tx, subject_key=slot)
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0].payload["gen"], expected_gen)
            self.assertTrue(db.audit_branch_invariants("main").all_passed)

    def test_19_out_of_order_tx_from_rejected_atomically(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("s:ord", 0, 50, tx_from=100, payload={"v": 1})
            with self.assertRaises(ValueError):
                db.revise_split("s:ord", 0, 50, tx_from=90, payload={"v": 2})
            self.assertEqual(db.query_as_of(25, 100, subject_key="s:ord")[0].payload["v"], 1)

    def test_20_fork_branch_snapshots_parent_at_as_of_tx(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("policy:retry", 0, 100, tx_from=10, payload={"retries": 3})
            db.revise_split("policy:retry", 0, 100, tx_from=20, payload={"retries": 7})
            branch = db.fork_branch("main", "agent-trial-1", as_of_tx=15)
            self.assertEqual(branch.parent_branch_id, "main")
            self.assertEqual(branch.fork_as_of_tx, 15)
            self.assertEqual(db.query_as_of(50, 15, subject_key="policy:retry", branch_id="agent-trial-1")[0].payload["retries"], 3)
            # In the trial branch forked at tx=15, the tx=20 main update does not exist
            self.assertEqual(db.query_as_of(50, 25, subject_key="policy:retry", branch_id="agent-trial-1")[0].payload["retries"], 3)
            # While main still has retries=7 at tx=25
            self.assertEqual(db.query_as_of(50, 25, subject_key="policy:retry", branch_id="main")[0].payload["retries"], 7)

    def test_21_fork_branch_child_revisions_and_retractions_never_mutate_main(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("auth:ttl", 0, 100, tx_from=10, payload={"ttl": 300}, embedding=[1.0, 0.0, 0.0])
            db.fork_branch("main", "agent-trial-1", as_of_tx=10)
            db.revise_split("auth:ttl", 20, 80, tx_from=25, payload={"ttl": 999}, branch_id="agent-trial-1")
            db.retract_split("auth:ttl", 0, 20, tx_from=30, branch_id="agent-trial-1")

            self.assertEqual(db.query_as_of(50, 40, subject_key="auth:ttl", branch_id="agent-trial-1")[0].payload["ttl"], 999)
            self.assertEqual(db.query_as_of(10, 40, subject_key="auth:ttl", branch_id="agent-trial-1"), [])
            # Main branch remains completely untouched
            self.assertEqual(db.query_as_of(50, 40, subject_key="auth:ttl", branch_id="main")[0].payload["ttl"], 300)
            self.assertEqual(db.query_as_of(10, 40, subject_key="auth:ttl", branch_id="main")[0].payload["ttl"], 300)
            self.assertTrue(db.audit_branch_invariants("main").all_passed)
            self.assertTrue(db.audit_branch_invariants("agent-trial-1").all_passed)

    def test_22_fork_branch_main_writes_after_fork_never_leak_into_child(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("slot:x", 0, 100, tx_from=10, payload={"ver": "base"})
            db.fork_branch("main", "trial-isolated", as_of_tx=10)
            db.revise_split("slot:x", 0, 100, tx_from=50, payload={"ver": "main-prod-update"}, branch_id="main")
            self.assertEqual(db.query_as_of(10, 60, subject_key="slot:x", branch_id="main")[0].payload["ver"], "main-prod-update")
            self.assertEqual(db.query_as_of(10, 60, subject_key="slot:x", branch_id="trial-isolated")[0].payload["ver"], "base")

    def test_23_nested_multi_level_branch_forks_remain_isolated(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("slot:n", 0, 100, tx_from=10, payload={"step": 0})
            db.fork_branch("main", "trial-1")
            db.revise_split("slot:n", 0, 100, tx_from=20, payload={"step": 1}, branch_id="trial-1")
            db.fork_branch("trial-1", "trial-1b")
            db.revise_split("slot:n", 0, 100, tx_from=30, payload={"step": 2}, branch_id="trial-1b")

            self.assertEqual(db.query_as_of(50, 40, subject_key="slot:n", branch_id="main")[0].payload["step"], 0)
            self.assertEqual(db.query_as_of(50, 40, subject_key="slot:n", branch_id="trial-1")[0].payload["step"], 1)
            self.assertEqual(db.query_as_of(50, 40, subject_key="slot:n", branch_id="trial-1b")[0].payload["step"], 2)
            self.assertEqual({b.branch_id for b in db.list_branches()}, {"main", "trial-1", "trial-1b"})

    def test_24_secrecy_mask_and_integrity_level_lattice_filtering(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.insert_fact(
                "s:pub",
                0,
                100,
                tx_from=1,
                payload={"class": "public"},
                embedding=[0.8, 0.6, 0.0],
                secrecy_mask=0,
                integrity_level=3,
            )
            db.insert_fact(
                "s:sec",
                0,
                100,
                tx_from=2,
                payload={"class": "restricted"},
                embedding=[0.99, 0.01, 0.0],
                secrecy_mask=2,
                integrity_level=1,
            )
            asof_low = db.query_as_of(50, 5, max_secrecy_mask=0, min_integrity_level=2)
            self.assertEqual([e.subject_key for e in asof_low], ["s:pub"])

            ret = db.retrieve_topk_crowding_safe(
                [1.0, 0.0, 0.0],
                top_k=5,
                max_secrecy_mask=0,
                min_integrity_level=2,
            )
            self.assertEqual([c.episode.subject_key for c in ret.selected], ["s:pub"])

    def test_25_binomial_kl_overfetch_recovers_active_head_under_m20_crowding(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            # 20 supersessions on the target slot + 19 active orthogonal slots (each with 3 supersessions)
            # -> 80 total rows (60 tombstones, 20 active => rho = 0.75), well above k_eff so KL bound applies unclamped.
            for rev in range(21):
                db.revise_split(
                    "slot:crowded",
                    0,
                    100,
                    tx_from=10 + rev,
                    payload={"rev": rev},
                    embedding=[1.0, 0.0, 0.0],
                )
            for idx in range(19):
                for s_rev in range(3):
                    db.revise_split(
                        f"slot:other_{idx}",
                        0,
                        100,
                        tx_from=50 + idx * 10 + s_rev,
                        payload={"other": idx, "s_rev": s_rev},
                        embedding=[0.0, 1.0, 0.0],
                    )
            rep = db.retrieve_topk_crowding_safe([1.0, 0.0, 0.0], top_k=5, confidence_z=3.0)
            self.assertGreaterEqual(rep.tombstone_ratio, 0.74)
            self.assertGreater(rep.k_effective_overfetch, rep.k_requested)
            self.assertEqual(rep.stale_trap_count, 0)
            self.assertEqual(rep.selected[0].episode.subject_key, "slot:crowded")
            self.assertEqual(rep.selected[0].episode.payload["rev"], 20)
            self.assertLess(rep.kl_failure_bound, 0.01)

    def test_26_merkle_snapshot_receipt_jcs_rfc6962_verification_and_tamper_detection(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.revise_split("slot:m0", 0, 100, tx_from=1, payload={"v": 1}, embedding=[1.0, 0.0, 0.0])
            db.revise_split("slot:m0", 0, 100, tx_from=2, payload={"v": 2}, embedding=[0.9, 0.1, 0.0])
            db.revise_split("slot:m1", 0, 100, tx_from=3, payload={"v": 3}, embedding=[0.0, 1.0, 0.0])

            receipt = db.build_merkle_snapshot_receipt("main")
            self.assertEqual(receipt.episode_count, 3)
            self.assertTrue(receipt.all_proofs_verified)
            eps = db.query_as_of(50, 3, branch_id="main")
            for ep in eps:
                self.assertTrue(receipt.verify_episode_inclusion(ep))

            tampered = NeonEpisodeRecord(
                episode_id=eps[0].episode_id,
                branch_id=eps[0].branch_id,
                subject_key=eps[0].subject_key,
                valid_from=eps[0].valid_from,
                valid_until=eps[0].valid_until,
                tx_from=eps[0].tx_from,
                tx_until=eps[0].tx_until,
                superseded_by=eps[0].superseded_by,
                revision_parent_id=eps[0].revision_parent_id,
                source_agent=eps[0].source_agent,
                payload={"v": 9999},
                embedding=eps[0].embedding,
                secrecy_mask=eps[0].secrecy_mask,
                integrity_level=eps[0].integrity_level,
                jcs_sha256=eps[0].jcs_sha256,
            )
            self.assertFalse(receipt.verify_episode_inclusion(tampered))

    def test_27_audit_branch_invariants_detects_simulated_sql_tampering(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            ep = db.insert_fact("slot:tamper", 0, 100, tx_from=5, payload={"ok": True})
            self.assertTrue(db.audit_branch_invariants("main").all_passed)
            # Directly mutate payload_json in SQLite without updating jcs_sha256
            db._conn.execute(  # noqa: SLF001
                "UPDATE episodes_bitemporal SET payload_json = ? WHERE episode_id = ?",
                ('{"ok":false}', ep.episode_id),
            )
            rep = db.audit_branch_invariants("main")
            self.assertFalse(rep.all_passed)
            self.assertTrue(any("jcs_sha256 mismatch" in v for v in rep.violations))

    def test_28_lean4_neon_soundness_file_integrity_zero_sorry_zero_dollar(self) -> None:
        lean_path = _REPO_ROOT / "formal" / "TemporalGabaNeonBitemporalSoundness.lean"
        self.assertTrue(lean_path.is_file())
        raw = lean_path.read_bytes()
        self.assertEqual(raw.count(36), 0)
        text = raw.decode("utf-8")
        public_thm_re = re.compile(r"^theorem\b", re.MULTILINE)
        public_thms = public_thm_re.findall(text)
        self.assertGreaterEqual(len(public_thms), 14)
        text_no_block_comments = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        code_lines = [ln.split("--")[0] for ln in text_no_block_comments.splitlines()]
        joined = "\n".join(code_lines)
        self.assertNotIn("sorry", joined)
        self.assertNotIn("native_decide", joined)
        self.assertNotIn("\naxiom ", joined)

    def test_29_public_exports_and_pyproject_neon_extra(self) -> None:
        self.assertEqual(DEFAULT_EMBEDDING_DIM, 384)
        for sym in (
            "NeonConnectionConfig",
            "NeonBitemporalAdapter",
            "NeonEpisodeRecord",
            "NeonBranchRecord",
            "NeonRevisionReceipt",
            "NeonRetrievalReport",
            "NeonMerkleSnapshotReceipt",
            "NeonInvariantAuditReport",
            "load_neon_schema_sql",
        ):
            self.assertTrue(hasattr(tgm, sym), msg=f"Missing export {sym}")
        pyproject_text = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('neon = ["psycopg[binary]>=3.1"]', pyproject_text)

    def test_30_sensitive_query_params_redacted_and_query_password_handled(self) -> None:
        secrets = ("TOPSECRET_API", "TOK_VAL", "SSL_PW_VAL", "SEC_VAL", "AT_VAL", "PASS_Q_VAL")
        dsn = (
            f"postgresql://svc@ep-pool-pooler.us-east-2.aws.neon.tech/neondb"
            f"?api_key={secrets[0]}&token={secrets[1]}&sslpassword={secrets[2]}"
            f"&secret={secrets[3]}&access_token={secrets[4]}&password={secrets[5]}&sslmode=require"
        )
        cfg = NeonConnectionConfig.from_dsn(dsn)
        self.assertTrue(cfg.to_dict()["has_password"])
        for s in secrets:
            self.assertNotIn(s, cfg.redacted_dsn())
            self.assertNotIn(s, repr(cfg))
            self.assertNotIn(s, str(cfg))
            self.assertNotIn(s, str(cfg.to_dict()))
            self.assertIn(s, cfg.to_psycopg_kwargs()["conninfo"])

        # Fail-closed when password is specified in both userinfo and query parameters
        with self.assertRaises(ValueError):
            NeonConnectionConfig.from_dsn(
                "postgresql://svc:pw1@ep-x.us-east-2.aws.neon.tech/db?password=pw2"
            )

    def test_31_fork_branch_default_as_of_tx_after_full_retract_does_not_resurrect_zombie(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.insert_fact("slot:zombie", 0, 100, tx_from=10, payload={"state": "alive"})
            db.retract_split("slot:zombie", 0, 100, tx_from=20)
            forked = db.fork_branch("main", "post-retract-fork")
            self.assertEqual(forked.fork_as_of_tx, 20)
            # Retracted episode must remain closed on the forked branch (no zombie resurrection)
            self.assertEqual(db.query_as_of(50, 25, subject_key="slot:zombie", branch_id="post-retract-fork"), [])
            # Historical time-travel before retraction (tx=15) still sees the original fact
            self.assertEqual(
                db.query_as_of(50, 15, subject_key="slot:zombie", branch_id="post-retract-fork")[0].payload["state"],
                "alive",
            )
            self.assertTrue(db.audit_branch_invariants("post-retract-fork").all_passed)

    def test_32_reopened_sqlite_db_syncs_auto_episode_id_counter_without_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(pathlib.Path(tmpdir) / "persist.sqlite3")
            with NeonBitemporalAdapter(embedding_dim=3, sqlite_path=db_path) as db1:
                e1 = db1.insert_fact("slot:p1", 0, 10, tx_from=1, payload={"n": 1})
                e2 = db1.insert_fact("slot:p2", 0, 10, tx_from=2, payload={"n": 2})
                e3 = db1.revise_split("slot:p1", 0, 10, tx_from=3, payload={"n": 3}).head_episode
                self.assertEqual((e1.episode_id, e2.episode_id), ("ep_000001", "ep_000002"))
                assert e3 is not None
                self.assertEqual(e3.episode_id, "ep_000003")

            with NeonBitemporalAdapter(embedding_dim=3, sqlite_path=db_path, auto_apply_schema=False) as db2:
                e4 = db2.insert_fact("slot:p3", 0, 10, tx_from=4, payload={"n": 4})
                self.assertEqual(e4.episode_id, "ep_000004")
                self.assertTrue(db2.audit_branch_invariants("main").all_passed)

    def test_33_zero_norm_query_embedding_rejected_and_postgres_sql_aggregate_tombstone_ratio(self) -> None:
        with NeonBitemporalAdapter(embedding_dim=3) as db:
            db.insert_fact("slot:a", 0, 10, tx_from=1, embedding=[1.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                db.retrieve_topk_crowding_safe([0.0, 0.0, 0.0], top_k=3)

        class _AggregatePgCursor(_FakePgCursor):
            def execute(self, sql: str, params: tuple[object, ...] = ()) -> None:
                self._executed.append((sql, params))
                if "SELECT branch_id FROM branches_bitemporal" in sql:
                    self._rows = [("main",)]
                elif "COUNT(*)" in sql and "SUM(CASE WHEN tx_until IS NOT NULL" in sql:
                    self._rows = [(10, 8, 2)]
                elif "embedding <=> %s::vector" in sql:
                    self._rows = []
                else:
                    self._rows = []

        class _AggregatePgConn(_FakePgConnection):
            def cursor(self) -> _AggregatePgCursor:
                return _AggregatePgCursor(self.executed)

        fake_conn = _AggregatePgConn()
        with NeonBitemporalAdapter(connection=fake_conn, embedding_dim=3, auto_apply_schema=False) as pg_db:
            rep = pg_db.retrieve_topk_crowding_safe([1.0, 0.0, 0.0], top_k=2)
            self.assertAlmostEqual(rep.tombstone_ratio, 0.8)
            self.assertEqual(rep.candidate_pool_size, 2)
            self.assertGreater(rep.k_effective_overfetch, 2)
            executed_sqls = [s for s, _ in fake_conn.executed]
            self.assertTrue(any("COUNT(*)" in s and "SUM(CASE WHEN tx_until IS NOT NULL" in s for s in executed_sqls))
            self.assertFalse(any("SELECT episode_id, branch_id" in s and "embedding <=>" not in s for s in executed_sqls))

    def test_34_embedded_postgres_schema_matches_sql_file_parity(self) -> None:
        file_sql_lines = [
            ln for ln in load_neon_schema_sql().splitlines() if not ln.strip().startswith("--")
        ]
        normalized_file_sql = re.sub(r"\s+", " ", "\n".join(file_sql_lines)).strip()
        normalized_embedded_sql = re.sub(r"\s+", " ", _EMBEDDED_POSTGRES_SCHEMA_SQL).strip()
        self.assertEqual(normalized_embedded_sql, normalized_file_sql)
        for token in (
            "chk_jcs_sha256_hex",
            "chk_merkle_root_hex",
            "idx_episodes_bitemporal_branch_tx",
            "query_bitemporal_as_of",
            "search_active_pgvector",
        ):
            self.assertIn(token, _EMBEDDED_POSTGRES_SCHEMA_SQL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
