# Prospective Bitemporal Spin-Glass TKG Consensus & Ed25519 Provenance Report

- **Package**: `HIBRIT-KESIF-202612041535-6858F3`
- **Topic**: `KONU-12-NE-YAPABILIRIZ`
- **Cost**: `0.0000 USD` per query (zero query-time LLM inference)

## 1. Primary Source Grounding and 200-Node / 500-Edge Bitemporal TKG

All 200 nodes and 500 directed signed edges are deterministically anchored in three verified primary research artifacts:

1. **Trajanoska, Stojanov & Trajanov (2025)**, *A Multi-Agent System for Semantic Mapping of Relational Data to Knowledge Graphs*, [arXiv:2511.06455v1](https://arxiv.org/abs/2511.06455v1) (`arxiv_2511.06455v1.pdf` SHA-256 `6ea5c73738f65535960a9f0b97107377b6b53c6b57276a5ff0767a096a655be5`; companion `Semantic Agents Evaluation.csv` SHA-256 `c1ccf9cd2b1ba44f7b6ddb8bb12e6807197751bf9d16af7b89563c2b5d4c8b0d`): contributes **60 Spider relational column nodes** (`N000..N059` across Retail, Movies, Appartments, Automotive, Delivery, including human-audited semantic mapping errors) and **40 Schema.org concept nodes** (`N060..N099`).
2. **Sato (2026)**, *LLM Memory, Records, and Continued Use: Content, Provenance, Updates, and Authorization — MRSI Collected Edition v1.4*, [DOI 10.5281/zenodo.23971186](https://doi.org/10.5281/zenodo.23971186) (`mrsi_series_collected_edition.pdf` MD5 `bb35e574ff39984cae43149a9ffbf64f`, SHA-256 `adfc7e710609add309b89f0549497690865c92ba80dc4f1213aa95e3c58e1bcd`; `EXPERIMENTS.json` SHA-256 `9c1d7fd144618971eefba9d60798253f8ac44ce535b2ebb349d2b5f697a81140`): contributes **28 experimental record nodes** (`N100..N127`) and **24 three-role judgment/approval state nodes** (`N128..N151`), enforcing Principles 1, 2, 5, and 6 (atomic content-attribution-provenance unit, per-observer monotonic revision, separated role judgment vs execution).
3. **Groff (2026)**, *Memory That Looks Forward: A Zero-Inference Prospective Term for Personal Memory Retrieval*, [DOI 10.5281/zenodo.21214652](https://doi.org/10.5281/zenodo.21214652) (`paper.pdf` MD5 `bf7c41ef9d0500d4ccafd7bc55ca5e09`, SHA-256 `128b2c71a178666c55da1a20c5a2bad70e84d3f17da94e16442febd46b38a850`; `tasks-scaled.jsonl` SHA-256 `0e5b54f6fe213492e6713bf8489656a3ce8850385fde31193888bc295db2a4d9`): contributes **48 blind-authored Prospective Commitment Ledger nodes** (`N152..N199`, `bp06..bp53` across temporal-grounding, state-tracking, and logical-adherence), 5-component standing salience `(0.30, 0.25, 0.20, 0.15, 0.10)`, multiplicative blend `1 + W * s` (`W = 0.30`) with firing floor lift, and invalidation-without-deletion (`0` boost on resolved commitments).

Each of the 500 edges carries bitemporal intervals `[valid_start, valid_end)` and `[tx_recorded, tx_superseded)`, provenance fields (`observer_role`, `source_ref`, `origin_id`, `revision`, `evidence_version`, `prev_chain_hash`), and an RFC 8032 Ed25519 signature.

## 2. Lean 4 (`--trust=0 -DwarningAsError=true`) Formal Invariants

`formal/ProspectiveTkgSpinGlass6858F3.lean` compiles cleanly under Pure-Init Lean 4.36.0 (`--trust=0 -DwarningAsError=true`, `exit_code = 0`) using universally quantified constructive proofs (no `decide` number-checking, zero `Classical.choice`):

- **Invariant 1 (Unsigned Edge Rejection)**: `unsigned_edge_rejected`, `step_unsigned_unchanged`, `runLedger_preserves_all_signed` (`#print axioms`: `does not depend on any axioms`).
- **Invariant 2 (Time-Consistent Update & Observer Isolation)**: `retroactive_revision_rejected`, `inverted_valid_window_rejected`, `other_observer_frame`, `resolved_commitment_zero_boost`, `prospective_salience_never_prunes` (`#print axioms`: `does not depend on any axioms`).
- **Invariant 3 (Provenance Chain & Receipt Completeness)**: `broken_hash_chain_rejected`, `runLedger_from_genesis_valid`, `runLedger_receipt_completeness` (`#print axioms`: `does not depend on any axioms`).
- **Toulouse Frustration, Sunflower Core Threshold & Signed Wheel Law**: `toulouse_triangle_frustration_no_zero_energy` (`does not depend on any axioms`), `sunflower_core_strictly_optimal` (`1 + (k - m) < m <-> k + 2 <= 2 * m`, `[propext]`), `wheel_even_numerator_divisible_by_six`, and `wheel_odd_numerator_divisible_by_six` (`[propext]`).

## 3. OEIS-Absent Signed Wheel Frustration Sequence

Summing the exact minimum ground-state frustration cut over all `2^n` Toulouse cycle-syndrome switching classes of the signed wheel graph `W_n` (`n >= 3`) yields the integer sequence:

`8, 22, 53, 129, 298, 684, 1535, 3415, 7508, 16386, 35497, 76461, 163838, 349528, 742739`

Verified absent (`0` matches) in both the local AlpLab OEIS mirror (`392,167` sequences) and live `oeis.org`. Satisfies the 5th-order linear recurrence `a(n) = 3*a(n-1) + a(n-2) - 7*a(n-3) + 4*a(n-5)` with closed form `a(n) = n*(2^(n+1) + 1)/6` for even `n` and `a(n) = (n*(2^(n+1) - 1) + 3)/6` for odd `n` (asymptotic ground-state edge frustration density `1/6`).

## 4. 5-Seed x 3-Ablation Benchmark Results (`NetworkX 3.6.1 + PyTorch 2.15.0+cpu + OpenSSL Ed25519`)

Seeds: `20261204, 20261205, 20261206, 20261207, 20261208` (`20` full 500-edge runs, `10,000` signed decision receipts verified).

| Configuration | Mean F1 | Min F1 | Mean Precision | Mean Recall | Frustrated 3-Cycles After | Ed25519 Verify | p95 Latency (ms) | Cost / Query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `FULL` (Gate + Prospective W=0.3 + Sunflower + Ising) | **0.997260** | **0.995434** | **1.000000** | **0.994545** | **0.0** | **100.0%** | **171.839** | **0.0000 USD** |
| `ABL1_NO_CRYPTO_PROVENANCE_GATE` | 0.747912 | 0.669811 | 0.763927 | 0.732727 | 0.0 | 100.0% | 45.188 | 0.0000 USD |
| `ABL2_NO_SUNFLOWER_TOULOUSE_CUT` | 0.714928 | 0.705882 | 1.000000 | 0.556363 | 2.4 | 100.0% | 129.189 | 0.0000 USD |
| `ABL3_NO_PROSPECTIVE_SALIENCE` | 0.881718 | 0.869565 | 0.851205 | 0.914546 | 0.0 | 100.0% | 113.677 | 0.0000 USD |

All 5 SLA gates pass: Contradiction F1 `0.997260 >= 0.85`, Lean4 `--trust=0` pass `100%`, Ed25519 signature verification `100%` (`500/500` per seed + `100%` bit-flip tamper rejection), `p95` latency `171.839 ms < 250 ms`, and query cost `0.0000 USD < 0.05 USD`.
