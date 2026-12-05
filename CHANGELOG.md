# Changelog

All notable changes to `temporal-gaba-memory` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Added exact-rational Weighted Law of Total Covariance & Simpson sign-reversal guard (`simpson_guard.py`, CLI `simpson-audit`, `select_simpson_safe_incumbent_stratum`) paired with 14-theorem pure-Init Lean 4.36.0 proof (`formal/Konu10GeneralWeightedSimpsonCovDecomp.lean`).
- Added `CHANGELOG.md` following Keep a Changelog 1.1.0.
- Added community governance files (`SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`, `.zenodo.json`, `funding.json`, `.well-known/funding-manifest-urls`).
- Added Neon Serverless pgvector bi-temporal adapter, CoW branching, SQL schema, and Lean 4 soundness proofs (#4).
- Added H1 spec-drift DAG bridge (`n=3..5` witnesses) and 20-theorem Lean 4.36.0 proof (`SheafSpecDriftDagBridgeSoundness.lean`, #3).

### Changed
- Replaced `O(18n^3)` stdlib Jacobi solver with `O(n^3)` Householder-QL and Hermitian SO(2) tridiagonalization (#2).

## [1.0.0] - 2026-11-30

### Added
- First stable release of bi-temporal inhibitory memory with Lean 4 soundness proofs and benchmark suite.

## [0.3.0] - 2026-11-28

### Added
- Expanded bi-temporal crowding and inhibitory suppression benchmarks.

## [0.2.0] - 2026-11-26

### Added
- Added formal verification modules and PostgreSQL schema support.

## [0.1.0] - 2026-11-24

### Added
- Initial release of temporal-gaba-memory.
