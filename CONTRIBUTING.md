# Contributing to temporal-gaba-memory

Thank you for your interest in contributing! This project is an independent, OSI-licensed (MIT) open-source project maintained by Mehmet Alp Albayrak.

## Developer Certificate of Origin (DCO 1.1)

No CLA is required. Please sign off every commit with `git commit -s` so each commit includes a `Signed-off-by: Your Name <email>` trailer confirming you have the right to submit the contribution under the MIT License.

## Development & Verification Workflow

1. Fork the repository and create a topic branch (`git checkout -b fix/my-change`).
2. Run the deterministic test suite locally before opening a pull request:
   ```bash
   python3 -W error::DeprecationWarning -m unittest discover -s tests -v
   ```
3. Never commit secrets, API keys, private credentials, or local machine paths.
4. Use `USD` explicitly for any cost or budget documentation (`0` literal ASCII-36 characters).

## Generative AI Contributor & Transparency Policy (NLnet GenAI Policy v2.0 Aligned)

1. **NLnet Grant-Track Deliverables**: Contributors submitting work under NLnet grant tracks must adhere to the [NLnet Foundation Policy on Generative AI v2.0](https://nlnet.nl/foundation/policies/generativeAI/) (20 October 2026): do not submit unverified AI-generated code, schema designs, or documentation as human-authored grant deliverables.
2. **Transparent AI-Assisted Prototyping & Deterministic Verification**: Where generative AI tools have assisted initial scaffolding, schema review, or read-only audit, usage is disclosed transparently and never accepted by trust: every bi-temporal Personalized PageRank update, inhibitory GABA negative-knowledge suppression rule, and SHA-256 receipt check must deterministically pass `python3 -Werror -m unittest discover -s tests -v` offline with zero LLM runtime dependencies.
3. **Commit Disclosure Trailers**: Include `GenAI-Use: none` (manual commits) or `GenAI-Use: assisted` / `GenAI-Use: read-only-audit` with `GenAI-Model` and `GenAI-Scope` alongside `Signed-off-by`.

## Reporting Issues

Open a GitHub Issue at https://github.com/alpalbayrak91-boop/temporal-gaba-memory/issues with minimal reproduction steps. For security vulnerabilities, use GitHub Security Advisories.
