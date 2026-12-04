# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities responsibly via GitHub Security Advisories at https://github.com/alpalbayrak91-boop/temporal-gaba-memory/security/advisories. Do not open public issues with exploit payloads against production databases or deployments.

## Design Properties

- Core bi-temporal Personalized PageRank and GABA suppression engine uses pure Python standard library with zero required runtime dependencies.
- PostgreSQL 17 queries in the optional adapter use parameterized execution.
