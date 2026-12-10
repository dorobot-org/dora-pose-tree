# Security Policy

## Supported Versions

Security fixes are applied to the latest minor release series on `main`:

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately via GitHub Security Advisories:

- https://github.com/dorobot-org/dora-pose-tree/security/advisories/new

Please include:
- A clear description of the vulnerability and affected crate(s) or bindings (`dora-pose-tree`, `dora-pose-tree-wire`, `dora-pose-tree-sync`, `dora-pose-tree-c`, `dora-pose-tree-py`).
- Steps to reproduce or a minimal proof of concept.
- Impact assessment (e.g., memory safety across the C/Python FFI boundary, malformed `DPT1` wire packet handling, DoS).

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with you.
