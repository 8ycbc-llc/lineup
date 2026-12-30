# Security Policy

## Scope & Trust Boundaries

`8ycbc-llc/lineup` is a declarative registry of public AI model profiles and a static web explorer. It contains no runtime proxy, no user authentication, and no secrets.

### CI & Workflow Isolation

- Use only disposable, repository-specific `lineup-ci-arc` runners isolated from private networks, shared workspaces and host credentials. Queue jobs when capacity is unavailable.
- Keep GitHub's fork workflow approval setting at **Require approval for all external contributors**. A fork can change the workflow itself. Never approve a workflow run from a fork.
- Review the exact external commit, including workflow files, dependencies and scripts. Bring the reviewed changes onto a maintainer-controlled branch in this repository and open a PR against `master`. Repeat review for each revision. A skipped check on the original PR does not count as validation.
- [CI](.github/workflows/ci.yml) uses `contents: read` and discards checkout credentials. It checks same-repository PRs to `master`, promotions from `master` to `accepted`, and pushes or manual runs on those two branches.
- Automated updates ([`.github/workflows/update-lineup.yml`](.github/workflows/update-lineup.yml)) run only on trusted events (`workflow_dispatch`, `repository_dispatch`, `schedule`), enforce an explicit allowlist of generated paths before committing to `master`, and never auto-merge into `accepted`.
- Static site deployment ([`.github/workflows/pages.yml`](.github/workflows/pages.yml)) deploys only static HTML/CSS/JS/JSON assets built from `master`.

### Reporting a Vulnerability

If you discover a security issue in the compiler, GitHub Actions workflows, watcher scripts, or static site rendering (for example, XSS in `site/app.js` or workflow injection):

1. **Do not** open a public issue with exploit details.
2. Report it via [GitHub Private Vulnerability Reporting](https://github.com/8ycbc-llc/lineup/security/advisories/new).
3. Include reproduction steps, affected file paths, and impact. We aim to acknowledge reports within 48 hours and publish a fix promptly.
