# 2-Node High Availability Watcher Deployment

The external watcher runs **active-active** across two independent machines (`node-a` + `node-b`) so a single host reboot, network hiccup, or crash never stalls model-release detection.

## How Active-Active Deduplication Works (Zero Single Point of Failure)

1. **Repo-driven configuration:** Both nodes read [`config/sources.yaml`](../../config/sources.yaml) from `8ycbc-llc/lineup@master` using HTTP `ETag` (`304 Not Modified` when unchanged). Updating watch feeds or poll intervals via PR on `master` propagates automatically to both nodes.
2. **Staggered phase (`~45s` effective detection latency):**
   - Node A (`node-a`): `LINEUP_JITTER_OFFSET=0`, `poll_interval_seconds=90`
   - Node B (`node-b`): `LINEUP_JITTER_OFFSET=45`, `poll_interval_seconds=90`
3. **Deterministic cross-node dedup:** Both nodes compute the exact same `change_fingerprint` (SHA-256 of sorted `{source_id: semantic_signature}`) and trigger `update-lineup.yml` via `workflow_dispatch`. GitHub Actions' serialized concurrency group (`lineup-update-master`) plus the workflow's no-op diff check ensures that if both nodes fire on the same launch, the second run becomes an instant zero-diff no-op.
4. **Fallback:** The scheduled workflow updates `master` every six hours. The watcher opens the `master` to `accepted` PR. If both nodes are offline, the workflow summary links to the branch comparison so a maintainer can open it.

## Setup on Each Node

```bash
mkdir -p ~/.config/closura-lineup-watcher ~/.config/systemd/user
cat <<'EOF' > ~/.config/closura-lineup-watcher/env
LINEUP_REPO=8ycbc-llc/lineup
LINEUP_BRANCH=master
LINEUP_JITTER_OFFSET=0   # use 45 on secondary node
GITHUB_TOKEN=<repository-scoped token with Actions write, Contents read and Pull requests write on 8ycbc-llc/lineup>
EOF
chmod 600 ~/.config/closura-lineup-watcher/env

cp watcher/deploy/lineup-watcher.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now lineup-watcher.service
```
