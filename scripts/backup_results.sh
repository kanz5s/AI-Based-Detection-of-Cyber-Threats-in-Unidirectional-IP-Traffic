#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/backups"
STAMP="$(date +%Y%m%d_%H%M%S)"
for item in "$ROOT/results" "$ROOT/database/tracker.db"; do
  if [[ -e "$item" ]]; then
    tar -czf "$ROOT/backups/tracker_backup_${STAMP}.tar.gz" -C "$ROOT" "${item#"$ROOT"/}"
    echo "Backed up: $item"
  fi
done
echo "Backup complete."
