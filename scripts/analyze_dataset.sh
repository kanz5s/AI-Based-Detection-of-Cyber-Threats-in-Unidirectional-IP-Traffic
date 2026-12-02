#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 ]]; then echo "Usage: $0 path/to/file.csv" >&2; exit 2; fi
FILE="$1"
if [[ ! -f "$FILE" ]]; then echo "Error: file not found: $FILE" >&2; exit 1; fi
echo "File: $FILE"
echo "Size: $(du -h "$FILE" | awk '{print $1}')"
echo "Header:"
head -n 1 "$FILE"
echo "Approximate data rows:"
awk 'END {print (NR>0 ? NR-1 : 0)}' "$FILE"
