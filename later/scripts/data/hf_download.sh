#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$(dirname "$SCRIPT_DIR")")")"
cd "${PROJECT_DIR}"

DATA_ROOT="$PROJECT_DIR/data"
BASE_DATA_DIR="$DATA_ROOT"
CACHE_DIR="$DATA_ROOT/cache"

# Tioe/LATENT-SWITCH-69K
REPO_ID="Tioe/LATENT-SWITCH-69K"
DATA_NAME="${REPO_ID##*/}"
LOCAL_DIR="${BASE_DATA_DIR}/${DATA_NAME,,}"
hf download --repo-type dataset --cache-dir "$CACHE_DIR"  --local-dir "$LOCAL_DIR" "$REPO_ID"
# hfd.sh "$REPO_ID" --dataset --local-dir "$LOCAL_DIR" --tool wget
