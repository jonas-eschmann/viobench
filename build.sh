#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Include tracked edits without changing the working tree or stash list.
snapshot=$(git stash create)
echo "Building $(git rev-parse --short HEAD)${snapshot:+ with tracked changes}"
git archive --prefix=src/ "${snapshot:-HEAD}" | tar -xf - -C "$work"
python3 -m venv "$work/tools"
source "$work/tools/bin/activate"
python -m pip install -q build twine
python -m build "$work/src" -o "$work/dist"
mkdir -p dist
cp "$work"/dist/* dist/
if [[ ${1:-} == --upload ]]; then
    python -m twine upload "$work"/dist/*
fi
