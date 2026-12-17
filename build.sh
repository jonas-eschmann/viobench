#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# ./build.sh builds the last commit. Add --upload to publish just this build.
echo "Building HEAD ($(git rev-parse --short HEAD))"
git archive --prefix=src/ HEAD | tar -xf - -C "$work"
python3 -m venv "$work/tools"
source "$work/tools/bin/activate"
python -m pip install -q build twine
python -m build "$work/src" -o "$work/dist"
mkdir -p dist
cp "$work"/dist/* dist/
if [[ ${1:-} == --upload ]]; then
    python -m twine upload "$work"/dist/*
fi
