#!/usr/bin/env bash
# Regenerate the API stubs in api/ from the pyccl package.
#
# sphinx-apidoc is run into a temporary directory and only files whose content
# changed are copied into api/. Rewriting every stub on each run (as `-f` alone
# does) bumps their mtimes, which makes Sphinx re-read all ~75 API pages on
# every `make html`. Stubs of modules that no longer exist are removed.
set -euo pipefail
cd "$(dirname "$0")"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

sphinx-apidoc -q -T -f -e -o "$tmp" ../pyccl/ \
    ../pyccl/tests ../pyccl/tests/* ../pyccl/ccllib.py

mkdir -p api
for f in "$tmp"/*.rst; do
    dst="api/$(basename "$f")"
    cmp -s "$f" "$dst" || cp "$f" "$dst"
done
for f in api/*.rst; do
    [ -e "$tmp/$(basename "$f")" ] || rm -f "$f"
done
