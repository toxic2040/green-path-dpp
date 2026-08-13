#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/.." && pwd)
output_path=${1:-build/algorithm-note.pdf}

if [[ $output_path != /* ]]; then
    output_path="$repo_root/$output_path"
fi

command -v pandoc >/dev/null || {
    echo "pandoc is required" >&2
    exit 2
}
command -v lualatex >/dev/null || {
    echo "lualatex is required" >&2
    exit 2
}

mkdir -p -- "$(dirname -- "$output_path")"
cd -- "$repo_root"

SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1785781259} \
SOURCE_DATE_EPOCH_TEX_PRIMITIVES=1 \
FORCE_SOURCE_DATE=1 \
TZ=UTC \
LC_ALL=C \
pandoc docs/algorithm-note.md \
    --from=gfm \
    --pdf-engine=lualatex \
    --standalone \
    --include-in-header=scripts/pdf-reproducibility.tex \
    -V papersize=a4 \
    -V geometry:margin=1in \
    -V fontsize=10pt \
    -V colorlinks=true \
    -V linkcolor=blue \
    -V urlcolor=blue \
    -M title-meta='Exact determinantal sampling on a grounded path' \
    -M author-meta='J. Councilman' \
    -M subject='Algorithms and verification for green-path-dpp 0.1.0' \
    -M keywords='determinantal point processes, exact arithmetic, Green kernels, grounded paths, Delannoy polynomials' \
    -o "$output_path"

sha256sum "$output_path"
