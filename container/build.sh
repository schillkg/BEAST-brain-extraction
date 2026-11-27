#!/usr/bin/env bash
# Build an x86-64 Ubuntu SIF using a writable, user-owned Apptainer sandbox.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    printf 'Usage: %s PATH_TO_WHEEL OUTPUT.sif\n' "$0" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
wheel="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
output="$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")"
if [[ "$(uname -m)" != x86_64 || ! -f "$wheel" || "$wheel" != */animal_brainmask-*-py3-none-any.whl ]]; then
    printf 'Build on x86-64 Linux with the animal_brainmask release wheel.\n' >&2
    exit 2
fi
if [[ "$output" != *.sif || -e "$output" || -L "$output" ]]; then
    printf 'Choose a new .sif output path.\n' >&2
    exit 2
fi
runtime=$(command -v apptainer || command -v singularity)
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
rootfs="$stage/rootfs"
cd -- "$stage"
"$runtime" build --sandbox "$rootfs" docker://ubuntu:24.04

app="$rootfs/opt/animal-brainmask"
mkdir -p "$app"
archive=uv-x86_64-unknown-linux-gnu.tar.gz
curl -fLsS --retry 2 "https://github.com/astral-sh/uv/releases/download/0.9.13/$archive" -o "$archive"
printf '%s  %s\n' c45a44144bf23a2182e143227b4ad0bbe41a2bb7161a637c02e968906af53fd1 "$archive" | sha256sum -c -
tar -xzf "$archive" -C "$app" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
cp -- "$wheel" "$here/preprocess.py" "$app/"
"$runtime" exec --writable --cleanenv --no-home --pwd /opt/animal-brainmask "$rootfs" /bin/sh -eu -c '
    export UV_PYTHON_INSTALL_DIR=/opt/animal-brainmask/python
    ./uv --no-cache python install 3.12.12
    ./uv --no-cache venv --python 3.12.12 .venv
    ./uv --no-cache pip install --python .venv/bin/python --torch-backend cu128 ./*.whl
    .venv/bin/python -c "import torch, nibabel; assert torch.version.cuda == \"12.8\""
    .venv/bin/animal-brainmask --help >/dev/null
    .venv/bin/python preprocess.py --help >/dev/null
'
rm -- "$app/uv" "$app/$(basename -- "$wheel")"
"$here/pack.sh" "$rootfs" "$output"
