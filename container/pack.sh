#!/usr/bin/env bash
# Preserve the custom runscript when packing an Apptainer 1.3 sandbox.
set -euo pipefail
rootfs=$1
output=$2
runtime=$(command -v apptainer || command -v singularity)
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
cat > "$rootfs/.singularity.d/runscript" <<'RUN'
#!/bin/sh
exec /opt/animal-brainmask/.venv/bin/animal-brainmask "$@"
RUN
chmod +x "$rootfs/.singularity.d/runscript"
cat > "$rootfs/.singularity.d/env/91-animal-brainmask.sh" <<'ENV'
export PATH="/opt/animal-brainmask/.venv/bin:$PATH"
export PYTHONNOUSERSITE=1
ENV
mksquashfs "$rootfs" "$stage/rootfs.squashfs" -noappend -all-root -processors 4 -no-progress -quiet
"$runtime" sif new "$stage/result.sif"
"$runtime" sif add "$stage/result.sif" "$stage/rootfs.squashfs" --datatype 4 --partfs 1 --parttype 2 --partarch 2 --groupid 1
"$runtime" run --cleanenv "$stage/result.sif" --help > "$stage/help.txt"
grep -q '^usage: animal-brainmask' "$stage/help.txt"
cp -- "$stage/result.sif" "$output"
sha256sum "$output"
