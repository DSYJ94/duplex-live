#!/bin/bash
# Give each training rank its own node-local compiler cache.
set -euo pipefail
umask 077

[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "${SLURM_PROCID:-}" =~ ^[0-9]+$ ]]
cache=$(mktemp -d "/tmp/duplex-compile.${SLURM_JOB_ID}.${SLURM_PROCID}.XXXXXX")
filesystem=$(stat -f -c %T "$cache")
case "$filesystem" in
    xfs|ext2/ext3|ext4|tmpfs) ;;
    *) printf 'Expected node-local compiler storage, got %s\n' "$filesystem" >&2; exit 1 ;;
esac
export TRITON_CACHE_DIR="$cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TORCH_EXTENSIONS_DIR="$cache/extensions"
mkdir "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
printf 'Compiler cache rank=%s node=%s fs=%s path=%s\n' "$SLURM_PROCID" "$(hostname)" "$filesystem" "$cache" >&2

# The fabric plugin needs the host runtime library path. Do not offer that
# directory to gcc, since its libc linker script targets the host filesystem.
driver=${DUPLEX_CUDA_DRIVER:-/.singularity.d/libs/libcuda.so.1}
if [[ ! -r "$driver" && -z "${DUPLEX_CUDA_DRIVER:-}" ]]; then
    driver=/host/usr/lib64/libcuda.so.1
fi
if [[ ! -r "$driver" ]]; then
    printf 'Cannot read the selected CUDA driver library\n' >&2
    exit 1
fi
export TRITON_LIBCUDA_PATH="$cache/cuda-link"
mkdir "$TRITON_LIBCUDA_PATH"
ln -s "$driver" "$TRITON_LIBCUDA_PATH/libcuda.so.1"
exec "$@"
