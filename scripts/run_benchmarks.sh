#!/usr/bin/env bash
# Time the blur on one process (sigma 1), then on four (sigma 1 to 10), and
# save every blurred picture.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <input-bmp> [output-prefix]" >&2
  exit 1
fi

if ! command -v mpiexec >/dev/null 2>&1; then
  echo "mpiexec is required but was not found on PATH" >&2
  exit 2
fi

if [[ ! -x ./gaussian_blur.x ]]; then
  echo "gaussian_blur.x was not found or is not executable. Build it before running this script." >&2
  exit 3
fi

input_path="$1"
output_prefix="${2:-blur}"

export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

serial_prefix="${output_prefix}_serial"
mpi_prefix="${output_prefix}_mpi4"

printf '\n[1/2] Serial baseline (1 rank, sigma=1)\n'
mpiexec --oversubscribe -n 1 ./gaussian_blur.x \
  --input "${input_path}" \
  --output-prefix "${serial_prefix}" \
  --sigma 1 \
  --gather-output

printf '\n[2/2] MPI sweep (4 ranks, sigma=1..10)\n'
mpiexec --oversubscribe -n 4 ./gaussian_blur.x \
  --input "${input_path}" \
  --output-prefix "${mpi_prefix}" \
  --gather-output
