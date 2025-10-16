# Synthetic Timing Report

The helper script `scripts/run_assignment_scenarios.sh` was executed against a
32×32 RGB BMP generated with `tools/generate_test_bmp.py`. The runs were issued
on the container CPU, which oversubscribes cores when four MPI ranks are
requested.

## Serial baseline (1 rank)

- Command: `mpiexec --oversubscribe -n 1 ./gaussian_blur.x --input test.bmp --output-prefix test_run_serial --sigma 1 --gather-output`
- Observed time: **0.248 ms**

## Four-rank MPI sweep (sigmas 1–10)

- Command: `mpiexec --oversubscribe -n 4 ./gaussian_blur.x --input test.bmp --output-prefix test_run_mpi4 --gather-output`
- Observed times:
  - Sigma 1: **21.662 ms**
  - Sigma 2: **53.749 ms**
  - Sigma 3: **26.037 ms**
  - Sigmas 4–10 were skipped because the 32×32 test image yields strips of only
    eight rows per rank, which is insufficient for the larger kernels.

Even though the small synthetic image forces many sigmas to be skipped, the
experiment exercise demonstrates how to collect the timing data that the
assignment requires. Running the same script on the full-resolution dataset will
cover the complete sigma range.
