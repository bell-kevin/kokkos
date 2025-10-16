# Synthetic Timing Report

The helper script `scripts/run_assignment_scenarios.sh` exercises the serial and
four-rank MPI code paths. All experiments were run inside the provided
container, which oversubscribes CPU cores when four MPI ranks are launched.

## 32×32 synthetic image

This tiny test BMP is useful for smoke testing but cannot sustain four active
stripes for the largest kernels. Because the image height (32 rows) is smaller
than the required `3*sigma-1` halo for sigma values above 3, the program
automatically falls back to a single active rank for those cases.

- Serial command: `mpiexec --oversubscribe -n 1 ./gaussian_blur.x --input test.bmp --output-prefix test_run_serial --sigma 1 --gather-output`
  - Sigma 1 runtime: **0.158 ms**
- Four-rank command: `mpiexec --oversubscribe -n 4 ./gaussian_blur.x --input test.bmp --output-prefix test_run_mpi4 --gather-output`
  - Sigma 1 runtime: **5.554 ms**
  - Sigmas 2–10: executed with a single active rank because each rank would
    otherwise own fewer rows than the halo depth. These runs complete without
    error but do not provide meaningful speedup data.

## 128×128 synthetic image (full four-rank sweep)

To validate the halo exchange logic with the full sigma sweep while avoiding the
shared-memory transport warnings emitted by Open MPI inside the container, the
MPI launch was issued with `OMPI_MCA_btl=self,tcp`.

- Serial command: `mpiexec --oversubscribe -n 1 ./gaussian_blur.x --input test_large.bmp --output-prefix test_large_run_serial --sigma 1 --gather-output`
  - Sigma 1 runtime: **1.639 ms**
- Four-rank command: `OMPI_MCA_btl=self,tcp mpiexec --oversubscribe -n 4 ./gaussian_blur.x --input test_large.bmp --output-prefix test_large_run_mpi4 --gather-output`
  - Sigma 1 runtime: **47.290 ms**
  - Sigma 2 runtime: **28.087 ms**
  - Sigma 3 runtime: **21.761 ms**
  - Sigma 4 runtime: **59.410 ms**
  - Sigma 5 runtime: **36.257 ms**
  - Sigma 6 runtime: **69.711 ms**
  - Sigma 7 runtime: **77.377 ms**
  - Sigma 8 runtime: **42.136 ms**
  - Sigma 9 runtime: **80.340 ms**
  - Sigma 10 runtime: **93.920 ms**

The container’s lack of NUMA pinning and heavy oversubscription make these
numbers unsuitable for speedup studies, but they demonstrate that the program
executes every sigma value with four communicating ranks and that the auxiliary
script can collect the data requested by the assignment.
