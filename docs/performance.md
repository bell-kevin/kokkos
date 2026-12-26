# Performance

All times cover the edge swap and the blur, not reading or writing files.

## Full HD picture

Measured in December 2026 on a 1920x1080 test picture from `tools/generate_test_bmp.py`. The machine was a cloud computer with 4 cores of an Intel Xeon at 2.30 GHz, running Ubuntu 24.04 with Kokkos 3.7.01 (OpenMP), Open MPI 4.1.6 and g++ 13.3 at `-O3`.

Fastest of eight runs, in milliseconds:

| Processes x threads | Sigma 1 | Sigma 3 | Sigma 5 |
| --- | ---: | ---: | ---: |
| 1 x 1 | 113 | 1,036 | 2,768 |
| 1 x 4 | 33 | 287 | 702 |
| 2 x 2 | 56 | 507 | 1,213 |
| 4 x 1 | 32 | 264 | 719 |

The cloud machine doesn't always deliver all four cores. The 1 x 1 times barely moved between runs. With four workers, most runs were about twice as fast as 1 x 1, and the best ones were close to four times as fast. The table shows what the program does when it gets all four cores. Expect different numbers on your own computer.

One run looked like this:

```bash
OMP_PROC_BIND=false OMP_NUM_THREADS=4 mpiexec --bind-to none -n 1 ./gaussian_blur.x --input hd.bmp --sigma 1,3,5
```

## Same picture out

For a 320x256 picture and every sigma from 1 to 10, the saved files were identical byte for byte with 1 process, with 4 processes, and with 2 processes of 2 threads each.

## Tiny pictures

Splitting the work costs time too, so it only pays off when there is enough to do. These were measured in October 2025 in a container with more processes than cores, at sigma 1:

| Picture | 1 process | 4 processes |
| --- | ---: | ---: |
| 32x32 | 0.158 ms | 5.554 ms |
| 128x128 | 1.639 ms | 47.290 ms |

The 32x32 picture is also too short to cut into four strips once sigma goes above 3. The program then uses fewer processes and says so.
