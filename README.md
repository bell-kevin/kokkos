<a name="readme-top"></a>

# Parallel Gaussian Blur with Kokkos and MPI

Blurs a picture by splitting the work across processes and CPU threads. Four workers are up to 3.9 times as fast as one, and the result is the same file, byte for byte.

![A drawing of a lake at sunset, before and after a strong blur](docs/images/before-after.png)

The right half is this program's output with a blur strength (sigma) of 8, on four processes.

## How it works

![The picture is cut into four strips, one per process, and neighboring processes swap edge rows before blurring](docs/images/strips.svg)

1. **Split:** MPI starts the processes. Each one reads only its own strip of the picture from the file.
2. **Swap edges:** pixels near a cut need colors from the next strip, so neighbors trade edge rows first. A stronger blur reaches further and trades more rows.
3. **Blur:** [Kokkos](https://github.com/kokkos/kokkos) spreads each strip over the CPU's threads. Every new pixel is a weighted average of the pixels around it, from 5x5 at sigma 1 up to 59x59 at sigma 10.
4. **Gather:** the first process collects the strips and writes the finished picture.

Any number of processes works. If a picture is too short to cut that many ways, the program uses fewer and says so.

## Results

A 1920x1080 picture, on a cloud machine with 4 CPU cores:

| Sigma | 1 worker | 4 threads | 4 processes |
| --- | ---: | ---: | ---: |
| 1 (5x5) | 113 ms | 33 ms | 32 ms |
| 3 (17x17) | 1,036 ms | 287 ms | 264 ms |
| 5 (29x29) | 2,768 ms | 702 ms | 719 ms |

These are the fastest of eight runs. The cloud machine didn't always deliver all four cores, so most of the four-worker runs came out closer to twice as fast. On tiny pictures, one worker wins, because swapping edges takes longer than the blur. [More on the measurements](docs/performance.md).

## Build and run

On Ubuntu 24.04:

```bash
sudo apt install g++ python3 libopenmpi-dev openmpi-bin libkokkos-dev
git clone https://github.com/bell-kevin/kokkos.git
cd kokkos
mpicxx -O3 -std=c++17 -fopenmp src/gaussian_blur.cpp -o gaussian_blur.x -lkokkoscore
```

Make a test picture and blur it on four processes:

```bash
python3 tools/generate_test_bmp.py test.bmp --width 640 --height 480
OMP_NUM_THREADS=1 mpiexec -n 4 ./gaussian_blur.x --input test.bmp --sigma 5 --gather-output
```

That writes `output_sigma5.bmp`. If your computer has fewer than four cores, add `--oversubscribe` after `mpiexec`.

To time one process against four, run `./scripts/run_benchmarks.sh test.bmp`.

## Options

- `--input <file>`: the picture to blur. This one is required.
- `--sigma <1,3,5>`: which blur strengths to run. Without it, the program runs 1 through 10.
- `--sigma-range <1:5>`: a range of strengths instead of a list.
- `--gather-output`: save the blurred pictures. Without it, the program only prints times.
- `--output-prefix <name>`: the start of the saved file names.
- `--verify`: compare five pixels with known values. It only means something for one 404-megapixel photo that isn't included here.

## Limits

- It reads 24-bit BMP files only.
- A border as wide as the blur's reach (2 pixels at sigma 1, 29 at sigma 10) is left unblurred.
- It runs on CPUs. Kokkos can also target graphics cards, but this program keeps its pictures in ordinary memory, so that would take changes.
- It uses the full square of weights. Two one-directional passes would be faster for strong blurs.

## Credits

The project started as a practice problem from Brad Peterson's graduate parallel programming course at Weber State University, which also supplied the `--verify` values.

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE).

--------------------------------------------------------------------------------------------------------------------------
== We're Using GitHub Under Protest ==

This project is currently hosted on GitHub.  This is not ideal; GitHub is a
proprietary, trade-secret system that is not Free and Open Source Software
(FOSS).  We are deeply concerned about using a proprietary system like GitHub
to develop our FOSS project. I have a [website](https://bell-kevin.github.io/) where the
project contributors are actively discussing how we can move away from GitHub
in the long term.  We urge you to read about the [Give up GitHub](https://GiveUpGitHub.org) campaign 
from [the Software Freedom Conservancy](https://sfconservancy.org) to understand some of the reasons why GitHub is not 
a good place to host FOSS projects.

If you are a contributor who personally has already quit using GitHub, please
email me at **bellKevin@pm.me** for how to send us contributions without
using GitHub directly.

Any use of this project's code by GitHub Copilot, past or present, is done
without our permission.  We do not consent to GitHub's use of this project's
code in Copilot.

![Logo of the GiveUpGitHub campaign](https://sfconservancy.org/img/GiveUpGitHub.png)

<p align="right"><a href="#readme-top">back to top</a></p>
