# Parallel Scaler Project

Project for the Parallel Processing assignment: block-based preprocessing of large
row-major raw binary matrices of `double` values.

The command-line interface follows the assignment statement:

```bash
./scaler input.bin output.bin N D mode [block_rows]
```

`mode` is either `standard` or `minmax`. `block_rows` is optional and defaults to
`100000`.

## Contents

- `src/scaler_serial.cpp`: serial reference implementation.
- `src/scaler_simd.cpp`: compiler-vectorized/SIMD implementation.
- `src/scaler_omp.cpp`: OpenMP implementation with per-thread column statistics.
- `src/scaler_mpi.cpp`: MPI implementation with contiguous row distribution and MPI I/O.
- `src/scaler_cuda.cu`: optional CUDA implementation with block-by-block GPU kernels.
- `scripts/generate_data.py`: chunked raw binary dataset generator.
- `scripts/verify_scaler.py`: NumPy reference checker with max/mean absolute error.
- `scripts/run_experiments.py`: timing runner that writes CSV results.
- `scripts/run_correctness_suite.py`: compact local correctness suite.
- `scripts/build_package.py`: creates the source ZIP without binary datasets.

## Build

Default build for serial, SIMD and OpenMP:

```bash
make
```

This creates:

```text
scaler
scaler_serial
scaler_simd
scaler_omp
```

`scaler` is a copy of `scaler_omp`, so it can be used exactly as requested by
the assignment.

MPI build:

```bash
make mpi
```

CUDA build:

```bash
make cuda
```

Expected toolchain:

- `g++` with C++17 support
- OpenMP support through `-fopenmp`
- `mpicxx` for MPI
- `nvcc` for CUDA

### Windows / MSYS2 Build

This project was compiled successfully on Windows through MSYS2 installed at
`C:\msys64`.

PowerShell helper:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\compile_msys2.ps1
```

The helper builds serial/SIMD/OpenMP/MPI and runs the compact correctness suite.

Manual commands:

```powershell
$env:PATH = "C:\msys64\mingw64\bin;C:\msys64\usr\bin;$env:PATH"
C:\msys64\usr\bin\bash.exe -lc "export PATH=/mingw64/bin:/usr/bin:`$PATH; cd '<project-root>'; make -j2; make mpi"
```

For MPI execution on this machine, the available launcher was:

```text
C:\Program Files\MATLAB\MATLAB Runtime\R2024a\bin\win64\msmpi\mpiexec.exe
```

CUDA was not compiled on this Windows setup because `nvcc` and `nvidia-smi` were
not present.

Run the correctness suite without rebuilding:

```powershell
python scripts\run_correctness_suite.py
```

## Generate Data

Small local test:

```bash
python3 scripts/generate_data.py \
  --samples 10000 \
  --features 8 \
  --output data_10k_8.bin \
  --dtype float64 \
  --seed 42
```

On Windows/PowerShell, use the wrappers if `python` points to an interpreter
without NumPy:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\generate_data.ps1 --samples 10000 --features 8 --output data.bin --dtype float64 --seed 42 --chunk-rows 1000
```

Run the Windows executable through the helper if the terminal cannot find MSYS2
runtime DLLs:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_scaler.ps1 scaler.exe data.bin out_standard.bin 10000 8 standard 1000
```

Assignment-scale example:

```bash
python3 scripts/generate_data.py \
  --samples 10000000 \
  --features 128 \
  --output data_10M_128.bin \
  --dtype float64 \
  --chunk-rows 100000
```

Large `.bin` files should not be submitted.

## Run

Serial:

```bash
./scaler_serial data_10k_8.bin out_serial.bin 10000 8 standard 4096
```

SIMD:

```bash
./scaler_simd data_10k_8.bin out_simd.bin 10000 8 minmax 4096
```

OpenMP:

```bash
OMP_NUM_THREADS=4 ./scaler_omp data_10k_8.bin out_omp.bin 10000 8 standard 4096
```

MPI:

```bash
mpirun -np 4 ./scaler_mpi data_10k_8.bin out_mpi.bin 10000 8 standard 4096
```

CUDA:

```bash
./scaler_cuda data_10k_8.bin out_cuda.bin 10000 8 standard 4096
```

Each executable prints one machine-readable timing line, for example:

```text
version=openmp mode=standard N=10000 D=8 block_rows=4096 stats_seconds=... transform_seconds=... total_seconds=...
```

## Verify Correctness

```bash
python3 scripts/verify_scaler.py \
  data_10k_8.bin \
  out_omp.bin \
  10000 \
  8 \
  standard \
  --block-rows 4096
```

Windows/PowerShell wrapper:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\verify_scaler.ps1 data.bin out_standard.bin 10000 8 standard --block-rows 1000
```

The verifier reports `max_abs_error`, `mean_abs_error` and mode-specific output
statistics. It exits with non-zero status if `max_abs_error` exceeds `--atol`
(default `1e-9`).

## Run Experiments

```bash
python3 scripts/run_experiments.py \
  --input data_10k_8.bin \
  --N 10000 \
  --D 8 \
  --mode standard \
  --block-rows 4096 \
  --binaries ./scaler_serial,./scaler_simd,./scaler_omp \
  --threads 1,2,4,8 \
  --repetitions 3 \
  --csv results/experiments_small.csv
```

For MPI, include `./scaler_mpi` in `--binaries`; the script uses `mpirun -np`.

## Report And Submission Package

Create the source-code ZIP:

```bash
python3 scripts/build_package.py
```

The written report is submitted separately as a PDF in the `deliverables`
folder. Re-run `scripts/run_experiments.py` if measurements need to be repeated
on another machine.
