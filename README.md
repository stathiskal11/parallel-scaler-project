# Parallel Scaler

Κώδικας για block-based scaling μεγάλων raw binary πινάκων `double`.
Το πρόγραμμα διαβάζει δεδομένα σε row-major μορφή και γράφει νέο raw binary
αρχείο μετά από StandardScaler ή MinMaxScaler ανά στήλη.

Βασική εκτέλεση:

```bash
./scaler input.bin output.bin N D mode [block_rows]
```

Το `mode` είναι `standard` ή `minmax`. Το `block_rows` είναι προαιρετικό και
έχει προεπιλογή `100000`.

## Περιεχόμενα

- `src/scaler_serial.cpp`: σειριακή έκδοση.
- `src/scaler_simd.cpp`: έκδοση με SIMD pragmas / compiler vectorization.
- `src/scaler_omp.cpp`: OpenMP έκδοση.
- `src/scaler_mpi.cpp`: MPI έκδοση με MPI I/O.
- `src/scaler_cuda.cu`: CUDA έκδοση.
- `include/scaler_common.hpp`, `src/common.cpp`: κοινός κώδικας για parsing,
  ελέγχους, block I/O και εκτύπωση χρόνων.
- `scripts/generate_data.py`: παραγωγή raw binary δεδομένων.
- `scripts/verify_scaler.py`: έλεγχος αποτελεσμάτων με NumPy.
- `scripts/run_correctness_suite.py`: μικρό correctness suite.
- `scripts/run_experiments.py`: εκτέλεση πειραμάτων και αποθήκευση CSV.

## Build

Για serial, SIMD και OpenMP:

```bash
make
```

Παράγονται:

```text
scaler
scaler_serial
scaler_simd
scaler_omp
```

Το `scaler` είναι η OpenMP έκδοση με το όνομα που ζητάει η εκφώνηση.

Για MPI:

```bash
make mpi
```

Για CUDA, σε μηχάνημα με CUDA Toolkit:

```bash
make cuda
```

Χρειάζονται `g++` με C++17, OpenMP, `mpicxx` για MPI και `nvcc` για CUDA.

## Windows / MSYS2

Στο Windows setup χρησιμοποιήθηκε MSYS2 στο `C:\msys64`. Για build των CPU/MPI
εκδόσεων και correctness suite:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\compile_msys2.ps1
```

Αν δεν υπάρχει διαθέσιμος MPI launcher, μπορεί να τρέξει μόνο το CPU μέρος:

```bash
python3 scripts/run_correctness_suite.py --skip-mpi
```

## Παραγωγή Δεδομένων

Μικρό παράδειγμα:

```bash
python3 scripts/generate_data.py \
  --samples 10000 \
  --features 8 \
  --output data_10k_8.bin \
  --dtype float64 \
  --seed 42
```

Μεγαλύτερο παράδειγμα:

```bash
python3 scripts/generate_data.py \
  --samples 10000000 \
  --features 128 \
  --output data_10M_128.bin \
  --dtype float64 \
  --chunk-rows 100000
```

Τα μεγάλα `.bin` αρχεία δεν μπαίνουν στο source ZIP.

## Εκτέλεση

```bash
./scaler_serial data_10k_8.bin out_serial.bin 10000 8 standard 4096
./scaler_simd data_10k_8.bin out_simd.bin 10000 8 minmax 4096
OMP_NUM_THREADS=4 ./scaler_omp data_10k_8.bin out_omp.bin 10000 8 standard 4096
mpirun -np 4 ./scaler_mpi data_10k_8.bin out_mpi.bin 10000 8 standard 4096
./scaler_cuda data_10k_8.bin out_cuda.bin 10000 8 standard 4096
```

Κάθε binary τυπώνει μία γραμμή με χρόνους:

```text
version=openmp mode=standard N=10000 D=8 block_rows=4096 stats_seconds=... transform_seconds=... total_seconds=...
```

## Έλεγχος Ορθότητας

```bash
python3 scripts/verify_scaler.py \
  data_10k_8.bin \
  out_omp.bin \
  10000 \
  8 \
  standard \
  --block-rows 4096
```

Το script συγκρίνει το output με NumPy reference και εμφανίζει
`max_abs_error`, `mean_abs_error` και βασικά στατιστικά.

Για τους βασικούς ελέγχους:

```bash
python3 scripts/run_correctness_suite.py
```

## Πειράματα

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

Για MPI προστίθεται το `./scaler_mpi` στα binaries και το script το τρέχει με
`mpirun` / `mpiexec`.
