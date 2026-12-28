# Parallel Vision Kernels

A distributed image processing system built for the Parallel and Distributed Computing (PDC) lab. A web interface sends images to a socket-based gateway server. The gateway calls a compute server over RPC, and the compute server filters the images with MPI processes, either by splitting one image into row blocks or by handing out a whole batch of images to worker processes.

![Result of the full filter pipeline, coloured by which MPI process filtered each row block](docs/screenshots/single-result.png)

## What it shows

| Concept | Where it is used |
|---|---|
| Socket programming, one thread per client (Labs 5–6) | `gateway.py`: the HTTP server is written directly on `socket` |
| Remote Procedure Call (Lab 7) | `compute_server.py`: XML-RPC functions `process`, `batch_start`, `batch_status`, … |
| MPI rank and size, dividing work (Lab 9) | `mpi_filter.py`: rows split between processes |
| Point-to-point messages (Lab 10) | `Sendrecv` of border rows between neighbouring processes |
| Wildcards and `MPI.Status` (Lab 11) | `mpi_batch.py`: master receives from `ANY_SOURCE` and gives that worker the next image |
| Collectives | `bcast`, `Scatterv`, `Gatherv`, `gather` |

## Architecture

```
 Browser (ui/index.html)
    │  HTTP over a raw TCP socket
    ▼
 Gateway  ─ gateway.py ─────────── one thread per connected client
    │  XML-RPC
    ▼
 Compute server ─ compute_server.py ─ can run on a different PC
    │  mpiexec -n N
    ▼
 MPI job
   ├─ mpi_filter.py  one image:  bcast → Scatterv → Sendrecv (halo rows) → filter → Gatherv
   └─ mpi_batch.py   many images: rank 0 hands out images, ranks 1..N-1 filter them
```

## Features

### One image, split by rows

Rank 0 broadcasts the image size and scatters row blocks to every process. Blur and edge detection need pixels from the rows just above and below a block, so before each of those steps neighbouring processes swap border rows with `Sendrecv` (2 rows for the 5×5 blur, 1 row for Sobel). The blocks are then gathered back at rank 0.

The result view colours each block by the process that filtered it, and a compare slider shows the original and the result on the same image.

![Before and after compare slider, 3 processes](docs/screenshots/compare-slider.png)

**Compare 1, 2, 4, 8** runs the same image with each process count (fastest of 3 runs) and draws the speedup against the ideal.

![Speedup chart and work per process](docs/screenshots/speedup-benchmark.png)

### Batch mode

Many images, one master and several workers. Two ways of handing out the work can be compared side by side:

- **Next free worker** (dynamic): rank 0 gives each worker one image, then waits with `recv(source=MPI.ANY_SOURCE, status=status)`. `status.Get_source()` tells it which worker finished, and that worker gets the next image.
- **Fixed split** (static): image *i* goes to worker `1 + i % workers` before anything starts.

The compute server runs a batch in the background and returns a job id. The browser polls for progress and draws a live timeline, one row per worker and one bar per image.

![Batch timelines for both schedules on the same 24 images](docs/screenshots/batch-timeline.png)

### Filters

Grayscale, 5×5 Gaussian blur, Sobel edges, or all three in a row. All maths is done in integers, so every process count gives exactly the same bytes as the single-process version (checked by `selftest.py`).

### Works on a phone too

<img src="docs/screenshots/mobile.png" alt="Phone layout" width="300">

## Results

Laptop: Intel i5-10310U (4 cores, 8 threads), Python 3.12, MPICH.

**One image**, all three filters, 2048 × 2048, fastest of 3 runs:

| Processes | MPI time | Speedup |
|---|---|---|
| 1 | ~230 ms | 1.00× |
| 2 | ~136 ms | 1.66× |
| 4 | ~90 ms | 2.50× |
| 8 | ~92 ms | 2.44× |

8 processes are no faster than 4: the CPU has only 4 physical cores, and more processes means more border rows to send.

**Batch**, 24 test images where every third image is large, 4 processes (3 workers):

| Schedule | Total time | Images per worker | Busiest worker |
|---|---|---|---|
| Next free worker | 1.13 s | 6 / 9 / 9 | 1.12 s |
| Fixed split | 2.34 s | 8 / 8 / 8 | 2.32 s (others 0.3 s) |

With a fixed split, worker 1 gets all 8 large images while the other two finish early and sit idle. Handing out images as workers become free fixes this.

A performance note: the filters first processed whole blocks at once, and 4 processes were barely faster than 1, because every process was streaming large arrays through RAM and they competed for memory bandwidth. Processing each block in strips of 8 rows keeps the data in the CPU cache, which gave the speedups above.

## Setup

Needs Linux (or WSL) with Python 3.10+. No sudo needed: MPI comes from the `mpich` Python package.

```bash
git clone https://github.com/QaziAbsaar/parallel-vision-kernels.git
cd parallel-vision-kernels
./setup.sh
```

`setup.sh` creates `.venv` with mpi4py, MPICH, NumPy and Pillow, generates the test images in `samples/`, and runs the self-test.

## Run

```bash
./start.sh
```

Open **http://localhost:8080**. Ctrl+C stops both servers.

For a demo it is clearer to run each server in its own terminal, so each one shows its own log:

```bash
.venv/bin/python compute_server.py      # terminal 1: RPC + MPI, port 9000
.venv/bin/python gateway.py             # terminal 2: sockets + UI, port 8080
```

### Two PCs

On the compute PC:

```bash
.venv/bin/python compute_server.py
```

On the PC that serves the page (use the compute PC's IP address):

```bash
.venv/bin/python gateway.py --compute-host 192.168.1.20
```

Anyone on the same network can open `http://<gateway PC IP>:8080`. Each browser gets its own gateway thread.

### Demo links

| Link | What it does |
|---|---|
| `/#sample=test_2048.png&procs=4&run=1` | Loads the 2048 px test image and runs it with 4 processes |
| `/#sample=test_2048.png&run=compare` | Runs the 1, 2, 4, 8 comparison |
| `/#mode=batch&sample=1&procs=4&run=compare` | Runs the test batch with both schedules |

## Files

| File | What it does |
|---|---|
| `ui/index.html` | The web interface |
| `gateway.py` | Socket-based HTTP server, one thread per client, forwards jobs over RPC |
| `compute_server.py` | XML-RPC server, starts the MPI jobs, keeps batch jobs and their progress |
| `mpi_filter.py` | MPI program for one image (row split with border-row exchange) |
| `mpi_batch.py` | MPI program for many images (master and workers) |
| `filters.py` | Grayscale, Gaussian blur and Sobel, shared by every version |
| `selftest.py` | Checks that MPI output equals single-process output, for both modes |
| `make_samples.py` | Creates the test images |
| `setup.sh`, `start.sh` | One-time setup, and starting both servers |

## Author

Qazi Absaar Baseer UD DIN, BS Computer Science, PAF-IAST. Parallel and Distributed Computing Lab (COMP-460L).

Fonts: Fira Sans by the Mozilla Foundation and Telefonica S.A., under the SIL Open Font License (`ui/fonts/OFL.txt`).
