"""MPI job: filters one image split by rows across all processes.

Run by the compute server as:
    mpiexec -n 4 python mpi_filter.py <input.npy> <output.npy> <filter>

Steps:
 1. rank 0 loads the image and broadcasts its shape          (bcast)
 2. rows are split into blocks, one block per process        (Scatterv)
 3. before each blur/sobel step, neighbours swap border rows  (Sendrecv)
 4. every process filters its own block                       (local work)
 5. blocks are collected back at rank 0                       (Gatherv)
Rank 0 prints the timings as JSON on stdout.
"""
import json
import sys

import numpy as np
from mpi4py import MPI

import filters

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

in_path, out_path, name = sys.argv[1], sys.argv[2], sys.argv[3]
comm_time = 0.0
compute_time = 0.0

# 1. rank 0 loads the image, everyone learns its shape
if rank == 0:
    img = np.load(in_path)
    shape = img.shape
else:
    img = None
    shape = None
start = MPI.Wtime()
t = MPI.Wtime()
shape = comm.bcast(shape, root=0)
comm_time += MPI.Wtime() - t

h, w = shape[0], shape[1]
ch = shape[2] if len(shape) == 3 else 1

# Split rows as evenly as possible: the first (h % size) blocks get one extra row
rows = [h // size + (1 if r < h % size else 0) for r in range(size)]
first_row = sum(rows[:rank])
my_rows = rows[rank]
if min(rows) < 2:
    if rank == 0:
        print(json.dumps({"error": f"image has {h} rows, too few for {size} processes"}))
    sys.exit(0)

# 2. Scatterv: send each process its block of rows
t = MPI.Wtime()
block = np.empty((my_rows, w) + shape[2:], dtype=np.uint8)
counts = [r * w * ch for r in rows]
displs = [sum(counts[:r]) for r in range(size)]
comm.Scatterv([img, counts, displs, MPI.UNSIGNED_CHAR] if rank == 0 else None, block, root=0)
comm_time += MPI.Wtime() - t

up = rank - 1 if rank > 0 else MPI.PROC_NULL           # neighbour above
down = rank + 1 if rank < size - 1 else MPI.PROC_NULL  # neighbour below


def add_halo(block, k):
    """Return block with k rows from each neighbour added on top and bottom."""
    global comm_time
    t = MPI.Wtime()
    top = np.empty((k,) + block.shape[1:], dtype=np.uint8)
    bottom = np.empty((k,) + block.shape[1:], dtype=np.uint8)
    # send my first k rows up, receive the neighbour's last k rows from below ... and the other way
    comm.Sendrecv(np.ascontiguousarray(block[:k]), dest=up, recvbuf=bottom, source=down)
    comm.Sendrecv(np.ascontiguousarray(block[-k:]), dest=down, recvbuf=top, source=up)
    comm_time += MPI.Wtime() - t
    if up == MPI.PROC_NULL:           # top of the image: repeat the edge row
        top[:] = block[:1]
    if down == MPI.PROC_NULL:         # bottom of the image: repeat the edge row
        bottom[:] = block[-1:]
    return np.concatenate([top, block, bottom])


# 3 + 4. run each step of the filter, swapping border rows when needed
for step in filters.PIPELINES[name]:
    k = filters.HALO[step]
    ext = add_halo(block, k) if k else block
    t = MPI.Wtime()
    block = filters.apply_step(step, ext, my_rows)
    compute_time += MPI.Wtime() - t

# 5. Gatherv: collect all blocks at rank 0
t = MPI.Wtime()
out_ch = block.shape[2] if block.ndim == 3 else 1
out_counts = [r * w * out_ch for r in rows]
out_displs = [sum(out_counts[:r]) for r in range(size)]
result = np.empty((h, w) + block.shape[2:], dtype=np.uint8) if rank == 0 else None
comm.Gatherv(block, [result, out_counts, out_displs, MPI.UNSIGNED_CHAR] if rank == 0 else None, root=0)
comm_time += MPI.Wtime() - t
total = MPI.Wtime() - start

# Collect per-process details at rank 0
info = comm.gather({"rank": rank, "host": MPI.Get_processor_name(), "first_row": first_row,
                    "rows": my_rows, "compute": compute_time, "comm": comm_time}, root=0)

if rank == 0:
    np.save(out_path, result)
    print(json.dumps({
        "processes": size,
        "total_time": total,
        "compute_time": max(p["compute"] for p in info),   # slowest process sets the pace
        "comm_time": max(p["comm"] for p in info),
        "workers": info,
    }))
