"""MPI batch job: many images, one master and several workers.

Run by the compute server as:
    mpiexec -n 4 python mpi_batch.py <job_dir> <filter> <dynamic|static>

<job_dir>/manifest.json lists the input files. Rank 0 is the master, every
other rank is a worker. Each worker decodes, filters and encodes whole images.

  dynamic  ("next free worker"): the master gives each worker one image. When a
           result comes back (recv with ANY_SOURCE), the master looks at
           status.Get_source() and gives that worker the next image.
  static   ("fixed split"): images are dealt out in turn before the work
           starts (image i goes to worker 1 + i % workers). Each worker keeps
           its own list even if it finishes early.

The master prints one JSON line per finished image, so the compute server can
show live progress.
"""
import io
import json
import os
import sys

import numpy as np
from mpi4py import MPI
from PIL import Image

import filters

WORK, STOP, DONE = 1, 2, 3          # message tags

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
job_dir, name, mode = sys.argv[1], sys.argv[2], sys.argv[3]


def emit(obj):
    print(json.dumps(obj), flush=True)


if size < 2:
    emit({"event": "error", "error": "batch mode needs at least 2 processes (1 master + 1 worker)"})
    sys.exit(0)


def process(data):
    """Decode, filter and encode one image. Runs on a worker."""
    img = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    out = filters.serial(img, name)
    full = io.BytesIO()
    Image.fromarray(out).save(full, format="PNG", compress_level=1)
    thumb = Image.fromarray(out)
    thumb.thumbnail((260, 260))
    small = io.BytesIO()
    thumb.save(small, format="JPEG", quality=82)
    return img.shape[1], img.shape[0], full.getvalue(), small.getvalue()


comm.Barrier()                       # everyone starts the clock together
t0 = MPI.Wtime()

if rank == 0:
    # ---------------- master ----------------
    with open(os.path.join(job_dir, "manifest.json")) as f:
        manifest = json.load(f)
    n = len(manifest)
    workers = list(range(1, size))
    os.makedirs(os.path.join(job_dir, "out"), exist_ok=True)
    os.makedirs(os.path.join(job_dir, "thumb"), exist_ok=True)
    emit({"event": "start", "total": n, "workers": len(workers), "mode": mode})

    def load(i):
        with open(os.path.join(job_dir, manifest[i]["file"]), "rb") as f:
            return f.read()

    def save(res):
        i = res["index"]
        with open(os.path.join(job_dir, "out", f"{i}.png"), "wb") as f:
            f.write(res.pop("png"))
        with open(os.path.join(job_dir, "thumb", f"{i}.jpg"), "wb") as f:
            f.write(res.pop("thumb"))
        res["event"] = "done"
        res["name"] = manifest[i]["name"]
        emit(res)

    if mode == "dynamic":
        next_task = 0
        active = 0
        for w in workers:                                   # one image each to start
            if next_task < n:
                comm.send((next_task, load(next_task)), dest=w, tag=WORK)
                next_task += 1
                active += 1
            else:
                comm.send(None, dest=w, tag=STOP)
        while active:
            status = MPI.Status()
            res = comm.recv(source=MPI.ANY_SOURCE, tag=DONE, status=status)
            w = status.Get_source()                         # who just finished
            save(res)
            if next_task < n:
                comm.send((next_task, load(next_task)), dest=w, tag=WORK)
                next_task += 1
            else:
                comm.send(None, dest=w, tag=STOP)
                active -= 1
    else:
        for k, w in enumerate(workers):                     # deal out every image up front
            mine = [(i, load(i)) for i in range(k, n, len(workers))]
            comm.send(mine, dest=w, tag=WORK)
        for _ in range(n):
            res = comm.recv(source=MPI.ANY_SOURCE, tag=DONE)
            save(res)

    emit({"event": "end", "makespan": MPI.Wtime() - t0})

else:
    # ---------------- worker ----------------
    host = MPI.Get_processor_name()

    def run(i, data):
        start = MPI.Wtime() - t0
        w, h, png, thumb = process(data)
        end = MPI.Wtime() - t0
        comm.send({"index": i, "rank": rank, "host": host, "start": start, "end": end,
                   "width": w, "height": h, "png": png, "thumb": thumb}, dest=0, tag=DONE)

    if mode == "dynamic":
        while True:
            status = MPI.Status()
            msg = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
            if status.Get_tag() == STOP:
                break
            run(*msg)
    else:
        for i, data in comm.recv(source=0, tag=WORK):
            run(i, data)
