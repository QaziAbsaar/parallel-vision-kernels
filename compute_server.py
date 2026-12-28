"""Compute server: offers image filtering as remote procedures (XML-RPC).

The gateway calls process(...) for one image: this server saves it, starts an
MPI job that splits the rows, and returns the result.

For a batch, batch_start(...) saves the images, starts mpi_batch.py in the
background and returns a job id right away. The gateway then polls
batch_status(id) for live progress, and fetches batch_thumbs(id) and
batch_zip(id) when the job is done.

    .venv/bin/python compute_server.py            # listens on 0.0.0.0:9000
"""
import io
import itertools
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from socketserver import ThreadingMixIn
from xmlrpc.server import SimpleXMLRPCServer
from xmlrpc.client import Binary

import numpy as np
from PIL import Image

import filters

HOST, PORT = "0.0.0.0", int(os.environ.get("COMPUTE_PORT", 9000))
HERE = os.path.dirname(os.path.abspath(__file__))
MPIEXEC = os.path.join(os.path.dirname(sys.executable), "mpiexec")
MAX_PROCS = 8
MAX_PIXELS = 25_000_000

# ponytail: one MPI job at a time so jobs don't fight over the same cores; a job queue per node if many users
mpi_lock = threading.Lock()
jobs_done = 0

MAX_BATCH = 100
KEEP_JOBS = 5           # finished batch jobs kept in memory/disk; older ones are deleted
batch_jobs = {}
job_ids = itertools.count(1)


def info():
    return {"host": socket.gethostname(), "cores": os.cpu_count(), "max_procs": MAX_PROCS,
            "filters": list(filters.PIPELINES), "jobs_done": jobs_done}


def process(image, name, procs):
    """Filter an image with `procs` MPI processes. Returns PNG bytes and timings."""
    global jobs_done
    if name not in filters.PIPELINES:
        raise ValueError(f"unknown filter {name!r}")
    procs = int(procs)
    if not 1 <= procs <= MAX_PROCS:
        raise ValueError(f"processes must be 1..{MAX_PROCS}")
    img = np.array(Image.open(io.BytesIO(image.data)).convert("RGB"))
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise ValueError("image too large (max 25 megapixels)")

    with tempfile.TemporaryDirectory() as tmp, mpi_lock:
        src, dst = os.path.join(tmp, "in.npy"), os.path.join(tmp, "out.npy")
        np.save(src, img)
        t = time.perf_counter()
        run = subprocess.run([MPIEXEC, "-n", str(procs), sys.executable,
                              os.path.join(HERE, "mpi_filter.py"), src, dst, name],
                             capture_output=True, text=True, timeout=300)
        job_time = time.perf_counter() - t
        if run.returncode != 0:
            raise RuntimeError(f"MPI job failed: {run.stderr.strip()[-400:]}")
        stats = json.loads(run.stdout.strip().splitlines()[-1])
        if "error" in stats:
            raise ValueError(stats["error"])
        out = np.load(dst)
        jobs_done += 1

    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG", compress_level=1)   # fast PNG, bigger file
    stats.update(job_time=job_time, width=img.shape[1], height=img.shape[0],
                 compute_host=socket.gethostname(), filter=name)
    print(f"[compute] {name} {img.shape[1]}x{img.shape[0]} with {procs} processes "
          f"-> {stats['total_time']:.4f}s (job {job_time:.2f}s)", flush=True)
    return {"image": Binary(buf.getvalue()), "stats": stats}


def batch_start(images, names, name, procs, mode):
    """Start a batch job in the background. Returns its job id."""
    if name not in filters.PIPELINES:
        raise ValueError(f"unknown filter {name!r}")
    procs = int(procs)
    if not 2 <= procs <= MAX_PROCS:
        raise ValueError(f"batch mode needs 2..{MAX_PROCS} processes (1 master + workers)")
    if mode not in ("dynamic", "static"):
        raise ValueError("schedule must be dynamic or static")
    if not 1 <= len(images) <= MAX_BATCH or len(images) != len(names):
        raise ValueError(f"send 1..{MAX_BATCH} images")

    job_dir = tempfile.mkdtemp(prefix="batch_")
    manifest = []
    for i, (img, img_name) in enumerate(zip(images, names)):
        path = os.path.join(job_dir, f"in_{i}")
        with open(path, "wb") as f:
            f.write(img.data)
        manifest.append({"name": os.path.basename(str(img_name)) or f"image_{i + 1}", "file": f"in_{i}"})
    with open(os.path.join(job_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f)

    job_id = str(next(job_ids))
    batch_jobs[job_id] = {"id": job_id, "state": "queued", "total": len(images), "events": [],
                          "makespan": None, "error": None, "dir": job_dir, "filter": name,
                          "procs": procs, "mode": mode, "host": socket.gethostname()}
    threading.Thread(target=run_batch, args=(batch_jobs[job_id],), daemon=True).start()
    # drop the oldest finished jobs
    for old in [j for j in batch_jobs.values() if j["state"] in ("done", "error")][:-KEEP_JOBS]:
        shutil.rmtree(old["dir"], ignore_errors=True)
        batch_jobs.pop(old["id"], None)
    print(f"[compute] batch {job_id}: {len(images)} images, {procs} processes, {mode}", flush=True)
    return job_id


def run_batch(job):
    global jobs_done
    with mpi_lock:                                   # waits here while another job runs
        job["state"] = "running"
        proc = subprocess.Popen([MPIEXEC, "-n", str(job["procs"]), sys.executable,
                                 os.path.join(HERE, "mpi_batch.py"), job["dir"], job["filter"], job["mode"]],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in proc.stdout:                     # one JSON line per finished image
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event["event"] == "done":
                job["events"].append(event)
            elif event["event"] == "end":
                job["makespan"] = event["makespan"]
            elif event["event"] == "error":
                job["error"] = event["error"]
        proc.wait()
        if proc.returncode != 0 and not job["error"]:
            job["error"] = "MPI job failed: " + proc.stderr.read().strip()[-400:]
        job["state"] = "error" if job["error"] else "done"
        jobs_done += 1
    print(f"[compute] batch {job['id']} {job['state']}"
          + (f" in {job['makespan']:.2f}s" if job["makespan"] else ""), flush=True)


def _job(job_id):
    job = batch_jobs.get(str(job_id))
    if not job:
        raise ValueError("batch job not found (it may have been cleaned up)")
    return job


def batch_status(job_id, since=0):
    """Progress of a batch job. Returns only the events after `since`."""
    job = _job(job_id)
    return {k: job[k] for k in ("id", "state", "total", "makespan", "error", "filter", "procs", "mode", "host")} | {
        "done": len(job["events"]), "events": job["events"][int(since):]}


def batch_thumbs(job_id):
    job = _job(job_id)
    out = []
    for e in sorted(job["events"], key=lambda e: e["index"]):
        with open(os.path.join(job["dir"], "thumb", f"{e['index']}.jpg"), "rb") as f:
            out.append({"index": e["index"], "name": e["name"], "rank": e["rank"], "thumb": Binary(f.read())})
    return out


def batch_zip(job_id):
    job = _job(job_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:        # PNGs are already compressed
        for e in job["events"]:
            stem = os.path.splitext(e["name"])[0]
            z.write(os.path.join(job["dir"], "out", f"{e['index']}.png"),
                    f"{e['index'] + 1:02d}_{stem}_{job['filter']}.png")   # number prefix keeps names unique
    return Binary(buf.getvalue())


class ThreadedRPCServer(ThreadingMixIn, SimpleXMLRPCServer):
    daemon_threads = True


if __name__ == "__main__":
    server = ThreadedRPCServer((HOST, PORT), logRequests=False, allow_none=True)
    server.register_function(info, "info")
    server.register_function(process, "process")
    for fn in (batch_start, batch_status, batch_thumbs, batch_zip):
        server.register_function(fn, fn.__name__)
    print(f"[compute] RPC server ready on port {PORT} ({os.cpu_count()} cores)", flush=True)
    server.serve_forever()
