"""Check that the MPI output is byte-for-byte equal to the serial output.

    .venv/bin/python selftest.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

import filters

HERE = os.path.dirname(os.path.abspath(__file__))
MPIEXEC = os.path.join(os.path.dirname(sys.executable), "mpiexec")

rng = np.random.default_rng(1)
img = rng.integers(0, 256, size=(53, 37, 3), dtype=np.uint8)     # odd sizes on purpose

with tempfile.TemporaryDirectory() as tmp:
    src, dst = os.path.join(tmp, "in.npy"), os.path.join(tmp, "out.npy")
    np.save(src, img)
    for name in filters.PIPELINES:
        expected = filters.serial(img, name)
        for n in (1, 2, 3, 4, 7):
            out = subprocess.run([MPIEXEC, "-n", str(n), sys.executable,
                                  os.path.join(HERE, "mpi_filter.py"), src, dst, name],
                                 capture_output=True, text=True, check=True).stdout
            stats = json.loads(out.strip().splitlines()[-1])
            got = np.load(dst)
            assert got.shape == expected.shape and np.array_equal(got, expected), (name, n)
            assert sum(w["rows"] for w in stats["workers"]) == img.shape[0]
        print(f"ok  {name:9s} matches serial with 1, 2, 3, 4, 7 processes")
# Batch mode: every image must come back filtered exactly like the serial version
from PIL import Image

with tempfile.TemporaryDirectory() as tmp:
    sizes = [(40, 30), (90, 70), (33, 51), (64, 64), (25, 80)]
    imgs, manifest = [], []
    for i, (w, h) in enumerate(sizes):
        im = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        imgs.append(im)
        Image.fromarray(im).save(os.path.join(tmp, f"in_{i}"), format="PNG")
        manifest.append({"name": f"t{i}.png", "file": f"in_{i}"})
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    for mode in ("dynamic", "static"):
        for n in (2, 3, 4):
            out = subprocess.run([MPIEXEC, "-n", str(n), sys.executable, os.path.join(HERE, "mpi_batch.py"),
                                  tmp, "pipeline", mode], capture_output=True, text=True, check=True).stdout
            done = [json.loads(l) for l in out.splitlines() if '"done"' in l]
            assert sorted(e["index"] for e in done) == list(range(len(sizes))), (mode, n)
            for i, im in enumerate(imgs):
                got = np.array(Image.open(os.path.join(tmp, "out", f"{i}.png")))
                assert np.array_equal(got, filters.serial(im, "pipeline")), (mode, n, i)
        print(f"ok  batch {mode:8s} all images correct with 2, 3, 4 processes")
print("all tests passed")
