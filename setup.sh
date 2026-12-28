#!/usr/bin/env bash
# One-time setup: creates .venv with mpi4py + MPICH (no sudo needed) and the test images.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python make_samples.py
.venv/bin/python selftest.py
