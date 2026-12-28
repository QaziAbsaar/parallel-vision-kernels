#!/usr/bin/env bash
# Start the compute server (RPC + MPI) and the gateway (sockets + UI) on this PC.
#   ./start.sh                      both servers here
#   ./start.sh 192.168.1.20         gateway here, compute server on another PC
cd "$(dirname "$0")"
COMPUTE_HOST=${1:-127.0.0.1}
if [ "$COMPUTE_HOST" = "127.0.0.1" ]; then
  .venv/bin/python compute_server.py &
  COMPUTE_PID=$!
  trap 'kill $COMPUTE_PID 2>/dev/null' EXIT
  sleep 1
fi
.venv/bin/python gateway.py --compute-host "$COMPUTE_HOST"
