"""Gateway server: the web UI talks to this server, and it talks to the compute server.

The HTTP part is written directly on top of sockets (like Labs 5 and 6):
one thread per connected client. Jobs are forwarded to the compute
server with RPC (like Lab 7).

    .venv/bin/python gateway.py                                  # compute server on this PC
    .venv/bin/python gateway.py --compute-host 192.168.1.20      # compute server on another PC
Then open http://localhost:8080
"""
import argparse
import base64
import json
import os
import socket
import threading
import time
import xmlrpc.client
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BODY = 200 * 1024 * 1024       # 200 MB upload limit (batch uploads are base64 JSON)

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--compute-host", default="127.0.0.1")
parser.add_argument("--compute-port", type=int, default=9000)
args = parser.parse_args()
COMPUTE_URL = f"http://{args.compute_host}:{args.compute_port}/"

print_lock = threading.Lock()
clients_served = 0


def log(msg):
    with print_lock:
        print(f"[gateway {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rpc():
    # one proxy per request: ServerProxy is not safe to share between threads
    return xmlrpc.client.ServerProxy(COMPUTE_URL, allow_none=True)


def read_request(conn):
    """Read one HTTP request from the socket. Returns (method, path, headers, body)."""
    data = bytearray()
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            raise ConnectionError("client closed the connection")
        data += chunk
        if len(data) > 64 * 1024:
            raise ValueError("headers too large")
    head, body = bytes(data).split(b"\r\n\r\n", 1)
    body = bytearray(body)
    lines = head.decode("latin-1").split("\r\n")
    method, path, _ = lines[0].split(" ", 2)
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    length = int(headers.get("content-length", 0))
    if length > MAX_BODY:
        raise ValueError("upload too large (max 200 MB)")
    while len(body) < length:
        chunk = conn.recv(min(65536, length - len(body)))
        if not chunk:
            raise ConnectionError("client closed the connection")
        body += chunk          # bytearray: appending stays fast for big uploads
    return method, path, headers, bytes(body)


def send_response(conn, status, body, content_type="application/json", extra=""):
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode()
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 502: "Bad Gateway"}[status]
    header = (f"HTTP/1.1 {status} {reason}\r\n"
              f"Content-Type: {content_type}\r\n"
              f"Content-Length: {len(body)}\r\n"
              f"Cache-Control: no-store\r\n{extra}"
              f"Connection: close\r\n\r\n")
    conn.sendall(header.encode() + body)


def handle_client(conn, addr, number):
    try:
        method, path, headers, body = read_request(conn)
        url = urlparse(path)
        log(f"client #{number} {addr[0]}:{addr[1]} -> {method} {url.path} "
            f"({threading.current_thread().name})")

        if method == "GET" and url.path == "/":
            with open(os.path.join(HERE, "ui", "index.html"), "rb") as f:
                send_response(conn, 200, f.read(), "text/html; charset=utf-8")

        elif method == "GET" and url.path.startswith("/fonts/"):
            name = os.path.basename(url.path)
            path = os.path.join(HERE, "ui", "fonts", name)
            if name.endswith(".otf") and os.path.isfile(path):
                with open(path, "rb") as f:
                    send_response(conn, 200, f.read(), "font/otf")
            else:
                send_response(conn, 404, {"error": "font not found"})

        elif method == "GET" and url.path == "/api/samples/batch":
            folder = os.path.join(HERE, "samples", "batch")
            names = sorted(n for n in os.listdir(folder) if n.endswith(".jpg")) if os.path.isdir(folder) else []
            send_response(conn, 200, names)

        elif method == "GET" and url.path.startswith("/samples/batch/"):
            name = os.path.basename(url.path)
            path = os.path.join(HERE, "samples", "batch", name)
            if name.endswith(".jpg") and os.path.isfile(path):
                with open(path, "rb") as f:
                    send_response(conn, 200, f.read(), "image/jpeg")
            else:
                send_response(conn, 404, {"error": "sample not found"})

        elif method == "POST" and url.path == "/api/batch":
            req = json.loads(body or b"{}")
            images = [xmlrpc.client.Binary(base64.b64decode(im["data"])) for im in req.get("images", [])]
            names = [im.get("name", "") for im in req.get("images", [])]
            if not images:
                send_response(conn, 400, {"error": "no images uploaded"})
                return
            job = rpc().batch_start(images, names, req.get("filter", "pipeline"),
                                    int(req.get("procs", 4)), req.get("mode", "dynamic"))
            send_response(conn, 200, {"job": job})

        elif method == "GET" and url.path.startswith("/api/batch/"):
            parts = url.path.split("/")             # /api/batch/<id>[/thumbs|/zip]
            job, what = parts[3], (parts[4] if len(parts) > 4 else "")
            if what == "thumbs":
                thumbs = rpc().batch_thumbs(job)
                send_response(conn, 200, [{**t, "thumb": base64.b64encode(t["thumb"].data).decode()} for t in thumbs])
            elif what == "zip":
                data = rpc().batch_zip(job).data
                send_response(conn, 200, data, "application/zip",
                              f'Content-Disposition: attachment; filename="batch_{job}.zip"\r\n')
            else:
                since = int(parse_qs(url.query).get("since", ["0"])[0])
                send_response(conn, 200, rpc().batch_status(job, since))

        elif method == "GET" and url.path.startswith("/samples/"):
            name = os.path.basename(url.path)          # basename blocks ../ tricks
            path = os.path.join(HERE, "samples", name)
            if name.endswith(".png") and os.path.isfile(path):
                with open(path, "rb") as f:
                    send_response(conn, 200, f.read(), "image/png")
            else:
                send_response(conn, 404, {"error": "sample not found"})

        elif method == "GET" and url.path == "/api/info":
            try:
                compute = rpc().info()
                send_response(conn, 200, {"online": True, "compute": compute,
                                          "compute_url": COMPUTE_URL,
                                          "gateway": socket.gethostname(),
                                          "clients_served": clients_served})
            except OSError as err:
                send_response(conn, 200, {"online": False, "compute_url": COMPUTE_URL,
                                          "error": str(err)})

        elif method == "POST" and url.path == "/api/process":
            q = parse_qs(url.query)
            name = q.get("filter", ["pipeline"])[0]
            procs = int(q.get("procs", ["1"])[0])
            if not body:
                send_response(conn, 400, {"error": "no image uploaded"})
                return
            t = time.perf_counter()
            reply = rpc().process(xmlrpc.client.Binary(body), name, procs)
            reply["stats"]["round_trip"] = time.perf_counter() - t
            send_response(conn, 200, {
                "image": base64.b64encode(reply["image"].data).decode(),
                "stats": reply["stats"],
            })
        else:
            send_response(conn, 404, {"error": "not found"})

    except xmlrpc.client.Fault as err:
        msg = err.faultString.split(":", 1)[-1]
        log(f"client #{number}: compute server error: {msg}")
        send_response(conn, 400, {"error": msg})
    except (ValueError, KeyError, ConnectionError) as err:      # bad request or client left
        log(f"client #{number}: {err}")
        try:
            send_response(conn, 400, {"error": str(err)})
        except OSError:
            pass
    except (OSError, xmlrpc.client.Error) as err:      # compute server down
        log(f"client #{number}: {err}")
        try:
            send_response(conn, 502, {"error": f"compute server not reachable at {COMPUTE_URL}"})
        except OSError:
            pass
    finally:
        conn.close()


def main():
    global clients_served
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", args.port))
    server.listen(20)
    log(f"listening on port {args.port}, compute server = {COMPUTE_URL}")
    log(f"open http://localhost:{args.port} in a browser")
    while True:
        conn, addr = server.accept()
        clients_served += 1
        threading.Thread(target=handle_client, args=(conn, addr, clients_served),
                         daemon=True).start()          # new thread per client


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("stopped")
