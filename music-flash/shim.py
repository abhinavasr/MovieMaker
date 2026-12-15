"""ACE Music V1 Flash on demand, for the studio's optional "flash" music model (2026-12-13).

Flash keeps all three of its models on the GPU while it runs (16.5 GB measured on the 4090:
vLLM BF16 LM + DiT + decoder), but the studio shares the card with WIS, which starts the
moment a music job ends. So the engine must only exist while a Flash song is being made:

  POST /start   start `acemusic serve` if it is not running and wait until it is ready
                (~41 s with the compile caches in $HOME warm; ~2.5 min the very first time)
  POST /stop    shut it down and wait until the process has gone (the card is free again)
  GET  /health  {"engine": stopped|starting|ready|stopping, ...}
  /api/...      passed through to the engine (it only listens on 127.0.0.1 in here)

The studio's music job calls /start, makes the song through /api, then /stop -- unless the
next queued job is also a Flash song. As a safety net, a ready engine that has had no
request for IDLE_STOP_S stops itself, so a studio crash can never leave 16.5 GB on the card.
Stdlib only: it runs on the engine image's own interpreter.
"""
import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN = int(os.getenv("FLASH_SHIM_PORT", "8002"))
UP = int(os.getenv("FLASH_ENGINE_PORT", "23765"))
IDLE_STOP_S = int(os.getenv("FLASH_IDLE_STOP_S", "180"))
START_TIMEOUT_S = int(os.getenv("FLASH_START_TIMEOUT_S", "480"))
CMD = ["acemusic", "serve", "--models", os.getenv("FLASH_MODELS", "/models"),
       "--out", os.getenv("FLASH_OUT", "/data/out"), "--port", str(UP)]
LOG = os.getenv("FLASH_ENGINE_LOG", "/data/engine.log")


class Engine:
    def __init__(self):
        self.proc = None
        self.state = "stopped"
        self.error = ""
        self.last_used = time.time()
        self.lock = threading.Lock()

    def _info(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{UP}/api/info", timeout=5) as r:
            return json.load(r)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        with self.lock:
            self.last_used = time.time()
            if self.alive() and self.state == "ready":
                return
            if not self.alive():
                self.state, self.error = "starting", ""
                log = open(LOG, "ab")
                self.proc = subprocess.Popen(CMD, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
            deadline = time.time() + START_TIMEOUT_S
            while time.time() < deadline:
                if not self.alive():
                    self.state = "stopped"
                    self.error = f"the engine exited while starting: {_tail()}"
                    raise RuntimeError(self.error)
                try:
                    info = self._info()
                    if info.get("readiness") == "ready":
                        self.state, self.last_used = "ready", time.time()
                        return
                    if info.get("readiness") == "failed":
                        self.error = f"the engine failed to load its models: {_tail()}"
                        break
                except (urllib.error.URLError, OSError, ValueError):
                    pass
                time.sleep(2)
            self.error = self.error or f"the engine was not ready after {START_TIMEOUT_S} s"
        self.stop()
        raise RuntimeError(self.error)

    def stop(self):
        with self.lock:
            if not self.alive():
                self.proc, self.state = None, "stopped"
                return
            self.state = "stopping"
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{UP}/api/shutdown", data=b"{}",
                                             method="POST",
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10).read()
            except (urllib.error.URLError, OSError):
                pass
            for sig, wait in ((None, 60), (signal.SIGTERM, 20), (signal.SIGKILL, 10)):
                if sig is not None and self.alive():
                    try:
                        os.killpg(self.proc.pid, sig)       # the engine's worker processes too
                    except ProcessLookupError:
                        pass
                try:
                    self.proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
            # Its vLLM/PyTorch workers run in the same process group; make sure none is left.
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc, self.state = None, "stopped"

    def busy(self):
        try:
            info = self._info()
            return bool(info.get("busy") or info.get("running") or info.get("queued"))
        except (urllib.error.URLError, OSError, ValueError):
            return False


ENGINE = Engine()


def _tail(n=600):
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "replace").strip().replace("\n", " | ")
    except OSError:
        return ""


def _watch():
    while True:
        time.sleep(15)
        if ENGINE.state == "ready" and time.time() - ENGINE.last_used > IDLE_STOP_S \
                and not ENGINE.busy():
            print(f"[flash] idle {IDLE_STOP_S}s; stopping the engine to free the GPU", flush=True)
            ENGINE.stop()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _proxy(self, method):
        if ENGINE.state != "ready" or not ENGINE.alive():
            return self._send(409, {"error": "the Flash engine is not running; POST /start first"})
        ENGINE.last_used = time.time()
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        req = urllib.request.Request(f"http://127.0.0.1:{UP}{self.path}", data=body, method=method,
                                     headers={"Content-Type": self.headers.get("Content-Type")
                                              or "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                self._send(r.status, r.read(), r.headers.get("Content-Type") or "application/octet-stream")
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read(), e.headers.get("Content-Type") or "application/json")
        except (urllib.error.URLError, OSError) as e:
            self._send(502, {"error": f"the Flash engine did not answer: {e}"})
        ENGINE.last_used = time.time()

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"engine": ENGINE.state, "error": ENGINE.error,
                                    "idle_s": round(time.time() - ENGINE.last_used)})
        if self.path.startswith("/api/"):
            return self._proxy("GET")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/start":
            try:
                ENGINE.start()
                return self._send(200, {"engine": ENGINE.state})
            except RuntimeError as e:
                return self._send(503, {"error": str(e)})
        if self.path == "/stop":
            ENGINE.stop()
            return self._send(200, {"engine": ENGINE.state})
        if self.path.startswith("/api/"):
            return self._proxy("POST")
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    threading.Thread(target=_watch, daemon=True).start()
    print(f"[flash] shim on :{LISTEN}; engine starts on demand ({' '.join(CMD)})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", LISTEN), Handler).serve_forever()
