"""Bench console: a dependency-free web page served from the Pi (http://<pi-address>:8080).

The control loop runs in a background thread; this server only reads snapshots and forwards
operator actions (declare, approve, kill switch, lineman move, accept learner flags, lose the next
lift command for a test). No internet, CDN or framework is needed, so it works on a lab network.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)


def _clean(o):
    """JSON for browsers: no NaN/Infinity, numpy scalars as Python numbers."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def make_handler(ctrl):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(_clean(body), default=_json_default, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self._send(200, ctrl.snapshot())
            if self.path == "/api/summary":
                return self._send(200, ctrl.summary())
            self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            try:
                if self.path == "/api/declare":
                    ctrl.declare(float(body["cut"]) / 100.0, body["start"], body["end"], by=body.get("by", "operator-1"))
                elif self.path == "/api/approve":
                    ok = ctrl.approve(by=body.get("by", "operator-2"))
                    return self._send(200, {"ok": ok})
                elif self.path == "/api/kill":
                    ctrl.kill(by=body.get("by", "operator"))
                elif self.path == "/api/move":
                    ctrl.lineman_move(body["home"], body["phase"])
                elif self.path == "/api/apply_advice":
                    return self._send(200, {"applied": ctrl.apply_advice()})
                elif self.path == "/api/accept_flags":
                    return self._send(200, {"accepted": ctrl.accept_learner_flags()})
                elif self.path == "/api/drop":
                    ctrl.drop_next(body["home"], body.get("kind", "lift"), int(body.get("n", 1)))
                else:
                    return self._send(404, {"error": "not found"})
            except (KeyError, ValueError) as e:
                return self._send(400, {"error": str(e)})
            self._send(200, {"ok": True})

    return H


def serve(ctrl, port: int = 8080, host: str = "0.0.0.0"):
    srv = ThreadingHTTPServer((host, port), make_handler(ctrl))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv
