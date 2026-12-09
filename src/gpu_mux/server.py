"""Zero-dependency HTTP control-plane (/admin/*) and OpenAI router (/v1/*)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from typing import Any, Optional
import urllib.error
import urllib.request

from .contracts import LeaseNotEligible
from .supervisor import GpuMuxSupervisor

ROUTE_DEFAULT_PIPELINE: dict[str, str] = {
    "/v1/embeddings": "feature-extraction",
    "/v1/audio/transcriptions": "automatic-speech-recognition",
    "/v1/audio/speech": "text-to-speech",
    "/v1/images/generations": "text-to-image",
}


class GpuMuxHttpHandler(BaseHTTPRequestHandler):
    supervisor: GpuMuxSupervisor
    admin_token: str = ""

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _check_admin_auth(self) -> bool:
        if not self.admin_token:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {self.admin_token}":
            return True
        self._send_json(401, {"error": "unauthorized"})
        return False

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(n) if n > 0 else b""

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/admin/health"):
            self._send_json(200, {"status": "ok", "service": "gpu-mux"})
            return
        if path == "/admin/status":
            if not self._check_admin_auth():
                return
            self._send_json(200, self.supervisor.status_snapshot())
            return
        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": self.supervisor.list_models()})
            return
        self._send_json(404, {"error": f"unknown route {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        raw = self._read_body()
        if path == "/admin/endpoints":
            if not self._check_admin_auth():
                return
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
                slot_doc = self.supervisor.create_endpoint(payload)
                self._send_json(201, slot_doc)
            except KeyError as exc:
                self._send_json(400, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(409, {"error": str(exc)})
            except LeaseNotEligible as exc:
                self._send_json(507, {"error": str(exc), "reasons": exc.reasons})
            except Exception as exc:
                msg = str(exc)
                code = 507 if "No eligible" in msg or "quota" in msg else 500
                self._send_json(code, {"error": msg})
            return

        if path.startswith("/v1/"):
            self._proxy_v1(path, raw)
            return

        self._send_json(404, {"error": f"unknown route {path}"})

    def do_PUT(self) -> None:
        path = self.path.split("?", 1)[0]
        m = re.match(r"^/admin/slots/([^/]+)/weights$", path)
        if not m:
            self._send_json(404, {"error": f"unknown route {path}"})
            return
        if not self._check_admin_auth():
            return
        raw = self._read_body()
        sha = self.headers.get("X-Expected-Sha256", "")
        key: int | str = int(m.group(1)) if m.group(1).isdigit() else m.group(1)
        try:
            doc = self.supervisor.upload_slot_weights(key, raw, expected_sha256=sha)
            self._send_json(200, doc)
        except KeyError as exc:
            self._send_json(404, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(422, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def do_DELETE(self) -> None:
        path = self.path.split("?", 1)[0]
        m = re.match(r"^/admin/endpoints/([^/]+)$", path)
        if not m:
            self._send_json(404, {"error": f"unknown route {path}"})
            return
        if not self._check_admin_auth():
            return
        try:
            res = self.supervisor.delete_endpoint(m.group(1))
            self._send_json(200, res)
        except KeyError as exc:
            self._send_json(404, {"error": str(exc)})

    def _proxy_v1(self, path: str, raw: bytes) -> None:
        endpoint_hdr = self.headers.get("X-Endpoint-Id", "").strip()
        ctype = self.headers.get("Content-Type", "application/json")
        model_id = ""
        if "application/json" in ctype and raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
                model_id = str(parsed.get("model") or "")
            except Exception:
                pass
        elif "multipart/form-data" in ctype and b'name="model"' in raw:
            m = re.search(rb'name="model"\r\n\r\n([^\r\n]+)', raw)
            if m:
                model_id = m.group(1).decode("utf-8", errors="replace").strip()

        pipe_hint = ROUTE_DEFAULT_PIPELINE.get(path, "")
        mw, code, reason = self.supervisor.resolve_ready_worker(
            endpoint_id=endpoint_hdr, model_id=model_id, pipeline_tag=pipe_hint
        )
        if mw is None:
            self._send_json(code, {"error": reason})
            return

        target_url = f"http://{self.supervisor.worker_host}:{mw.slot.backend_port}{self.path}"
        req = urllib.request.Request(
            target_url,
            data=raw,
            method="POST",
            headers={"Content-Type": ctype},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as up:
                up_ct = up.headers.get("Content-Type", "application/json")
                self.send_response(up.status)
                self.send_header("Content-Type", up_ct)
                self.send_header("X-Gpu-Mux-Endpoint", mw.slot.endpoint_id)
                self.send_header("X-Gpu-Mux-Slot", str(mw.slot.slot_id))
                if "text/event-stream" in up_ct:
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    while True:
                        chunk = up.readline()
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return
                body = up.read()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        except urllib.error.HTTPError as he:
            err_body = he.read()
            self.send_response(he.code)
            self.send_header("Content-Type", he.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)
        except Exception as exc:
            self._send_json(502, {"error": f"upstream worker error: {exc}"})


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_http_server(
    supervisor: GpuMuxSupervisor,
    *,
    host: str = "0.0.0.0",
    port: int = 18080,
    admin_token: Optional[str] = None,
) -> ThreadingHTTPServer:
    tok = admin_token if admin_token is not None else os.environ.get("GPU_MUX_ADMIN_TOKEN", "")
    handler_cls = type(
        "BoundGpuMuxHandler",
        (GpuMuxHttpHandler,),
        {"supervisor": supervisor, "admin_token": tok},
    )
    return _ReuseThreadingHTTPServer((host, port), handler_cls)
