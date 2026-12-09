"""OpenAI-compatible per-slot HTTP worker serving all dl-catalog modalities."""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import time
from typing import Any

from .runners import SlotInferenceRunner


def _extract_multipart_file(raw: bytes, content_type: str) -> tuple[bytes, dict[str, str]]:
    fields: dict[str, str] = {}
    file_bytes: bytes | None = None
    m = re.search(r"boundary=([^;\s]+)", content_type)
    if not m:
        return raw, fields
    boundary = m.group(1).strip('"').encode("utf-8")
    for part in raw.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        hdr, body = part.split(b"\r\n\r\n", 1)
        body = body[:-2] if body.endswith(b"\r\n") else body
        hdr_text = hdr.decode("utf-8", errors="ignore")
        if "filename=" in hdr_text:
            file_bytes = body
        else:
            nm = re.search(r'name="([^"]+)"', hdr_text)
            if nm:
                fields[nm.group(1)] = body.decode("utf-8", errors="ignore").strip()
    return (file_bytes if file_bytes is not None else raw), fields


class WorkerHttpHandler(BaseHTTPRequestHandler):
    runner: SlotInferenceRunner

    def log_message(self, fmt: str, *args: Any) -> None:
        return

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
        if path == "/health":
            info = self.runner.runtime_telemetry()
            info.update(
                {
                    "status": "ok",
                    "model": self.runner.model_id,
                    "pipeline_tag": self.runner.pipeline_tag,
                }
            )
            self._send_json(200, info)
            return
        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.runner.model_id,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "gpu-mux",
                            "pipeline_tag": self.runner.pipeline_tag,
                        }
                    ],
                },
            )
            return
        self._send_json(404, {"error": f"unknown path {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        raw = self._read_body()
        ctype = self.headers.get("Content-Type", "")
        try:
            if path == "/v1/chat/completions":
                req = json.loads(raw.decode("utf-8") or "{}")
                msgs = req.get("messages") or [{"role": "user", "content": req.get("prompt", "")}]
                max_tok = int(req.get("max_tokens") or 128)
                text = self.runner.chat(msgs, max_tokens=max_tok)
                now = int(time.time())
                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    chunk = {
                        "id": f"chatcmpl-{now}",
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": self.runner.model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{now}",
                        "object": "chat.completion",
                        "created": now,
                        "model": self.runner.model_id,
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                        ],
                    },
                )
                return

            if path == "/v1/embeddings":
                req = json.loads(raw.decode("utf-8") or "{}")
                inp = req.get("input", "")
                texts = inp if isinstance(inp, list) else [str(inp)]
                vecs = self.runner.embed([str(t) for t in texts])
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "model": self.runner.model_id,
                        "data": [
                            {"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)
                        ],
                    },
                )
                return

            if path == "/v1/audio/transcriptions":
                lang = "en"
                if "multipart/form-data" in ctype:
                    audio_bytes, fields = _extract_multipart_file(raw, ctype)
                    lang = fields.get("language", "en") or "en"
                else:
                    req = json.loads(raw.decode("utf-8") or "{}")
                    audio_bytes = base64.b64decode(req.get("audio_b64", ""))
                    lang = str(req.get("language", "en") or "en")
                text = self.runner.transcribe(audio_bytes, language=lang)
                self._send_json(200, {"text": text, "model": self.runner.model_id})
                return

            if path == "/v1/audio/speech":
                req = json.loads(raw.decode("utf-8") or "{}")
                wav = self.runner.speech(str(req.get("input", "hello")))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.end_headers()
                self.wfile.write(wav)
                return

            if path == "/v1/images/generations":
                req = json.loads(raw.decode("utf-8") or "{}")
                b64 = self.runner.image(str(req.get("prompt", "")))
                self._send_json(200, {"created": int(time.time()), "data": [{"b64_json": b64}]})
                return

            self._send_json(404, {"error": f"unsupported route {path}"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


class _ReuseWorkerServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main(argv: list[str] | None = None) -> int:
    import signal
    import threading

    p = argparse.ArgumentParser(description="gpu-mux per-slot multimodal worker")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--source-uri", default="")
    p.add_argument("--pipeline-tag", default="text-generation")
    p.add_argument("--artifact-format", default="safetensors")
    p.add_argument("--vram-quota-mb", type=int, default=2048)
    p.add_argument("--total-gpu-vram-mb", type=int, default=24576)
    p.add_argument("--mode", default="real")
    args = p.parse_args(argv)

    runner = SlotInferenceRunner(
        model_id=args.model_id,
        source_uri=args.source_uri,
        pipeline_tag=args.pipeline_tag,
        artifact_format=args.artifact_format,
        vram_quota_mb=args.vram_quota_mb,
        total_gpu_vram_mb=args.total_gpu_vram_mb,
        mode=args.mode,
    )
    handler_cls = type("BoundWorkerHandler", (WorkerHttpHandler,), {"runner": runner})
    srv = _ReuseWorkerServer((args.host, args.port), handler_cls)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
