from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import wave

from gpu_mux.backends import build_worker_launch
from gpu_mux.backends.runners import _make_wav_bytes
from gpu_mux.catalog import DL_CATALOG_DOMAINS, build_model_spec
from gpu_mux.cli import main as cli_main
from gpu_mux.contracts import LeasePolicy
from gpu_mux.probe import PhysicalGpuInfo, allocate_free_port, check_nvrm_abi_compatible
from gpu_mux.server import create_http_server
from gpu_mux.supervisor import GpuMuxSupervisor


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as he:
        return he.code, dict(he.headers), he.read()


class MultimodalMuxIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gpu0 = PhysicalGpuInfo(
            index=0,
            vendor="nvidia",
            arch_family="ampere",
            model="NVIDIA GeForce RTX 3090",
            compute_cap="8.6",
            vram_mb=24576,
            pcie_addr="0000:01:00.0",
            used_vram_mb=0,
            free_vram_mb=24576,
        )
        self.sup = GpuMuxSupervisor(
            node_id="test-node",
            policy=LeasePolicy(
                enable_cpu_first=False,
                baremetal_system_reserve_mb=1024,
                default_max_slots_per_lease=8,
            ),
            synthetic_gpus=[self.gpu0],
            default_engine="mock",
            ready_timeout_sec=15.0,
        )
        self.port = allocate_free_port("127.0.0.1")
        self.srv = create_http_server(self.sup, host="127.0.0.1", port=self.port, admin_token="secret-tok")
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"
        self.auth = {"Authorization": "Bearer secret-tok", "Content-Type": "application/json"}

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.sup.shutdown()

    def test_catalog_covers_all_eight_domains_and_tiers(self) -> None:
        self.assertEqual(len(DL_CATALOG_DOMAINS), 8)
        s_70b = build_model_spec("Qwen/Qwen3-72B-Instruct")
        self.assertEqual(s_70b.min_gpus, 2)
        s_flux = build_model_spec("black-forest-labs/FLUX.1-schnell")
        self.assertEqual(s_flux.pipeline_tag, "text-to-image")
        self.assertEqual(s_flux.artifact_format, "diffusers")

    def test_eight_concurrent_domains_on_single_gpu_and_openai_routes(self) -> None:
        specs = [
            ("ep-chat", "Qwen/Qwen3-0.6B", "llm-chat", "safetensors"),
            ("ep-code", "Qwen/Qwen2.5-Coder-1.5B", "code", "gguf"),
            ("ep-vlm", "Qwen/Qwen2.5-VL-3B", "vlm", "safetensors"),
            ("ep-ocr", "ds4sd/SmolDocling-256M", "ocr", "safetensors"),
            ("ep-emb", "google/embeddinggemma-300m", "embeddings", "gguf"),
            ("ep-asr", "facebook/wav2vec2-base", "asr", "safetensors"),
            ("ep-tts", "hexgrad/Kokoro-82M", "tts", "safetensors"),
            ("ep-img", "black-forest-labs/FLUX.1-schnell", "image-gen", "diffusers"),
        ]
        for eid, model, dom, fmt in specs:
            code, _, raw = _http_req(
                f"{self.base}/admin/endpoints",
                method="POST",
                body=json.dumps(
                    {
                        "endpoint_id": eid,
                        "model": model,
                        "pipeline_tag": dom,
                        "artifact_format": fmt,
                        "vram_quota_bytes": 2048 * 1024 * 1024,
                        "engine_id": "mock",
                    }
                ).encode("utf-8"),
                headers=self.auth,
            )
            self.assertEqual(code, 201, raw.decode())

        code, _, raw = _http_req(f"{self.base}/admin/status", headers=self.auth)
        self.assertEqual(code, 200)
        st = json.loads(raw.decode())
        self.assertEqual(len(st["leases"]), 1)
        self.assertEqual(st["leases"][0]["slot_count"], 8)
        self.assertEqual(len({s["worker_pid"] for s in st["slots"]}), 8)

        # 1. Chat JSON + SSE stream + VLM image_url
        c_code, hdrs, c_raw = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            body=json.dumps({"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(c_code, 200)
        self.assertEqual(hdrs.get("X-Gpu-Mux-Endpoint"), "ep-chat")
        self.assertIn("Qwen3-0.6B", json.loads(c_raw.decode())["choices"][0]["message"]["content"])

        s_code, s_hdrs, s_raw = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            body=json.dumps(
                {"model": "Qwen/Qwen2.5-Coder-1.5B", "stream": True, "messages": [{"role": "user", "content": "def f():"}]}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(s_code, 200)
        self.assertIn("text/event-stream", s_hdrs.get("Content-Type", ""))
        self.assertIn(b"data: [DONE]", s_raw)

        # 2. Embeddings
        e_code, _, e_raw = _http_req(
            f"{self.base}/v1/embeddings",
            method="POST",
            body=json.dumps({"model": "google/embeddinggemma-300m", "input": ["a", "b"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(e_code, 200)
        self.assertEqual(len(json.loads(e_raw.decode())["data"]), 2)

        # 3. TTS -> WAV -> ASR multipart round-trip
        t_code, t_hdrs, wav_bytes = _http_req(
            f"{self.base}/v1/audio/speech",
            method="POST",
            body=json.dumps({"model": "hexgrad/Kokoro-82M", "input": "hola"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(t_code, 200)
        self.assertEqual(t_hdrs.get("Content-Type"), "audio/wav")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)

        boundary = "----GpuMuxTestBoundary"
        mp_body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nfacebook/wav2vec2-base\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + _make_wav_bytes([0.1] * 800) + f"\r\n--{boundary}--\r\n".encode()
        a_code, _, a_raw = _http_req(
            f"{self.base}/v1/audio/transcriptions",
            method="POST",
            body=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(a_code, 200)
        self.assertIn("wav2vec2-base", json.loads(a_raw.decode())["text"])

        # 4. Image generation -> PNG
        i_code, _, i_raw = _http_req(
            f"{self.base}/v1/images/generations",
            method="POST",
            body=json.dumps({"model": "black-forest-labs/FLUX.1-schnell", "prompt": "gpu rack"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(i_code, 200)
        png = base64.b64decode(json.loads(i_raw.decode())["data"][0]["b64_json"])
        self.assertTrue(png.startswith(b"\x89PNG"))

        # 5. Hot-delete one slot without interrupting siblings
        d_code, _, _ = _http_req(f"{self.base}/admin/endpoints/ep-img", method="DELETE", headers=self.auth)
        self.assertEqual(d_code, 200)
        m_code, _, m_raw = _http_req(f"{self.base}/v1/models")
        self.assertEqual(m_code, 200)
        self.assertEqual(len(json.loads(m_raw.decode())["data"]), 7)

    def test_http_put_weights_sha256_verification_and_activation(self) -> None:
        code, _, raw = _http_req(
            f"{self.base}/admin/endpoints",
            method="POST",
            body=json.dumps(
                {
                    "endpoint_id": "ep-staged",
                    "model": "custom/tiny-gguf",
                    "source_type": "http-put",
                    "artifact_format": "gguf",
                    "vram_quota_bytes": 1024 * 1024 * 1024,
                    "engine_id": "mock",
                }
            ).encode(),
            headers=self.auth,
        )
        self.assertEqual(code, 201)
        slot_doc = json.loads(raw.decode())
        self.assertEqual(slot_doc["state"], "ALLOCATED")

        blob = b"GGUF-WEIGHTS-PAYLOAD"
        good_sha = hashlib.sha256(blob).hexdigest()

        bad_code, _, _ = _http_req(
            f"{self.base}/admin/slots/{slot_doc['slot_id']}/weights",
            method="PUT",
            body=blob,
            headers={"Authorization": "Bearer secret-tok", "X-Expected-Sha256": "0" * 64},
        )
        self.assertEqual(bad_code, 422)

        ok_code, _, ok_raw = _http_req(
            f"{self.base}/admin/slots/{slot_doc['slot_id']}/weights",
            method="PUT",
            body=blob,
            headers={"Authorization": "Bearer secret-tok", "X-Expected-Sha256": good_sha},
        )
        self.assertEqual(ok_code, 200)
        self.assertEqual(json.loads(ok_raw.decode())["state"], "READY")

    def test_nvrm_abi_gate_blocks_incompatible_asm_gpu_engine(self) -> None:
        with patch("gpu_mux.probe.detect_nvidia_driver_version", return_value="590.48.01"):
            ok, msg = check_nvrm_abi_compatible("570.124.06")
            self.assertFalse(ok)
            self.assertIn("mismatch", msg)
            with self.assertRaises(RuntimeError):
                build_worker_launch(
                    slot_id=0,
                    endpoint_id="ep-asm",
                    model_id="qwen3-0.6b-asm",
                    source_uri="/tmp/qwen.asmbin",
                    mmproj_uri="",
                    pipeline_tag="text-generation",
                    artifact_format="asmbin",
                    port=19999,
                    gpu_indices=(0,),
                    vram_quota_mb=2048,
                    total_gpu_vram_mb=24576,
                    requested_engine="llm-asm-linux-nvrm",
                )

    def test_cli_plan_packs_multiple_models_onto_single_gpu(self) -> None:
        buf = io.StringIO()
        with patch("gpu_mux.cli.discover_host_gpus", return_value=[]), patch.object(sys, "stdout", buf):
            rc = cli_main(
                [
                    "plan",
                    "--models",
                    "Qwen/Qwen3-0.6B:llm-chat,google/embeddinggemma-300m:embeddings,facebook/wav2vec2-base:asr",
                    "--synthetic-vram-mb",
                    "24576",
                ]
            )
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(len(out["placements"]), 3)
        self.assertEqual(out["placements"][0]["action"], "boot_lease")
        self.assertEqual(out["placements"][1]["action"], "reuse_lease")
        self.assertEqual(out["placements"][2]["action"], "reuse_lease")

    def test_heterogeneous_sub_engines_share_baremetal_mux_gpu_lease(self) -> None:
        from gpu_mux.catalog import BaremetalEngineRegistry, HostNodeView, build_model_spec
        from gpu_mux.contracts import LeasePolicy
        from gpu_mux.planner import BestFitLeasePlanner

        reg = BaremetalEngineRegistry()
        planner = BestFitLeasePlanner(reg, LeasePolicy(enable_cpu_first=False))
        node = HostNodeView(
            node_id="node-0",
            accelerators=(self.gpu0,),
        )
        m_gguf = build_model_spec("google/embeddinggemma-2", artifact_format="gguf", pipeline_tag="feature-extraction", vram_quota_bytes=2500 * 1024 * 1024)
        p1 = planner.plan_endpoint("ep-1", m_gguf, [node], active_leases=[], requested_engine="auto")
        self.assertEqual(p1.action, "boot_lease")
        self.assertEqual(p1.engine_id, "baremetal-mux")
        assert p1.lease is not None
        ready_lease = p1.lease.__class__(**{**p1.lease.__dict__, "state": "READY"})

        m_st = build_model_spec("Qwen/Qwen3-0.6B", artifact_format="safetensors", pipeline_tag="text-generation", vram_quota_bytes=3000 * 1024 * 1024)
        p2 = planner.plan_endpoint("ep-2", m_st, [node], active_leases=[ready_lease], requested_engine="transformers")
        self.assertEqual(p2.action, "reuse_lease")
        assert p2.lease is not None

        m_vllm = build_model_spec("Qwen/Qwen3-0.6B-code", artifact_format="safetensors", pipeline_tag="code-generation", vram_quota_bytes=5500 * 1024 * 1024)
        p3 = planner.plan_endpoint("ep-3", m_vllm, [node], active_leases=[p2.lease], requested_engine="vllm")
        self.assertEqual(p3.action, "reuse_lease")

    def test_admission_507_insufficient_vram_and_uuid_pinning(self) -> None:
        code, _, raw = _http_req(
            f"{self.base}/admin/endpoints",
            method="POST",
            body=json.dumps(
                {
                    "endpoint_id": "ep-huge",
                    "model_id": "Qwen/Qwen3-70B",
                    "pipeline_tag": "text-generation",
                    "artifact_format": "safetensors",
                    "vram_mb": 40000,
                }
            ).encode(),
            headers=self.auth,
        )
        self.assertEqual(code, 507)
        err = json.loads(raw.decode())
        self.assertIn("reasons", err)

        spec_uuid = build_worker_launch(
            slot_id=0,
            endpoint_id="ep-u",
            model_id="Qwen/Qwen3-0.6B",
            source_uri="/tmp/m",
            mmproj_uri="",
            pipeline_tag="text-generation",
            artifact_format="safetensors",
            port=19998,
            gpu_indices=(2,),
            gpu_uuids=("GPU-139a3adc-1e5c-9f00-a7ec-72ba0c879d41",),
            vram_quota_mb=2048,
            total_gpu_vram_mb=24576,
            requested_engine="transformers",
        )
        self.assertEqual(spec_uuid.env["CUDA_VISIBLE_DEVICES"], "GPU-139a3adc-1e5c-9f00-a7ec-72ba0c879d41")


if __name__ == "__main__":
    unittest.main()
