"""End-to-end gpu-mux M1 HTTP control-plane test over the native harness.

Drives tests/native_http_mux.asm (real http_try_handle + slot_mux) through a
fixed 15-request sequence:
  status(401 noauth) -> status(200) -> create(201) -> create dup(409) ->
  create huge(507) -> PUT weights w/ sha256(200 READY) ->
  PUT bad slot(404) -> models(200 m1) -> chat by model(200) ->
  chat unknown model(404) -> embeddings(200) -> ASR(503 audio not ready) ->
  chat by X-Endpoint-Id(200) -> DELETE(200) -> status(200 FREE).
  Plus (3-endpoint phase): create ep-c(201) -> PUT slot1(200 READY) ->
  chat by X-Endpoint-Id ep-c(200), inserted after put_bad_slot.
"""
import subprocess
import sys
import unittest
from pathlib import Path

BIN = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/native_http_mux").resolve()

EXPECTED = [401, 200, 201, 409, 507, 200, 404, 201, 200, 200, 200, 200, 404, 200, 503, 200, 200, 200]
NAMES = [
    "status_noauth", "status", "create", "create_dup", "create_huge",
    "put_weights", "put_bad_slot", "create_c", "put_c", "chat_c_x_ep",
    "models", "chat_by_model",
    "chat_unknown", "embeddings", "asr_modality", "chat_by_x_ep",
    "delete", "status_after_delete",
]


class HttpMux(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = subprocess.run([BIN], stdout=subprocess.PIPE, check=True, timeout=10).stdout
        parts = out.split(b"HTTP/1.1 ")[1:]
        cls.codes = [int(p.split(b" ", 1)[0]) for p in parts]
        cls.parts = {n: p for n, p in zip(NAMES, parts)}

    def test_status_sequence(self):
        self.assertEqual(self.codes, EXPECTED)

    def test_status_body(self):
        body = self.parts["status"]
        self.assertIn(b'"total_pages_2mb":12288', body)
        self.assertIn(b'"max_slots":8', body)
        self.assertIn(b'"state":"FREE"', body)

    def test_create_and_ready(self):
        self.assertIn(b'"endpoint_id":"ep-test"', self.parts["create"])
        self.assertIn(b'"model":"m1"', self.parts["create"])
        self.assertIn(b'"state":"READY"', self.parts["put_weights"])
        self.assertIn(b'"slot_id":0', self.parts["put_weights"])

    def test_third_endpoint_ready(self):
        self.assertIn(b'"endpoint_id":"ep-c"', self.parts["create_c"])
        self.assertIn(b'"state":"READY"', self.parts["put_c"])
        self.assertIn(b'"slot_id":1', self.parts["put_c"])
        self.assertIn(b'"object":"chat.completion"', self.parts["chat_c_x_ep"])

    def test_models_lists_ready_slot(self):
        self.assertIn(b'"id":"m1"', self.parts["models"])

    def test_routing_errors(self):
        self.assertIn(b"model_not_found", self.parts["chat_unknown"])
        self.assertIn(b"audio engine not ready", self.parts["asr_modality"])

    def test_embeddings_shape(self):
        self.assertIn(b'"embedding":[0.', self.parts["embeddings"])
        self.assertIn(b'"model":"m1"', self.parts["embeddings"])

    def test_delete_frees_slot(self):
        self.assertIn(b'"state":"FREE"', self.parts["delete"])
        self.assertIn(b'"freed_pages":1', self.parts["delete"])
        self.assertIn(b'"state":"FREE"', self.parts["status_after_delete"])


if __name__ == "__main__":
    unittest.main()
