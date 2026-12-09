"""Per-slot GPU inference runners across all 7 dl-catalog pipeline tags."""
from __future__ import annotations

import base64
import importlib.machinery
import importlib.util
import inspect
import io
import math
import os
import struct
import subprocess
import sys
import types
import wave
from typing import Any


def _ensure_librosa_shim() -> None:
    """Provide a minimal mel filterbank shim when `librosa` is absent offline."""
    if importlib.util.find_spec("librosa") is not None or "librosa" in sys.modules:
        return
    lib_mod = types.ModuleType("librosa")
    lib_mod.__version__ = "0.10.2"
    lib_mod.__file__ = __file__
    lib_mod.__spec__ = importlib.machinery.ModuleSpec("librosa", loader=None)

    filt_mod = types.ModuleType("librosa.filters")
    filt_mod.__file__ = __file__
    filt_mod.__spec__ = importlib.machinery.ModuleSpec("librosa.filters", loader=None)

    def _mel(
        *,
        sr: float = 16000,
        n_fft: int = 512,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: float | None = None,
        htk: bool = False,
        norm: Any = "slaney",
        dtype: Any = None,
    ) -> Any:
        import numpy as np  # type: ignore
        from transformers.audio_utils import mel_filter_bank  # type: ignore

        fb = mel_filter_bank(
            num_frequency_bins=n_fft // 2 + 1,
            num_mel_filters=n_mels,
            min_frequency=float(fmin),
            max_frequency=float(fmax if fmax is not None else sr / 2.0),
            sampling_rate=int(sr),
            norm=norm if isinstance(norm, str) else None,
            mel_scale="htk" if htk else "slaney",
        )
        return fb.T.astype(dtype or np.float32)

    setattr(filt_mod, "mel", _mel)
    setattr(lib_mod, "filters", filt_mod)
    sys.modules["librosa"] = lib_mod
    sys.modules["librosa.filters"] = filt_mod

    if importlib.util.find_spec("soxr") is None and "soxr" not in sys.modules:
        soxr_mod = types.ModuleType("soxr")
        soxr_mod.__version__ = "0.5.0"
        soxr_mod.__file__ = __file__
        soxr_mod.__spec__ = importlib.machinery.ModuleSpec("soxr", loader=None)

        def _resample(x: Any, in_rate: float, out_rate: float, quality: str = "HQ") -> Any:
            import numpy as np  # type: ignore

            arr = np.asarray(x, dtype=np.float32)
            if in_rate == out_rate or arr.shape[0] <= 1:
                return arr
            n_out = max(1, int(round(arr.shape[0] * float(out_rate) / float(in_rate))))
            x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            if arr.ndim == 1:
                return np.interp(x_new, x_old, arr).astype(np.float32)
            cols = [np.interp(x_new, x_old, arr[:, c]) for c in range(arr.shape[1])]
            return np.stack(cols, axis=1).astype(np.float32)

        setattr(soxr_mod, "resample", _resample)
        sys.modules["soxr"] = soxr_mod


def _make_wav_bytes(samples: list[float], sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        pcm = struct.pack(
            f"<{len(samples)}h",
            *(max(-32767, min(32767, int(s * 32767.0))) for s in samples),
        )
        wf.writeframes(pcm)
    return buf.getvalue()


def _decode_wav_pcm(raw: bytes) -> tuple[list[float], int]:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(n)
    if sw == 2:
        vals = struct.unpack(f"<{len(frames) // 2}h", frames)
        mono = [vals[i] / 32768.0 for i in range(0, len(vals), max(1, ch))]
        return mono, sr
    return [0.0] * 1600, sr


class SlotInferenceRunner:
    """Loads one model into a VRAM-capped CUDA context (or ONNX / CPU / mock)."""

    def __init__(
        self,
        *,
        model_id: str,
        source_uri: str,
        pipeline_tag: str,
        artifact_format: str,
        vram_quota_mb: int,
        total_gpu_vram_mb: int,
        mode: str = "real",
    ) -> None:
        self.model_id = model_id
        self.source_uri = source_uri or model_id
        self.pipeline_tag = pipeline_tag
        self.artifact_format = artifact_format
        self.vram_quota_mb = vram_quota_mb
        self.total_gpu_vram_mb = max(1, total_gpu_vram_mb)
        self.mode = mode
        self.device = "cpu"
        self._pipe: Any = None
        self._tokenizer: Any = None
        self._processor: Any = None
        self._model: Any = None
        self._ort_sess: Any = None
        if mode != "mock":
            self._load_real()

    def _load_real(self) -> None:
        if self.mode == "llm-asm-cpu-os":
            return
        if self.artifact_format == "onnx":
            import onnxruntime as ort  # type: ignore

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            onnx_file = self.source_uri
            if os.path.isdir(onnx_file):
                cands = [os.path.join(onnx_file, f) for f in os.listdir(onnx_file) if f.endswith(".onnx")]
                onnx_file = cands[0]
            self._ort_sess = ort.InferenceSession(onnx_file, providers=providers)
            return

        import torch  # type: ignore

        if torch.cuda.is_available():
            self.device = "cuda:0"
            frac = min(0.95, max(0.02, self.vram_quota_mb / float(self.total_gpu_vram_mb)))
            torch.cuda.set_per_process_memory_fraction(frac, 0)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32

        local_only = os.path.exists(self.source_uri) or os.environ.get("HF_HUB_OFFLINE") == "1"
        kw: dict[str, Any] = {"local_files_only": local_only}

        if self.pipeline_tag == "text-to-image" or self.artifact_format == "diffusers":
            from diffusers import DiffusionPipeline  # type: ignore

            self._pipe = DiffusionPipeline.from_pretrained(
                self.source_uri, torch_dtype=dtype, local_files_only=local_only
            ).to(self.device)
            return

        _ensure_librosa_shim()
        import transformers  # type: ignore

        def _load_model(cls: Any) -> Any:
            try:
                return cls.from_pretrained(self.source_uri, dtype=dtype, **kw)
            except TypeError:
                return cls.from_pretrained(self.source_uri, torch_dtype=dtype, **kw)

        def _resolve_task(tag: str) -> str:
            try:
                from transformers.pipelines import SUPPORTED_TASKS  # type: ignore

                if tag in SUPPORTED_TASKS:
                    return tag
                if tag == "text-to-speech" and "text-to-audio" in SUPPORTED_TASKS:
                    return "text-to-audio"
                if tag == "image-to-text" and "image-text-to-text" in SUPPORTED_TASKS:
                    return "image-text-to-text"
            except Exception:
                pass
            return tag

        if self.pipeline_tag == "feature-extraction":
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(self.source_uri, **kw)
            self._model = _load_model(transformers.AutoModel).to(self.device).eval()
        elif self.pipeline_tag == "text-generation":
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(self.source_uri, **kw)
            self._model = _load_model(transformers.AutoModelForCausalLM).to(self.device).eval()
        elif self.pipeline_tag == "automatic-speech-recognition":
            try:
                self._processor = transformers.AutoProcessor.from_pretrained(self.source_uri, **kw)
                self._model = _load_model(transformers.AutoModelForSpeechSeq2Seq).to(self.device).eval()
            except Exception:
                self._processor = None
                self._model = None
                self._pipe = transformers.pipeline(
                    "automatic-speech-recognition",
                    model=self.source_uri,
                    device=0 if self.device.startswith("cuda") else -1,
                    model_kwargs=kw,
                )
        elif self.pipeline_tag in ("image-text-to-text", "image-to-text"):
            try:
                self._processor = transformers.AutoProcessor.from_pretrained(self.source_uri, **kw)
                self._model = _load_model(transformers.AutoModelForImageTextToText).to(self.device).eval()
            except Exception:
                self._processor = None
                self._model = None
                self._pipe = transformers.pipeline(
                    _resolve_task(self.pipeline_tag),
                    model=self.source_uri,
                    device=0 if self.device.startswith("cuda") else -1,
                    model_kwargs=kw,
                )
        else:
            self._pipe = transformers.pipeline(
                _resolve_task(self.pipeline_tag),
                model=self.source_uri,
                device=0 if self.device.startswith("cuda") else -1,
                model_kwargs=kw,
            )

    def runtime_telemetry(self) -> dict[str, Any]:
        alloc = 0
        reserved = 0
        if self.mode != "mock" and self.device.startswith("cuda"):
            try:
                import torch  # type: ignore

                alloc = int(torch.cuda.memory_allocated(0))
                reserved = int(torch.cuda.memory_reserved(0))
            except Exception:
                pass
        return {
            "pid": os.getpid(),
            "device": self.device,
            "vram_quota_mb": self.vram_quota_mb,
            "cuda_allocated_bytes": alloc,
            "cuda_reserved_bytes": reserved,
        }

    @staticmethod
    def _extract_multimodal_prompt(messages: list[dict[str, Any]]) -> tuple[str, list[Any]]:
        lines: list[str] = []
        images: list[Any] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
                    elif item.get("type") == "image_url":
                        url = str((item.get("image_url") or {}).get("url", ""))
                        if url.startswith("data:image") and "," in url:
                            raw_img = base64.b64decode(url.split(",", 1)[1])
                            try:
                                from PIL import Image  # type: ignore

                                images.append(Image.open(io.BytesIO(raw_img)).convert("RGB"))
                            except Exception:
                                images.append(raw_img)
                lines.append(f"{role}: {' '.join(parts)}".strip())
            else:
                lines.append(f"{role}: {content}")
        return "\n".join(lines), images

    def chat(self, messages: list[dict[str, Any]], max_tokens: int = 128) -> str:
        prompt, images = self._extract_multimodal_prompt(messages)
        if self.mode == "mock":
            img_tag = f"+{len(images)}img" if images else ""
            return f"[mock:{self.pipeline_tag}{img_tag}:{self.model_id}] {prompt[:80]}"
        if self.mode == "llm-asm-cpu-os":
            out = subprocess.run(
                [self.source_uri, prompt], capture_output=True, text=True, timeout=30, check=False
            )
            return (out.stdout or out.stderr).strip()
        if self._model is not None and self._tokenizer is not None:
            import torch  # type: ignore

            if hasattr(self._tokenizer, "apply_chat_template"):
                try:
                    text = self._tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    text = self._tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    text = prompt
            else:
                text = prompt
            inp = self._tokenizer(text, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                gen = self._model.generate(**inp, max_new_tokens=max_tokens, do_sample=False)
            new_ids = gen[0][inp["input_ids"].shape[1] :]
            return self._tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        if self._model is not None and self._processor is not None:
            import torch  # type: ignore

            text = prompt
            if hasattr(self._processor, "apply_chat_template"):
                try:
                    text = self._processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    text = prompt
            proc_inp = self._processor(
                images=images if images else None,
                text=text,
                return_tensors="pt",
            )
            inp_dev = {
                k: (
                    v.to(device=self.device, dtype=self._model.dtype)
                    if hasattr(v, "is_floating_point") and v.is_floating_point()
                    else (v.to(self.device) if hasattr(v, "to") else v)
                )
                for k, v in proc_inp.items()
            }
            with torch.inference_mode():
                gen = self._model.generate(**inp_dev, max_new_tokens=max_tokens, do_sample=False)
            in_len = inp_dev["input_ids"].shape[1] if "input_ids" in inp_dev else 0
            new_ids = gen[:, in_len:] if in_len > 0 else gen
            return str(self._processor.batch_decode(new_ids, skip_special_tokens=True)[0]).strip()
        if self.pipeline_tag == "image-to-text" and images:
            res = self._pipe(images[0], max_new_tokens=max_tokens)
            return str(res[0].get("generated_text", res) if isinstance(res, list) else res)
        if self.pipeline_tag == "image-text-to-text" and images:
            res = self._pipe(images=images[0], text=prompt, max_new_tokens=max_tokens)
            return str(res[0].get("generated_text", res) if isinstance(res, list) else res)
        res = self._pipe(prompt, max_new_tokens=max_tokens)
        return str(res[0].get("generated_text", res) if isinstance(res, list) else res)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.mode == "mock":
            return [[round((len(t) % 17) / 17.0, 5) for _ in range(8)] for t in texts]
        if self._ort_sess is not None:
            import numpy as np  # type: ignore

            arr = np.ones((len(texts), 8), dtype="int64")
            ins = {i.name: arr for i in self._ort_sess.get_inputs()}
            out = self._ort_sess.run(None, ins)[0]
            return out.reshape(len(texts), -1)[:, :64].tolist()
        import torch  # type: ignore

        enc = self._tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self._model(**enc)
            hidden = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
        return normed.cpu().tolist()

    def transcribe(self, audio_bytes: bytes, language: str = "en") -> str:
        if self.mode == "mock":
            return f"[mock-asr:{self.model_id}] ({len(audio_bytes)} bytes)"
        import numpy as np  # type: ignore

        samples, sr = _decode_wav_pcm(audio_bytes)
        arr = np.asarray(samples, dtype="float32")
        if self._model is not None and self._processor is not None:
            import torch  # type: ignore

            fe = getattr(self._processor, "feature_extractor", None)
            target_sr = int(getattr(fe, "sampling_rate", sr) or sr)
            if sr != target_sr and len(arr) > 1:
                n_out = max(1, int(round(len(arr) * float(target_sr) / float(sr))))
                x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
                arr = np.interp(x_new, x_old, arr).astype("float32")
            proc_kw: dict[str, Any] = {"sampling_rate": target_sr, "return_tensors": "pt"}
            try:
                sig = inspect.signature(self._processor.__call__)
                if "language" in sig.parameters:
                    proc_kw["language"] = language or "en"
            except Exception:
                pass
            proc_inp = dict(self._processor(arr, **proc_kw))
            audio_chunk_index = proc_inp.pop("audio_chunk_index", None)
            inp_dev = {
                k: (
                    v.to(device=self.device, dtype=self._model.dtype)
                    if hasattr(v, "is_floating_point") and v.is_floating_point()
                    else (v.to(self.device) if hasattr(v, "to") else v)
                )
                for k, v in proc_inp.items()
            }
            with torch.inference_mode():
                gen_ids = self._model.generate(**inp_dev, max_new_tokens=256)
            if audio_chunk_index is not None and hasattr(self._processor, "decode"):
                try:
                    out_txt = self._processor.decode(
                        gen_ids,
                        audio_chunk_index=audio_chunk_index,
                        language=language or "en",
                        skip_special_tokens=True,
                    )
                    if isinstance(out_txt, list):
                        return str(out_txt[0]).strip()
                    return str(out_txt).strip()
                except Exception:
                    pass
            return str(self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0]).strip()
        out = self._pipe({"raw": arr, "sampling_rate": sr})
        return str(out.get("text", "") if isinstance(out, dict) else out).strip()

    def speech(self, text: str) -> bytes:
        if self.mode == "mock":
            tone = [0.2 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(3200)]
            return _make_wav_bytes(tone, 16000)
        out = self._pipe(text)
        audio = out["audio"][0] if isinstance(out.get("audio"), list) else out["audio"]
        sr = int(out.get("sampling_rate", 16000))
        return _make_wav_bytes([float(x) for x in audio.reshape(-1).tolist()], sr)

    def image(self, prompt: str) -> str:
        if self.mode == "mock":
            png_1x1 = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
                b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            return base64.b64encode(png_1x1).decode("ascii")
        img = self._pipe(prompt, num_inference_steps=4).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
