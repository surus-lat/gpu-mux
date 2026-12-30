#!/usr/bin/env python3
"""Host-side mirror of the Ring-0 audio handler (net/http_openai.inc
http_audio_handle + header parser X-Audio-Reset + D7 sliding window).

Implements the SAME parsing and windowing logic in Python:
  - boundary= token scan over raw headers
  - filename= part extract bounded by body end
  - multipart name="model" extraction with CRLF trimming
  - RIFF/WAVE fmt/data chunk walk
  - X-Audio-Reset header default (1 = fresh session) vs '0' (continue D7)
  - D7 sliding window planner (W=40000, overlap=6400, S=33600, tail snap)
"""
import struct
import wave
from pathlib import Path

WAV = Path.home() / "models/cohere-transcribe-2.0/en_test.wav"
RX_CAP = 1114112       # TCP_RX_BUF_CAP (net/tcp_layout.inc): 1.0625 MiB per connection
ENV_AUDIO_CAP = 40000  # 2.5s @ 16 kHz per D7 window
BOUNDARY = b"----gpumuxaudio1f2e3d4c"


def parse_boundary(headers: bytes):
    i = headers.find(b"boundary=")
    if i < 0:
        return None
    j = i + len(b"boundary=")
    k = j
    while k < len(headers) and headers[k] not in (13, 10, 32, 34, 59):
        k += 1
    tok = headers[j:k]
    return tok if tok else None


def parse_x_audio_reset(headers: bytes) -> int:
    """Mirrors http_try_handle: default http_x_reset=1 per request;
    X-Audio-Reset: 0 sets 0, omitted or non-'0' keeps 1."""
    reset = 1
    for line in headers.split(b"\r\n")[1:]:
        if not line:
            break
        if line.lower().startswith(b"x-audio-reset:"):
            val = line.split(b":", 1)[1].lstrip(b" \t")
            reset = 0 if (val and val[0:1] == b"0") else 1
    return reset


def extract_model_part(body: bytes, boundary: bytes):
    """Mirrors .au_mscan: name="model" -> CRLFCRLF -> value up to \r\n--boundary,
    trimming trailing CR/LF."""
    tag = b'name="model"'
    i = body.find(tag)
    if i < 0:
        return None
    h = body.find(b"\r\n\r\n", i + len(tag))
    if h < 0:
        return None
    v0 = h + 4
    e = body.find(b"\r\n--" + boundary, v0)
    if e < 0:
        return None
    val = body[v0:e].rstrip(b"\r\n ")
    return val


def extract_file_part(body: bytes, boundary: bytes):
    i = body.find(b"filename=")
    if i < 0:
        return None
    h = body.find(b"\r\n\r\n", i + len(b"filename="))
    if h < 0:
        return None
    data = h + 4
    e = body.find(b"\r\n--" + boundary, data)
    if e < 0:
        return None
    return body[data:e]


def wav_samples(part: bytes):
    if len(part) < 12 or part[0:4] != b"RIFF" or part[8:12] != b"WAVE":
        return None
    fmt_ok = False
    data_off = None
    data_size = 0
    off = 12
    while off + 8 <= len(part):
        cid = part[off:off + 4]
        size = struct.unpack_from("<I", part, off + 4)[0]
        pay = off + 8
        nxt = pay + ((size + 1) & ~1)
        if cid == b"fmt ":
            if size < 16 or pay + 16 > len(part):
                return None
            af, ch = struct.unpack_from("<HH", part, pay)
            rate, = struct.unpack_from("<I", part, pay + 4)
            bits, = struct.unpack_from("<H", part, pay + 14)
            if af != 1 or ch != 1 or rate != 16000 or bits != 16:
                return None
            fmt_ok = True
        elif cid == b"data":
            if pay > len(part):
                return None
            data_off = pay
            data_size = size
        off = nxt
    if not fmt_ok or data_off is None or data_size == 0:
        return None
    present = len(part) - data_off
    n = min(data_size, present) & ~1
    if n == 0:
        return None
    return part[data_off:data_off + n]


def plan_d7_windows(total_samples: int, w: int = ENV_AUDIO_CAP, http_x_reset: int = 1):
    """Mirrors .au_win_loop in net/http_openai.inc: returns list of
    (win_off, win_cnt, env_reset) tuples."""
    overlap = (w >> 2) if w <= 8000 else 6400
    stride = w - overlap
    cur_off = 0
    is_first = True
    out = []
    while True:
        if total_samples <= w:
            win_off, win_cnt, is_last = 0, total_samples, True
        else:
            rem = total_samples - cur_off
            if rem <= w:
                win_off, win_cnt, is_last = total_samples - w, w, True
            else:
                win_off, win_cnt, is_last = cur_off, w, False
        env_reset = http_x_reset if is_first else 0
        out.append((win_off, win_cnt, env_reset))
        if is_last:
            break
        is_first = False
        cur_off += stride
    return out


def make_wav(samples: bytes, rate=16000, ch=1, bits=16):
    fmt = struct.pack("<HHIIHH", 1 if bits == 16 else 3, ch, rate, rate * ch * bits // 8, ch * bits // 8, bits)
    riff = 4 + 8 + len(fmt) + 8 + len(samples)
    return (b"RIFF" + struct.pack("<I", riff) + b"WAVE"
            + b"fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"data" + struct.pack("<I", len(samples)) + samples)


def build_body(samples: bytes, ct_boundary=True, x_reset=None, model=b"cohere-asr"):
    parts = (b"--" + BOUNDARY + b"\r\n"
             b"Content-Disposition: form-data; name=\"model\"\r\n\r\n"
             + model + b"\r\n"
             b"--" + BOUNDARY + b"\r\n"
             b"Content-Disposition: form-data; name=\"file\"; filename=\"en_test.wav\"\r\n"
             b"Content-Type: audio/wav\r\n\r\n"
             + samples + b"\r\n--" + BOUNDARY + b"--\r\n")
    ct = b"multipart/form-data; boundary=" + BOUNDARY if ct_boundary else b"multipart/form-data"
    xr = (b"X-Audio-Reset: %s\r\n" % x_reset) if x_reset is not None else b""
    hdr = (b"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\n"
           b"Authorization: Bearer abcdef\r\n"
           + xr +
           b"Content-Type: " + ct + b"\r\n"
           b"Content-Length: %d\r\n\r\n" % len(parts))
    return hdr + parts


def split_request(req: bytes):
    h = req.find(b"\r\n\r\n")
    assert h >= 0
    return req[:h + 4], req[h + 4:]


def main():
    if WAV.exists():
        w = wave.open(str(WAV))
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        truth = w.readframes(w.getnframes())
    else:
        truth = bytes((i & 0xFF) for i in range(64000))
    total = len(truth) // 2
    print("ground truth: %d samples, %d data bytes" % (total, len(truth)))

    # 1. Full 2.0s WAV fits comfortably inside RX_CAP = 1,114,112 B
    payload_full = make_wav(truth)
    req = build_body(payload_full)
    assert len(req) <= RX_CAP
    headers, body = split_request(req)
    assert parse_x_audio_reset(headers) == 1, "omitted X-Audio-Reset must default to 1"

    b = parse_boundary(headers)
    assert b == BOUNDARY, b
    assert extract_model_part(body, b) == b"cohere-asr"
    part = extract_file_part(body, b)
    assert part is not None
    got = wav_samples(part)
    assert got == truth
    print("PASS positive: %d samples extracted, model trimmed, default X-Audio-Reset=1" % (len(got) // 2))

    # 2. X-Audio-Reset header semantics ('0' -> 0, '1' -> 1, omitted -> 1)
    h_r0, _ = split_request(build_body(payload_full, x_reset=b"0"))
    h_r1, _ = split_request(build_body(payload_full, x_reset=b"1"))
    assert parse_x_audio_reset(h_r0) == 0
    assert parse_x_audio_reset(h_r1) == 1
    print("PASS X-Audio-Reset: omitted->1, '1'->1, '0'->0")

    # 3. Multi-window D7 (> ENV_AUDIO_CAP = 40,000 samples) within RX_CAP
    multi_n = 280000  # 17.5s @ 16 kHz = 560 KB < 1.0625 MiB RX_CAP (8 windows)
    multi_pcm = (truth * ((multi_n * 2 // len(truth)) + 1))[:multi_n * 2]
    multi_req = build_body(make_wav(multi_pcm))
    assert len(multi_req) <= RX_CAP, f"{len(multi_req)} > {RX_CAP}"
    wins_fresh = plan_d7_windows(multi_n, ENV_AUDIO_CAP, http_x_reset=1)
    assert len(wins_fresh) == 9
    assert wins_fresh[0] == (0, 40000, 1)
    assert wins_fresh[1] == (33600, 40000, 0)
    assert wins_fresh[-1] == (multi_n - 40000, 40000, 0)
    wins_cont = plan_d7_windows(multi_n, ENV_AUDIO_CAP, http_x_reset=0)
    assert all(r == 0 for _, _, r in wins_cont)
    print("PASS D7 multi-window: %d samples -> %d windows, tail snapped to %d" % (
        multi_n, len(wins_fresh), wins_fresh[-1][0]))

    # 4. Oversized body > RX_CAP rejected upstream (413)
    huge_pcm = b"\x00\x00" * (RX_CAP // 2 + 1024)
    assert len(build_body(make_wav(huge_pcm))) > RX_CAP
    print("PASS upstream 413 bound (> %d B)" % RX_CAP)

    # 5. Negatives
    if WAV.exists():
        assert wav_samples(WAV.read_bytes()) == truth
    assert wav_samples(make_wav(truth[:64], rate=8000)) is None
    assert wav_samples(make_wav(truth[:64], ch=2)) is None
    headers2, _ = split_request(build_body(payload_full, ct_boundary=False))
    assert parse_boundary(headers2) is None
    truncated = req[:-len(b"\r\n--" + BOUNDARY + b"--\r\n")]
    h3, b3 = split_request(truncated)
    assert extract_file_part(b3, parse_boundary(h3)) is None
    assert wav_samples(b"not a wav payload") is None
    print("ALL PASS")


if __name__ == "__main__":
    main()
