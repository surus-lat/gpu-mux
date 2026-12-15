#!/usr/bin/env python3
"""Host-side mirror of the Ring-0 audio handler (net/http_openai.inc
http_audio_handle, Agent C / feat/cohere-audioep).

Implements the SAME parsing logic in Python: boundary= token scan over raw
headers, filename= part extract bounded by body end, RIFF chunk walk.
Validated against the en_test.wav ground truth via the wave module.

This validates the ALGORITHM only; the ASM is HW-verified by the main
agent in a later boot (this slice is build-only, no VM touched).
"""
import struct
import wave
from pathlib import Path

WAV = Path.home() / "models/cohere-transcribe-2.0/en_test.wav"
RX_CAP = 24576  # TCP_RX_BUF_CAP (net/tcp_layout.inc): upstream 413 gate
BOUNDARY = b"----gpumuxaudio1f2e3d4c"


def parse_boundary(headers: bytes):
    """Mirror of the handler boundary scan: exact boundary= token in raw
    headers, value up to CR/LF/space/quote/semicolon; empty -> None."""
    i = headers.find(b"boundary=")
    if i < 0:
        return None
    j = i + len(b"boundary=")
    k = j
    while k < len(headers) and headers[k] not in (13, 10, 32, 34, 59):
        k += 1
    tok = headers[j:k]
    return tok if tok else None


def extract_file_part(body: bytes, boundary: bytes):
    """Mirror: filename= -> CRLFCRLF header end -> data until the next
    \\r\\n--boundary delimiter, bounded by body end. None if missing."""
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
    """Mirror of the WAV walk: RIFF/WAVE, fmt must be PCM/mono/16k/16-bit,
    data length = min(declared, present) & ~1. None on any rejection."""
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


def make_wav(samples: bytes, rate=16000, ch=1, bits=16):
    fmt = struct.pack("<HHIIHH", 1 if bits == 16 else 3, ch, rate, rate * ch * bits // 8, ch * bits // 8, bits)
    riff = 4 + 8 + len(fmt) + 8 + len(samples)
    return (b"RIFF" + struct.pack("<I", riff) + b"WAVE"
            + b"fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"data" + struct.pack("<I", len(samples)) + samples)


def build_body(samples: bytes, ct_boundary=True):
    """Full HTTP request (headers + multipart body) around raw PCM16 samples."""
    parts = (b"--" + BOUNDARY + b"\r\n"
             b"Content-Disposition: form-data; name=\"model\"\r\n\r\n"
             b"cohere-asr\r\n"
             b"--" + BOUNDARY + b"\r\n"
             b"Content-Disposition: form-data; name=\"file\"; filename=\"en_test.wav\"\r\n"
             b"Content-Type: audio/wav\r\n\r\n"
             + samples + b"\r\n--" + BOUNDARY + b"--\r\n")
    ct = b"multipart/form-data; boundary=" + BOUNDARY if ct_boundary else b"multipart/form-data"
    hdr = (b"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\n"
           b"Authorization: Bearer abcdef\r\n"
           b"Content-Type: " + ct + b"\r\n"
           b"Content-Length: %d\r\n\r\n" % len(parts))
    return hdr + parts


def split_request(req: bytes):
    h = req.find(b"\r\n\r\n")
    assert h >= 0
    return req[:h + 4], req[h + 4:]


def main():
    w = wave.open(str(WAV))
    assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
    truth = w.readframes(w.getnframes())
    total = len(truth) // 2
    print("ground truth: %d samples, %d data bytes" % (total, len(truth)))

    payload_full = make_wav(truth)
    full = build_body(payload_full)
    assert len(full) > RX_CAP, "full wav should exceed the RX cap (413 upstream)"
    print("full body %d B > RX_CAP %d B -> 413 before handler (documented)" % (len(full), RX_CAP))

    overhead = len(full) - len(payload_full)
    N = (RX_CAP - overhead - 44) // 2          # 44 = make_wav container bytes
    payload = make_wav(truth[:N * 2])
    req = build_body(payload)
    assert len(req) <= RX_CAP
    headers, body = split_request(req)

    b = parse_boundary(headers)
    assert b == BOUNDARY, b
    part = extract_file_part(body, b)
    assert part is not None, "file part missing"
    got = wav_samples(part)
    assert got == truth[:N * 2], "extracted samples differ from input"
    assert len(got) // 2 == N, "count mismatch"
    print("PASS positive: %d samples extracted, exact byte match vs wav slice, count == %d" % (len(got) // 2, N))

    # real en_test.wav container (possible extra chunks) through the walk:
    real = WAV.read_bytes()
    assert wav_samples(real) == truth, "real-file walk mismatch"
    print("PASS real container: %d samples via full-file walk" % (len(truth) // 2))
    # negative: wrong sample rate
    assert wav_samples(make_wav(truth[:64], rate=8000)) is None
    print("PASS negative: wrong sample rate rejected")
    # negative: stereo
    assert wav_samples(make_wav(truth[:64], ch=2)) is None
    print("PASS negative: stereo rejected")
    # negative: missing boundary in Content-Type
    headers2, body2 = split_request(build_body(payload, ct_boundary=False))
    assert parse_boundary(headers2) is None
    print("PASS negative: missing boundary rejected")
    # negative: truncated body (no closing delimiter)
    truncated = build_body(payload)[:-len(b"\r\n--" + BOUNDARY + b"--\r\n")]
    h3, b3 = split_request(truncated)
    assert extract_file_part(b3, parse_boundary(h3)) is None
    print("PASS negative: missing closing delimiter rejected")
    # negative: not a wav at all
    assert wav_samples(b"not a wav payload") is None
    print("ALL PASS")


if __name__ == "__main__":
    main()
