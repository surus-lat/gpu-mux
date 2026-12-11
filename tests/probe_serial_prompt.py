#!/usr/bin/env python3
"""Serial-console smoke probe for a bare-metal engine VM.

Connects to a QEMU serial socket, drains it to a log file (the guest
stalls if the serial line is not drained), waits for the engine prompt,
sends a prompt, and reports whether an expected substring appears.

Usage: probe_serial_prompt.py <socket-path> <prompt> <expect-substring> [log-path] [timeout-s]
"""
import socket, sys, time

SOCK = sys.argv[1]
PROMPT = sys.argv[2]
EXPECT = sys.argv[3]
LOG = sys.argv[4] if len(sys.argv) > 4 else "/tmp/serial.log"
TIMEOUT = float(sys.argv[5]) if len(sys.argv) > 5 else 240

s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
for _ in range(90):
    try:
        s.connect(SOCK); break
    except (ConnectionRefusedError, FileNotFoundError):
        time.sleep(2)
else:
    raise SystemExit("serial socket never appeared")
s.settimeout(2.0)
buf = bytearray(); sent = False; sent_at = 0.0
deadline = time.time() + TIMEOUT
with open(LOG, "wb") as log:
    while time.time() < deadline:
        try:
            data = s.recv(65536)
        except socket.timeout:
            data = b""
        if data:
            buf += data; log.write(data); log.flush()
        text = buf.decode(errors="ignore")
        if not sent and "You>" in text:
            s.sendall(PROMPT.encode() + b"\r")
            sent = True; sent_at = time.time()
            print("PROMPT_SENT", flush=True)
        if sent and EXPECT in text:
            print("EXPECT_FOUND", flush=True); break
        if sent and time.time() - sent_at > 90:
            print("SMOKE_TIMEOUT_90S", flush=True); break
text = buf.decode(errors="ignore")
i = text.rfind(PROMPT)
print("SMOKE_TAIL:", repr(text[i:i+400]) if i >= 0 else repr(text[-400:]))
print("EXPECT_PRESENT:", EXPECT in text)
