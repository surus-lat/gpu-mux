"""Boot BOOTX64_GPUMUX.EFI under QEMU TCG + OVMF (sandbox has no /dev/kvm).

Builds a FAT ESP image (mtools) with the GPUMUX_OS EFI app, boots it as
USB storage, drives the serial shell, and - when DHCP + slirp hostfwd
work - exercises /health and the Bearer-authenticated /admin/status over
real TCP through the Ring-0 e1000 stack. No MODEL.DAT/GSP.DAT on the ESP:
GPUMUX_OS diskless mode must reach the shell and serve HTTP without them.
"""
import json
import os
import re
import selectors
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

build = Path("build")
efi = build / "BOOTX64_GPUMUX.EFI"
assert efi.exists(), "build BOOTX64_GPUMUX.EFI first (make gpumux-efi)"

# --- ESP image ---------------------------------------------------------------
esp = build / "gpumux-esp.img"
if esp.exists():
    esp.unlink()
subprocess.run(["truncate", "-s", "64M", str(esp)], check=True)
subprocess.run(["mkfs.fat", "-F", "32", "-n", "GPUMUX", str(esp)],
               check=True, stdout=subprocess.DEVNULL)
subprocess.run(["mmd", "-i", str(esp), "::/EFI", "::/EFI/BOOT"], check=True)
subprocess.run(["mcopy", "-i", str(esp), str(efi), "::/EFI/BOOT/BOOTX64.EFI"], check=True)

vars_path = build / "private-gpumux-vars.fd"
shutil.copyfile("/usr/share/OVMF/OVMF_VARS_4M.fd", vars_path)
args = [
    "qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max", "-m", "4G",
    "-vga", "std", "-display", "none", "-serial", "stdio", "-monitor", "none",
    "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd",
    "-drive", f"if=pflash,unit=1,format=raw,file={vars_path}",
    "-netdev", "user,id=n0,hostfwd=tcp::18080-:8080",
    "-device", "e1000,netdev=n0",
    "-device", "qemu-xhci",
    "-drive", f"if=none,id=usb,format=raw,snapshot=on,file={esp}",
    "-device", "usb-storage,drive=usb,bootindex=1",
]

log = bytearray()
proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT)
http_ok = False
try:
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    start = time.monotonic()
    sent_help = sent_shutdown = False
    while time.monotonic() - start < 240:
        if not selector.select(1):
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        log.extend(chunk)
        text = bytes(log)
        if b"m0> " in text and not sent_help:
            proc.stdin.write(b"help\r")
            proc.stdin.flush()
            sent_help = True
        # HTTP probe once the Bearer token is printed by net_stack_init.
        # The Ring-0 handler validates Host == <guest_ip>:8080, so send the
        # guest IP (parsed from the serial log) as Host over the hostfwd.
        m = re.search(rb"NET: Bearer ([0-9a-f]{32})", text)
        mip = re.search(rb"NET: http://([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+):8080", text)
        if m and mip and not http_ok:
            token = m.group(1).decode()
            host = f"{mip.group(1).decode()}:8080"
            try:
                hreq = urllib.request.Request(
                    "http://127.0.0.1:18080/health", headers={"Host": host})
                with urllib.request.urlopen(hreq, timeout=5) as r:
                    health = json.loads(r.read())
                assert health == {"status": "ok"}, health
                req = urllib.request.Request(
                    "http://127.0.0.1:18080/admin/status",
                    headers={"Host": host, "Authorization": f"Bearer {token}"})
                with urllib.request.urlopen(req, timeout=5) as r:
                    status = json.loads(r.read())
                assert status["page_size_bytes"] == 2097152, status
                assert status["total_pages_2mb"] == 12288, status
                assert len(status["slots"]) == 8, status
                http_ok = True
                print("HTTP_E2E_OK", json.dumps(status)[:200])
            except Exception as exc:  # DHCP/token timing: keep booting
                print(f"http probe retry later: {exc!r}")
                time.sleep(2)
        if sent_help and http_ok and not sent_shutdown:
            proc.stdin.write(b"shutdown\r")
            proc.stdin.flush()
            sent_shutdown = True
        if proc.poll() is not None:
            break
    try:
        rc = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.terminate()
        rc = proc.wait(timeout=5)
finally:
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=5)

clean = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", bytes(log)).replace(b"\r", b"")
Path("evidence").mkdir(exist_ok=True)
(Path("evidence") / "boot-gpumux.txt").write_bytes(clean)

for marker in (b"M0 EFI x64", b"ExitBootServices OK", b"GPUMUX:", b"m0> "):
    assert marker in clean, f"missing marker {marker!r}"
assert b"help memmap pci acpi" in clean, "shell help not answered"
assert http_ok, "HTTP e2e (health + /admin/status) did not succeed"
assert b"ACPI S5 shutdown" in clean, "guest did not shut down via shell"
print("BOOT_GPUMUX_OK")
print(clean[-1500:].decode(errors="replace"))
