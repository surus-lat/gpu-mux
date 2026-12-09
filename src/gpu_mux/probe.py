"""Bare-metal GPU discovery, live VRAM telemetry, and readiness probes (stdlib only)."""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import socket
import subprocess
import time
import urllib.request
from typing import Optional

from .contracts import align_2mb


@dataclass(frozen=True)
class PhysicalGpuInfo:
    """Discovered bare-metal accelerator satisfying `AcceleratorLike` plus telemetry."""

    index: int
    vendor: str
    arch_family: str
    model: str
    compute_cap: str
    vram_mb: int
    pcie_addr: str
    used_vram_mb: int = 0
    free_vram_mb: int = 0
    temp_c: int = 0
    pstate: str = "P0"
    driver_version: str = ""
    uuid: str = ""


def _arch_from_cc(cc: str) -> str:
    try:
        maj, minr = (int(x) for x in cc.split(".", 1))
    except Exception:
        return "generic"
    if maj >= 10:
        return "blackwell"
    if maj == 9:
        return "hopper"
    if maj == 8:
        return "ada" if minr >= 9 else "ampere"
    if maj == 7:
        return "turing" if minr >= 5 else "volta"
    return "pascal" if maj == 6 else "generic"


def detect_nvidia_driver_version() -> str:
    """Read active NVRM kernel module version without invoking libcuda."""
    path = "/proc/driver/nvidia/version"
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                m = re.search(r"Kernel Module\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)", fh.read(512))
                if m:
                    return m.group(1)
        except OSError:
            pass
    return ""


def check_nvrm_abi_compatible(expected_abi: str = "570.124.06") -> tuple[bool, str]:
    """Gate raw `/dev/nvidia*` ioctl engines (`llm-asm-linux-nvrm`) against ABI mismatch."""
    drv = detect_nvidia_driver_version()
    if not drv:
        return False, "NVRM kernel module not loaded"
    if drv != expected_abi:
        return False, f"NVRM ABI mismatch: host={drv} != required={expected_abi}"
    return True, f"NVRM ABI matched ({drv})"


def _normalize_pcie(addr: str) -> str:
    s = addr.strip().lower()
    if re.match(r"^00000000:", s):
        return "0000:" + s.split(":", 1)[1]
    return s


def discover_host_gpus(allowed_indices: Optional[set[int]] = None) -> list[PhysicalGpuInfo]:
    """Query `nvidia-smi` for physical GPUs and live VRAM/thermal state."""
    fields = (
        "index,name,pci.bus_id,compute_cap,memory.total,memory.used,"
        "memory.free,temperature.gpu,pstate,driver_version,uuid"
    )
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    gpus: list[PhysicalGpuInfo] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 11:
            continue
        try:
            idx = int(parts[0])
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            total_mb = align_2mb(int(float(parts[4])))
            used_mb = int(float(parts[5]))
            free_mb = int(float(parts[6]))
            temp_c = int(float(parts[7])) if parts[7].isdigit() else 0
        except ValueError:
            continue
        cc = parts[3] if parts[3] and parts[3] != "[N/A]" else "8.0"
        gpus.append(
            PhysicalGpuInfo(
                index=idx,
                vendor="nvidia",
                arch_family=_arch_from_cc(cc),
                model=parts[1],
                compute_cap=cc,
                vram_mb=total_mb,
                pcie_addr=_normalize_pcie(parts[2]),
                used_vram_mb=used_mb,
                free_vram_mb=free_mb,
                temp_c=temp_c,
                pstate=parts[8] or "P0",
                driver_version=parts[9],
                uuid=parts[10],
            )
        )
    return gpus


def host_cpu_ram_stats() -> tuple[int, int]:
    """Return `(cpu_count, free_ram_mb)` from `/proc/meminfo`."""
    cpus = os.cpu_count() or 4
    avail_kb = 8 * 1024 * 1024
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                    break
    except OSError:
        pass
    return cpus, avail_kb // 1024


def allocate_free_port(host: str = "127.0.0.1", preferred: int = 0) -> int:
    """Bind an ephemeral (or preferred) TCP port and return it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, preferred))
        except OSError:
            sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_http_ready(url: str, timeout_sec: float = 90.0, poll_sec: float = 0.4) -> tuple[bool, str]:
    """Poll an HTTP health URL until 2xx or timeout."""
    deadline = time.monotonic() + timeout_sec
    last_err = "timeout"
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                if 200 <= resp.status < 300:
                    return True, f"HTTP {resp.status}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(poll_sec)
    return False, last_err


def wait_serial_prompt(
    sock_path: str, prompt_regex: str = r"(m0>|asm-llm>)", timeout_sec: float = 15.0
) -> tuple[bool, str]:
    """Wait for a bare-metal serial UNIX socket (`llm.asm`) readiness prompt."""
    pat = re.compile(prompt_regex.encode("utf-8"))
    deadline = time.monotonic() + timeout_sec
    buf = b""
    while time.monotonic() < deadline:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(1.5)
                s.connect(sock_path)
                s.sendall(b"\n")
                chunk = s.recv(4096)
                buf += chunk
                if pat.search(buf):
                    return True, "serial prompt matched"
        except OSError as exc:
            last_err = str(exc)
        time.sleep(0.25)
    return False, locals().get("last_err", "serial prompt timeout")
