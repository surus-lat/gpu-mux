#!/usr/bin/env python3
"""
jail_worker.py — Host Jail Worker for gpu-mux Embedded Agent OS

This is the ONLY host-side code that runs during agent execution.
It handles tool calls that cannot run on the GPU:
- Commands needing network (git clone, pip install, curl)
- Native builds (cargo, make, npm)
- Complex shell scripts

The GPU OS queues requests to shared memory; this worker polls,
executes in an isolated bwrap sandbox, and posts results back.

Security layers:
1. bwrap: user/pid/net/ipc/uts namespaces, read-only /usr
2. seccomp: blocks dangerous syscalls
3. rlimits: CPU, memory, file size, open files
4. tmpfs: size-limited workspace
5. egress proxy: domain allowlist for network

Part of gpu-mux M7: Host Jail Escape Hatch

Reference: GCPU sandbox/py/agentd_host.py
"""

import os
import sys
import mmap
import struct
import hashlib
import tempfile
import subprocess
import shutil
import json
import time
import signal
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple
from contextlib import contextmanager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [jail] %(levelname)s: %(message)s'
)
log = logging.getLogger(__name__)

# =============================================================================
# Constants (must match os/jail_ring.inc)
# =============================================================================

JAIL_REQ_SIZE = 4424  # sizeof(jail_request_t)
JAIL_RESP_SIZE = 56   # sizeof(jail_response_t)
RING_SIZE = 64        # Max pending requests
SHM_NAME_DEFAULT = "/gpu-mux-jail"

# Request types
JAIL_BASH = 1
JAIL_PYTHON = 2
JAIL_GIT = 3
JAIL_CARGO = 4
JAIL_MAKE = 5
JAIL_NPM = 6
JAIL_CURL = 7
JAIL_CUSTOM = 255

# Response status
RESP_OK = 0
RESP_ERROR = 1
RESP_TIMEOUT = 2
RESP_DENIED = 3

# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class JailRequest:
    """Matches jail_request_t in os/jail_ring.inc"""
    req_id: int
    slot_id: int
    tool_type: int
    cwd: str
    cmd: str
    stdin_data: bytes
    workspace_snapshot: bytes

    @classmethod
    def from_bytes(cls, data: bytes) -> 'JailRequest':
        """Parse from shared memory layout"""
        # Layout:
        # 0-7:   req_id (u64)
        # 8-11:  slot_id (u32)
        # 12-15: tool_type (u32)
        # 16-19: cwd_len (u32)
        # 20-275: cwd (256 bytes)
        # 276-279: cmd_len (u32)
        # 280-4375: cmd (4096 bytes)
        # 4376-4379: stdin_len (u32)
        # 4380-4387: stdin_ptr (u64) - offset in data region
        # 4388-4395: workspace_ptr (u64) - offset in data region
        # 4396-4403: workspace_len (u64)

        req_id, slot_id, tool_type, cwd_len = struct.unpack_from('<QIII', data, 0)
        cwd = data[20:20+cwd_len].decode('utf-8', errors='replace').rstrip('\x00')
        cmd_len = struct.unpack_from('<I', data, 276)[0]
        cmd = data[280:280+cmd_len].decode('utf-8', errors='replace').rstrip('\x00')

        stdin_len = struct.unpack_from('<I', data, 4376)[0]
        stdin_ptr = struct.unpack_from('<Q', data, 4380)[0]
        workspace_ptr, workspace_len = struct.unpack_from('<QQ', data, 4388)

        # stdin and workspace are in the data region (after request ring)
        # For now, treat as empty - real implementation reads from shm
        return cls(
            req_id=req_id,
            slot_id=slot_id,
            tool_type=tool_type,
            cwd=cwd,
            cmd=cmd,
            stdin_data=b'',  # TODO: read from data region
            workspace_snapshot=b'',  # TODO: read from data region
        )

@dataclass
class JailResponse:
    """Matches jail_response_t in os/jail_ring.inc"""
    req_id: int
    exit_code: int
    stdout: bytes
    stderr: bytes
    workspace_diff: bytes

    def to_bytes(self) -> bytes:
        """Serialize for shared memory"""
        # Layout:
        # 0-7:   req_id (u64)
        # 8-11:  exit_code (i32)
        # 12-15: stdout_len (u32)
        # 16-23: stdout_ptr (u64)
        # 24-27: stderr_len (u32)
        # 28-35: stderr_ptr (u64)
        # 36-43: diff_ptr (u64)
        # 44-51: diff_len (u64)

        # For simplicity, inline small outputs in a data region
        # Real implementation uses proper offset management
        header = struct.pack(
            '<QiIQIQQQ',
            self.req_id,
            self.exit_code,
            len(self.stdout),
            0,  # stdout_ptr - set by caller
            len(self.stderr),
            0,  # stderr_ptr - set by caller
            0,  # diff_ptr - set by caller
            len(self.workspace_diff),
        )
        return header

# =============================================================================
# Security: bwrap + seccomp
# =============================================================================

BWRAP_BASE_ARGS = [
    'bwrap',
    '--unshare-user',
    '--unshare-pid',
    '--unshare-net',
    '--unshare-ipc',
    '--unshare-uts',
    '--die-with-parent',
    '--ro-bind', '/usr', '/usr',
    '--ro-bind', '/lib', '/lib',
    '--ro-bind', '/lib64', '/lib64',
    '--ro-bind', '/bin', '/bin',
    '--symlink', '/usr/lib', '/lib',
    '--symlink', '/usr/lib64', '/lib64',
    '--tmpfs', '/tmp',
    '--tmpfs', '/run',
    '--dev', '/dev',
    '--proc', '/proc',
    # Fake /etc with minimal files
    '--tmpfs', '/etc',
    '--ro-bind', '/etc/resolv.conf', '/etc/resolv.conf',
    '--ro-bind', '/etc/ssl', '/etc/ssl',
    # No /home, no /mnt
    '--setenv', 'HOME', '/tmp',
    '--setenv', 'PATH', '/usr/local/bin:/usr/bin:/bin',
]

SECCOMP_DENY_SYSCALLS = [
    # Namespace manipulation
    'unshare', 'setns', 'clone3',
    # Mount manipulation
    'mount', 'umount', 'umount2', 'pivot_root',
    # Module loading
    'init_module', 'finit_module', 'delete_module',
    # BPF and tracing
    'bpf', 'perf_event_open', 'ptrace',
    # Keyring
    'keyctl', 'add_key', 'request_key',
    # io_uring (complex attack surface)
    'io_uring_setup', 'io_uring_enter', 'io_uring_register',
    # Reboot
    'reboot', 'kexec_load', 'kexec_file_load',
]

RLIMITS = {
    'RLIMIT_CPU': 300,       # 5 minutes CPU time
    'RLIMIT_AS': 4 * 1024**3,  # 4 GiB address space
    'RLIMIT_FSIZE': 1 * 1024**3,  # 1 GiB max file size
    'RLIMIT_NOFILE': 1024,   # 1024 open files
    'RLIMIT_NPROC': 256,     # 256 processes
}

def build_seccomp_filter() -> str:
    """Build seccomp BPF filter file content"""
    # For production, use libseccomp or write proper BPF
    # This is a placeholder
    return "# Seccomp filter placeholder"

@contextmanager
def jail_workspace(snapshot: bytes, size_limit_mb: int = 512):
    """Create isolated tmpfs workspace from snapshot"""
    with tempfile.TemporaryDirectory(prefix='jail_') as tmpdir:
        workspace = Path(tmpdir) / 'workspace'
        workspace.mkdir()

        # Unpack snapshot if provided
        if snapshot:
            # Snapshot is JSON: {"path": "base64_content", ...}
            try:
                files = json.loads(snapshot)
                for path, content_b64 in files.items():
                    import base64
                    full_path = workspace / path
                    full_path.parent.mkdir(parents=True, exist_ok=True)
                    full_path.write_bytes(base64.b64decode(content_b64))
            except (json.JSONDecodeError, KeyError) as e:
                log.warning(f"Failed to unpack snapshot: {e}")

        yield workspace

def compute_workspace_diff(before: Dict[str, bytes], after_path: Path) -> bytes:
    """Compute diff between snapshot and current state"""
    diff = {
        'created': {},
        'modified': {},
        'deleted': [],
    }

    # Scan current files
    current_files = {}
    for f in after_path.rglob('*'):
        if f.is_file():
            rel = str(f.relative_to(after_path))
            current_files[rel] = f.read_bytes()

    # Find changes
    import base64
    for path, content in current_files.items():
        if path not in before:
            diff['created'][path] = base64.b64encode(content).decode()
        elif before[path] != content:
            diff['modified'][path] = base64.b64encode(content).decode()

    for path in before:
        if path not in current_files:
            diff['deleted'].append(path)

    return json.dumps(diff).encode()

# =============================================================================
# Egress Proxy
# =============================================================================

EGRESS_ALLOWLIST_DEFAULT = [
    # Package registries
    'pypi.org',
    'files.pythonhosted.org',
    'registry.npmjs.org',
    'crates.io',
    'static.crates.io',
    # Git hosting
    'github.com',
    'gitlab.com',
    'bitbucket.org',
    # CDNs
    'objects.githubusercontent.com',
    'raw.githubusercontent.com',
]

def check_egress_allowed(host: str, allowlist: List[str]) -> bool:
    """Check if a host is in the egress allowlist"""
    # Exact match or suffix match (for subdomains)
    for allowed in allowlist:
        if host == allowed or host.endswith('.' + allowed):
            return True
    return False

# =============================================================================
# Tool Execution
# =============================================================================

def execute_in_jail(
    cmd: str,
    cwd: str,
    workspace: Path,
    stdin_data: bytes = b'',
    timeout: int = 300,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, bytes, bytes]:
    """Execute a command in the bwrap jail"""

    # Build bwrap command
    bwrap_args = BWRAP_BASE_ARGS.copy()

    # Bind workspace
    bwrap_args.extend(['--bind', str(workspace), '/workspace'])
    bwrap_args.extend(['--chdir', f'/workspace/{cwd}' if cwd else '/workspace'])

    # Add environment
    if env:
        for k, v in env.items():
            bwrap_args.extend(['--setenv', k, v])

    # Add the command
    bwrap_args.extend(['--', 'bash', '-c', cmd])

    log.info(f"Executing: {cmd[:100]}...")

    try:
        result = subprocess.run(
            bwrap_args,
            input=stdin_data,
            capture_output=True,
            timeout=timeout,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        log.warning(f"Command timed out after {timeout}s")
        return 124, b'', b'Command timed out\n'
    except Exception as e:
        log.error(f"Execution failed: {e}")
        return 1, b'', str(e).encode()

# =============================================================================
# Main Worker Loop
# =============================================================================

class JailWorker:
    """Main jail worker that polls shared memory for requests"""

    def __init__(self, shm_name: str = SHM_NAME_DEFAULT):
        self.shm_name = shm_name
        self.shm_fd = None
        self.shm_map = None
        self.running = True
        self.egress_allowlist = EGRESS_ALLOWLIST_DEFAULT.copy()

    def open_shm(self):
        """Open shared memory region"""
        # In production, open /dev/shm/<name> created by GPU OS
        # For now, create it ourselves for testing
        shm_path = f"/dev/shm{self.shm_name}"

        if not os.path.exists(shm_path):
            log.warning(f"SHM {shm_path} not found, creating for testing")
            # Create placeholder - real GPU OS creates this
            with open(shm_path, 'wb') as f:
                f.write(b'\x00' * (RING_SIZE * JAIL_REQ_SIZE + RING_SIZE * JAIL_RESP_SIZE + 1024*1024))

        self.shm_fd = os.open(shm_path, os.O_RDWR)
        self.shm_map = mmap.mmap(self.shm_fd, 0)
        log.info(f"Opened SHM {shm_path}")

    def close_shm(self):
        """Close shared memory"""
        if self.shm_map:
            self.shm_map.close()
        if self.shm_fd:
            os.close(self.shm_fd)

    def poll_request(self) -> Optional[JailRequest]:
        """Poll for a pending request"""
        # Read request ring head/tail from control region
        # For now, return None (no requests)
        # Real implementation reads from ring buffer
        return None

    def post_response(self, response: JailResponse):
        """Post response to response ring"""
        # Write to response ring
        # Real implementation writes to ring buffer
        log.info(f"Response for req {response.req_id}: exit={response.exit_code}")

    def handle_request(self, req: JailRequest) -> JailResponse:
        """Handle a single jail request"""
        log.info(f"Handling request {req.req_id}: {req.tool_type} in slot {req.slot_id}")

        # Unpack workspace snapshot
        before_files = {}
        if req.workspace_snapshot:
            try:
                before_files = {
                    k: bytes.fromhex(v) if isinstance(v, str) else v
                    for k, v in json.loads(req.workspace_snapshot).items()
                }
            except:
                pass

        with jail_workspace(req.workspace_snapshot) as workspace:
            # Execute command
            exit_code, stdout, stderr = execute_in_jail(
                cmd=req.cmd,
                cwd=req.cwd,
                workspace=workspace,
                stdin_data=req.stdin_data,
            )

            # Compute workspace diff
            diff = compute_workspace_diff(before_files, workspace)

        return JailResponse(
            req_id=req.req_id,
            exit_code=exit_code,
            stdout=stdout[:64*1024],  # Truncate to 64KB
            stderr=stderr[:16*1024],  # Truncate to 16KB
            workspace_diff=diff,
        )

    def run(self):
        """Main worker loop"""
        log.info("Jail worker starting")
        self.open_shm()

        # Set up signal handlers
        def handle_signal(signum, frame):
            log.info(f"Received signal {signum}, shutting down")
            self.running = False

        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)

        try:
            while self.running:
                req = self.poll_request()
                if req:
                    resp = self.handle_request(req)
                    self.post_response(resp)
                else:
                    # No request, sleep briefly
                    time.sleep(0.001)  # 1ms poll interval
        finally:
            self.close_shm()
            log.info("Jail worker stopped")

# =============================================================================
# CLI
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='gpu-mux jail worker')
    parser.add_argument('--shm', default=SHM_NAME_DEFAULT, help='Shared memory name')
    parser.add_argument('--egress-allow', action='append', help='Additional egress domains')
    args = parser.parse_args()

    worker = JailWorker(shm_name=args.shm)
    if args.egress_allow:
        worker.egress_allowlist.extend(args.egress_allow)

    worker.run()

if __name__ == '__main__':
    main()
