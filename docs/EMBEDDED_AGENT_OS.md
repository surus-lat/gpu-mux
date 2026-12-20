# Embedded Agent OS — Design Specification

> **Status**: RFC / Design Phase  
> **Builds on**: M4 (Ring-0 Paged KV & Prefix Sharing)  
> **Inspiration**: [Generated-Computers/GCPU](https://github.com/Generated-Computers/GCPU)

This document specifies the optional **Embedded Agent OS** extension to `gpu-mux`, enabling slots to run autonomous agents with tool execution **entirely on the GPU** — no host CPU involvement after boot.

---

## Motivation

Today `gpu-mux` treats each `EndpointSlot` as a stateless inference endpoint: requests come in, tokens come out. But modern AI agents need more:

1. **Persistent workspace** — files, state, conversation history between turns
2. **Tool execution** — `bash`, `python3`, `git`, file operations
3. **Isolation** — each agent's workspace is private, copy-on-write forkable
4. **Zero host round-trips** — tool calls shouldn't traverse `GPU → HTTP → Host → Container → HTTP → GPU`

GCPU demonstrates this is achievable: their resident CUDA graph runs agents with 130× faster tool turns than host sandboxes. But GCPU requires the CUDA runtime and Python for boot. Our ring-0 OS can do the same thing **without any host runtime** after `ExitBootServices()`.

### Design Goals

| Goal | Metric |
|------|--------|
| **Optional** | Slots without agents work exactly as before (pure inference) |
| **Zero-copy tools** | File read/write in VRAM, no PCIe round-trip |
| **Sub-millisecond forks** | Copy-on-write workspace snapshots < 100 µs |
| **True isolation** | Agent A cannot access Agent B's workspace or KV |
| **Self-contained** | No host process runs during agent execution |
| **Hot-upgradeable** | Agent runtime can be patched via `uasm` without reboot |

---

## Architecture Overview

```
                              ┌─────────────────────────────────────────────────────────────┐
                              │           gpu-mux Ring-0 OS (BOOTX64_GPUMUX.EFI)            │
                              ├─────────────────────────────────────────────────────────────┤
                              │  Slot 0 (Inference Only)  │  Slot 1 (Agent-Enabled)        │
                              │  ┌─────────────────────┐  │  ┌─────────────────────────────┐│
                              │  │ Qwen3-8B weights    │  │  │ Qwen4-35B weights           ││
                              │  │ KV cache (paged)    │  │  │ KV cache (paged)            ││
                              │  │ /v1/chat/completions│  │  │ /v1/chat/completions        ││
                              │  └─────────────────────┘  │  ├─────────────────────────────┤│
                              │                           │  │ Agent Runtime (optional)    ││
                              │                           │  │ ┌─────────────────────────┐ ││
                              │                           │  │ │ VRAM Filesystem (VFS)   │ ││
                              │                           │  │ │ /workspace, /tmp, /usr  │ ││
                              │                           │  │ ├─────────────────────────┤ ││
                              │                           │  │ │ Tool Dispatcher         │ ││
                              │                           │  │ │ bash, python3, git, ... │ ││
                              │                           │  │ ├─────────────────────────┤ ││
                              │                           │  │ │ Capability Policy       │ ││
                              │                           │  │ │ GPU / JAIL / NET / DENY │ ││
                              │                           │  │ └─────────────────────────┘ ││
                              │                           │  └─────────────────────────────┘│
                              └───────────────────────────┴─────────────────────────────────┘
                                        ▲                              ▲
                                        │ /v1/chat/completions         │ /v1/agents/*
                                        │ (stateless)                  │ (stateful)
                              ┌─────────┴──────────────────────────────┴─────────┐
                              │              Ring-0 HTTP Server                   │
                              │         (e1000 / virtio-net, existing)            │
                              └───────────────────────────────────────────────────┘
```

---

## Phased Implementation

### M5 — VRAM Filesystem & File Tools

**Goal**: Agents can read/write/edit files in GPU memory without host involvement.

#### M5.1 — VFS Data Structures (`os/vfs.inc`)

```nasm
%define VFS_MAX_INODES      65536       ; 64K files per slot
%define VFS_MAX_NAME_LEN    255
%define VFS_BLOCK_SIZE      4096        ; 4 KiB blocks (matches page cache)
%define VFS_MAX_BLOCKS      262144      ; 1 GiB max per workspace

struc vfs_inode_t
    .mode:          resd 1      ; S_IFREG, S_IFDIR, S_IFLNK
    .size:          resq 1      ; File size in bytes
    .blocks:        resd 1      ; Number of allocated blocks
    .block_list:    resq 1      ; Pointer to block index array (VRAM)
    .refcount:      resd 1      ; For COW: >1 means shared
    .ctime:         resq 1      ; Creation time (ticks)
    .mtime:         resq 1      ; Modification time
    .name_hash:     resq 1      ; FNV-1a of full path for quick lookup
endstruc

struc vfs_dirent_t
    .inode_idx:     resd 1
    .name_len:      resb 1
    .name:          resb VFS_MAX_NAME_LEN
endstruc

struc vfs_mount_t
    .slot_id:       resd 1
    .root_inode:    resd 1
    .inode_bitmap:  resq 1      ; Pointer to allocation bitmap
    .inodes:        resq 1      ; Pointer to inode array (VRAM)
    .block_bitmap:  resq 1      ; Block allocation bitmap
    .blocks_base:   resq 1      ; Base VA of data blocks
    .cow_parent:    resq 1      ; If forked, pointer to parent mount
    .cow_dirty:     resq 1      ; Bitmap of blocks modified since fork
endstruc
```

#### M5.2 — VFS Operations

| Operation | Syscall | Implementation |
|-----------|---------|----------------|
| `vfs_open(path, flags)` | — | Path walk from root, return fd or error |
| `vfs_read(fd, buf, len)` | — | Copy from VRAM blocks to caller buffer |
| `vfs_write(fd, buf, len)` | — | COW block allocation, copy data |
| `vfs_stat(path, stat_buf)` | — | Return inode metadata |
| `vfs_readdir(fd)` | — | Iterate directory entries |
| `vfs_mkdir(path, mode)` | — | Allocate inode, link to parent |
| `vfs_unlink(path)` | — | Decrement refcount, free if zero |
| `vfs_rename(old, new)` | — | Atomic dirent swap |

#### M5.3 — File Tool Handlers (`os/agent_file_tools.inc`)

Tool calls arrive as parsed JSON from the inference loop. Each tool maps to VFS ops:

| Tool | Maps to |
|------|---------|
| `read_file(path, offset?, limit?)` | `vfs_open` + `vfs_read` + `vfs_close` |
| `write_file(path, content)` | `vfs_open(O_CREAT\|O_TRUNC)` + `vfs_write` |
| `edit_file(path, old, new)` | Read → string replace → write (atomic) |
| `list_dir(path)` | `vfs_opendir` + `vfs_readdir` |
| `glob(pattern)` | Recursive walk with fnmatch |
| `grep(pattern, path)` | Read + regex match (Pike VM) |

**Exit Gate M5**: 10,000 file operations (read/write/edit/list) per second on a single slot with zero host involvement.

---

### M6 — GPU Shell & Tool Runtime

**Goal**: Execute `bash`-like commands entirely on the GPU.

#### M6.1 — Shell Language Subset (`os/shell.inc`)

Implement a POSIX-ish shell interpreter in ring-0 NASM:

```
Supported:
  - Simple commands: cmd arg1 arg2
  - Pipelines: cmd1 | cmd2 | cmd3
  - Redirections: >, >>, <, 2>&1
  - Variables: $VAR, ${VAR}, export VAR=val
  - Conditionals: if/then/else/fi, && / ||
  - Loops: for x in ...; do ...; done
  - Command substitution: $(cmd)
  - Here-documents: <<EOF
  - Quoting: 'single', "double", \escape

NOT Supported (escalate to jail or deny):
  - Job control: &, bg, fg, jobs
  - Process substitution: <(cmd)
  - Functions (stateless shell)
  - Signals
```

#### M6.2 — GPU Builtins (`os/shell_builtins.inc`)

| Builtin | Implementation |
|---------|----------------|
| `cd`, `pwd` | VFS cwd tracking |
| `echo`, `printf` | String formatting to stdout buffer |
| `cat`, `head`, `tail` | VFS read with line counting |
| `ls`, `stat` | VFS readdir/stat |
| `cp`, `mv`, `rm`, `mkdir`, `touch` | VFS operations |
| `grep`, `sed`, `awk` | Regex engine + stream processor |
| `sort`, `uniq`, `wc`, `cut` | In-memory text processing |
| `diff` | LCS-based diff (Myers algorithm) |
| `jq` | JSON parser + query evaluator |
| `test`, `[` | File/string/numeric tests |
| `true`, `false`, `exit` | Control flow |

#### M6.3 — Python3 Interpreter (`os/python_vm.inc`)

For `python3` commands, embed a minimal Python VM:

**Option A**: RISC-V soft-core running CPython (like GCPU's rvvm)
- Pros: Full CPython compatibility
- Cons: ~6M instructions/sec, 64 MiB RAM per instance

**Option B**: Custom bytecode interpreter for a Python subset
- Pros: Faster, smaller
- Cons: Limited stdlib, no C extensions

**Recommended**: Option A with zygote snapshots (pre-import common modules).

#### M6.4 — Tool Dispatcher (`os/tool_dispatch.inc`)

```nasm
; tool_dispatch(slot_ctx, tool_name, tool_args_json) -> result_json
; 1. Parse tool_name from token stream
; 2. Check capability policy
; 3. If GPU-capable: execute inline, return result
; 4. If JAIL-required: queue to host jail ring (M7)
; 5. If DENY: return error JSON
```

**Exit Gate M6**: Execute the shell corpus from GCPU's `tests/sh_fuzz.py` with 95%+ identical output to bash 5.0.

---

### M7 — Host Jail Escape Hatch (Optional)

**Goal**: For tools that genuinely need a host process (network, native builds), provide a secure fallback.

#### M7.1 — Jail Ring Protocol

The GPU cannot run `git clone` or `cargo build`. For these, we need a minimal host worker:

```
                 GPU                              Host (optional)
            ┌───────────┐                     ┌─────────────────┐
            │ Agent     │                     │ Jail Worker     │
            │ tool call │───jail_ring_req───▶│ (Python/bwrap)  │
            │ ...waits..│                     │ ┌─────────────┐ │
            │           │◀──jail_ring_resp───│ │ seccomp     │ │
            │ resume    │                     │ │ rlimits     │ │
            └───────────┘                     │ │ tmpfs quota │ │
                                              │ └─────────────┘ │
                                              └─────────────────┘
```

#### M7.2 — Jail Ring ABI (`os/jail_ring.inc`)

```nasm
struc jail_request_t
    .req_id:        resq 1      ; Unique request ID
    .slot_id:       resd 1      ; Requesting slot
    .tool_type:     resd 1      ; JAIL_BASH, JAIL_PYTHON, JAIL_GIT, ...
    .cwd_len:       resd 1
    .cwd:           resb 256    ; Current working directory
    .cmd_len:       resd 1
    .cmd:           resb 4096   ; Command to execute
    .stdin_len:     resd 1
    .stdin_ptr:     resq 1      ; Pointer to stdin data in shared memory
    .workspace_ptr: resq 1      ; Pointer to workspace snapshot
    .workspace_len: resq 1
endstruc

struc jail_response_t
    .req_id:        resq 1
    .exit_code:     resd 1
    .stdout_len:    resd 1
    .stdout_ptr:    resq 1
    .stderr_len:    resd 1
    .stderr_ptr:    resq 1
    .diff_ptr:      resq 1      ; Workspace diff (created/modified/deleted files)
    .diff_len:      resq 1
endstruc
```

#### M7.3 — Host Jail Worker (`jail/jail_worker.py`)

Minimal Python daemon that:
1. Polls shared memory for `jail_request_t`
2. Copies workspace snapshot to tmpfs
3. Runs command under bwrap + seccomp
4. Computes workspace diff
5. Posts `jail_response_t`

**Security**: The jail worker runs with minimal privileges. The GPU OS validates all paths and content before incorporating diffs.

**Exit Gate M7**: Complete GCPU's red-team suite (72 attacks) with 0 escapes.

---

### M8 — Agent Lifecycle & Multi-Agent Coordination

**Goal**: Full agent lifecycle management with parking, resumption, and forking.

#### M8.1 — Agent Context (`os/agent_ctx.inc`)

```nasm
struc agent_ctx_t
    .agent_id:          resq 1      ; Unique agent ID
    .slot_id:           resd 1      ; Hosting slot
    .state:             resd 1      ; RUNNING, PARKED, FORKED, TERMINATED
    .vfs_mount:         resq 1      ; Pointer to agent's VFS mount
    .kv_prefix_hash:    resq 1      ; For prefix cache sharing
    .kv_valid_len:      resq 1      ; Valid KV cache length
    .history_ptr:       resq 1      ; Full token history (VRAM)
    .history_len:       resq 1
    .tool_budget:       resd 1      ; Remaining tool calls
    .jail_budget:       resd 1      ; Remaining jail calls
    .net_budget:        resd 1      ; Remaining network calls
    .parent_agent:      resq 1      ; If forked, pointer to parent
    .fork_generation:   resd 1      ; COW generation counter
endstruc
```

#### M8.2 — Agent API Endpoints

Extend `/admin/*` with agent lifecycle:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/admin/slots/{id}/agents` | POST | Create agent in slot with initial workspace |
| `/admin/slots/{id}/agents/{aid}` | GET | Get agent state |
| `/admin/slots/{id}/agents/{aid}` | DELETE | Terminate agent, free resources |
| `/admin/slots/{id}/agents/{aid}/fork` | POST | COW fork agent (workspace + KV) |
| `/admin/slots/{id}/agents/{aid}/park` | POST | Park agent, keep KV warm |
| `/admin/slots/{id}/agents/{aid}/resume` | POST | Resume parked agent with tool result |

#### M8.3 — Agent Turn Loop

```
1. Receive /v1/agents/{aid}/turns POST with messages
2. If agent was PARKED:
   - Validate KV cache still valid (prefix hash)
   - If evicted, re-prefill from history
   - Append tool result tokens
3. Run inference until:
   - Stop token (turn complete)
   - Tool call detected (parse from token IDs)
4. If tool call:
   - Check capability policy
   - Execute tool (GPU or jail)
   - Tokenize result (special tokens disabled)
   - RESUME from step 3
5. Return final assistant message + workspace diff
```

#### M8.4 — Forking Semantics

Fork creates a new agent with:
- **Shared** (read-only until write): VFS blocks, KV cache prefix
- **Copied** (independent): agent_ctx, history, budgets

```
                    Agent A                    
                    ┌─────┐                    
                    │ VFS │◄─── blocks 0-99   
                    │ KV  │◄─── pages 0-50    
                    └─────┘                    
                       │ fork()                
           ┌───────────┴───────────┐          
           ▼                       ▼          
      Agent A                 Agent B         
      ┌─────┐                 ┌─────┐         
      │ VFS │ COW overlay     │ VFS │ COW overlay
      │ KV  │ (shared read)   │ KV  │ (shared read)
      └─────┘                 └─────┘         
         │                       │            
     write block 50          write block 51   
         ▼                       ▼            
    copy block 50           copy block 51    
    to A's overlay          to B's overlay   
```

**Exit Gate M8**: Fork 128 agents, run parallel patch-and-verify workload, complete in <1s (GCPU: 0.33s).

---

## Capability Policy

The policy engine runs **before** any tool execution:

```nasm
%define CAP_GPU         0x01    ; Execute on GPU (file tools, shell builtins)
%define CAP_JAIL        0x02    ; Requires host jail (git, cargo, npm)
%define CAP_NET         0x04    ; Requires network (curl, pip install)
%define CAP_HOSTFS      0x08    ; Requires host filesystem (prohibited by default)
%define CAP_DEVICE      0x10    ; Requires host device (prohibited by default)
%define CAP_ASK         0x80    ; Ask user before executing

struc capability_rule_t
    .pattern:       resb 64     ; Glob pattern for command
    .allowed:       resb 1      ; Bitmask of allowed capabilities
    .budget_cost:   resb 1      ; How much to deduct from budget
endstruc
```

**Default Policy**:

| Command Pattern | Capability | Notes |
|-----------------|------------|-------|
| `cat`, `ls`, `grep`, `echo`, ... | GPU | Pure VRAM |
| `python3 -c`, `python3 *.py` | GPU | Sandboxed interpreter |
| `bash -c` (simple) | GPU | GPU shell |
| `git status`, `git diff` | GPU | Read-only git operations |
| `git clone`, `git push` | JAIL+NET | Needs network |
| `pip install` | JAIL+NET | Needs network |
| `cargo build`, `make` | JAIL | Needs native toolchain |
| `curl`, `wget` | NET | Network only |
| `/etc/*`, `/home/*` | DENY | Host paths blocked |
| `nvidia-smi`, `/dev/nvidia*` | DENY | GPU device access blocked |

---

## Wire Protocol Extensions

### OpenAPI Additions (`schemas/appliance-admin-openapi.yaml`)

```yaml
paths:
  /admin/slots/{slot_id}/agents:
    post:
      summary: Create agent in slot
      requestBody:
        content:
          application/json:
            schema:
              type: object
              properties:
                system_prompt:
                  type: string
                workspace:
                  type: object
                  description: Initial files as {path: content}
                policy:
                  type: string
                  enum: [default, offline, gpu-only]
                budgets:
                  type: object
                  properties:
                    tool_calls: {type: integer}
                    jail_calls: {type: integer}
                    net_calls: {type: integer}
      responses:
        '201':
          description: Agent created
          content:
            application/json:
              schema:
                type: object
                properties:
                  agent_id: {type: string}
                  
  /v1/agents/{agent_id}/turns:
    post:
      summary: Run agent turn (inference + tools)
      requestBody:
        content:
          application/json:
            schema:
              type: object
              properties:
                messages:
                  type: array
                  items:
                    $ref: '#/components/schemas/Message'
                max_turns:
                  type: integer
                  default: 10
      responses:
        '200':
          description: Turn complete
          content:
            application/json:
              schema:
                type: object
                properties:
                  messages:
                    type: array
                    items:
                      $ref: '#/components/schemas/Message'
                  workspace_diff:
                    type: object
                  tool_calls_used:
                    type: integer
                  state:
                    type: string
                    enum: [completed, parked, terminated]
```

---

## Security Considerations

### Threat Model

**Trusted**: Ring-0 OS, slot allocator, VFS, policy engine  
**Untrusted**: Model outputs, tool call arguments, file content, network responses

### Mitigations

| Threat | Mitigation |
|--------|------------|
| Path traversal | Lexical normalization against `/workspace` root |
| Token injection | Tool results tokenized with `allow_special=False` |
| Resource exhaustion | Per-agent budgets, per-tool timeouts |
| Cross-slot access | Tagged allocator + GMMU isolation |
| Jail escape | seccomp + namespaces + rlimits + tmpfs |
| Network exfiltration | Egress proxy with domain allowlist |

### Audit Points

Every tool execution logs:
- Agent ID, slot ID, tool name, arguments (truncated)
- Capability used (GPU/JAIL/NET)
- Execution time, exit code
- Budget remaining

---

## Performance Targets

| Metric | Target | GCPU Reference |
|--------|--------|----------------|
| File read latency | < 50 µs | — |
| File write latency | < 100 µs | — |
| Shell builtin | < 500 µs | 372 µs median |
| VFS fork | < 100 µs | 15 µs |
| Agent resume (KV warm) | < 50 ms | 37.5 ms |
| Agent resume (KV cold) | < 200 ms | — |
| Jail round-trip | < 100 ms | 90 ms |

---

## Repository Layout (New Files)

```
gpu-mux/
├── 00-engine/baremetal/
│   ├── os/
│   │   ├── vfs.inc              # M5: VRAM filesystem
│   │   ├── vfs_ops.inc          # M5: VFS syscalls
│   │   ├── shell.inc            # M6: Shell interpreter
│   │   ├── shell_builtins.inc   # M6: cd, ls, cat, grep, ...
│   │   ├── shell_awk.inc        # M6: awk interpreter
│   │   ├── shell_jq.inc         # M6: jq interpreter
│   │   ├── python_vm.inc        # M6: Python VM (RISC-V soft-core)
│   │   ├── tool_dispatch.inc    # M6: Tool routing
│   │   ├── jail_ring.inc        # M7: Host jail protocol
│   │   ├── agent_ctx.inc        # M8: Agent lifecycle
│   │   ├── agent_fork.inc       # M8: COW forking
│   │   └── capability.inc       # Policy engine
│   ├── net/
│   │   ├── http_agents.inc      # M8: /v1/agents/* endpoints
│   │   └── ...
│   └── tests/
│       ├── test_vfs.py          # M5: VFS unit tests
│       ├── test_shell.py        # M6: Shell compatibility tests
│       ├── test_jail.py         # M7: Jail security tests
│       └── test_agents.py       # M8: Agent lifecycle tests
├── jail/
│   ├── jail_worker.py           # M7: Host jail daemon
│   ├── jail_policy.py           # M7: seccomp rules
│   └── Dockerfile               # M7: Minimal jail container
├── schemas/
│   └── appliance-admin-openapi.yaml  # Updated with agent endpoints
└── docs/
    ├── EMBEDDED_AGENT_OS.md     # This document
    └── ROADMAP.md               # Updated with M5-M8
```

---

## Open Questions

1. **Python VM strategy**: RISC-V soft-core (full CPython) vs custom interpreter (faster, limited)?
2. **Network stack**: Should the GPU OS have its own TCP/IP for `curl` without jail?
3. **Multi-GPU agents**: Can an agent span slots on different GPUs (tensor parallel)?
4. **Persistence**: Should agent workspaces survive reboots (persist to host)?
5. **MCP integration**: Should we expose tools via Model Context Protocol?

---

## References

- [GCPU README](https://github.com/Generated-Computers/GCPU/blob/main/README.md)
- [GCPU Sandbox Architecture](https://github.com/Generated-Computers/GCPU/blob/main/sandbox/README.md)
- [GCPU Core Engine](https://github.com/Generated-Computers/GCPU/blob/main/core/README.md)
- [gpu-mux Baremetal Spec](./BAREMETAL_APPLIANCE_SPEC.md)
- [gpu-mux Ring-0 Status](./RING0_MUX_STATUS.md)
