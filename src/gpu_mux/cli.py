"""Command-line interface for the bare-metal `gpu-mux` daemon and client."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from typing import Any
import urllib.error
import urllib.request

from .catalog import BaremetalEngineRegistry, HostNodeView, build_model_spec
from .contracts import GpuHostLease, LeasePolicy
from .planner import BestFitLeasePlanner
from .probe import PhysicalGpuInfo, check_nvrm_abi_compatible, discover_host_gpus, host_cpu_ram_stats
from .server import create_http_server
from .supervisor import GpuMuxSupervisor


def _http_json(url: str, *, method: str = "GET", payload: Any = None, token: str = "") -> Any:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {err_body}") from exc


def _parse_gpus_arg(raw: str) -> set[int] | None:
    s = (raw or "").strip()
    if not s or s.lower() == "all":
        return None
    return {int(x.strip()) for x in s.split(",") if x.strip()}


def cmd_serve(args: argparse.Namespace) -> int:
    policy = LeasePolicy(
        enable_cpu_first=args.enable_cpu_first,
        baremetal_system_reserve_mb=args.system_reserve_mb,
        userland_system_reserve_mb=args.system_reserve_mb,
        default_max_slots_per_lease=args.max_slots,
    )
    sup = GpuMuxSupervisor(
        node_id=args.node_id,
        allowed_gpus=_parse_gpus_arg(args.gpus),
        policy=policy,
        default_engine=args.default_engine,
        ready_timeout_sec=args.ready_timeout,
    )
    if args.bootstrap_json:
        with open(args.bootstrap_json, "r", encoding="utf-8") as fh:
            for item in json.load(fh):
                sup.create_endpoint(item)

    srv = create_http_server(sup, host=args.host, port=args.port, admin_token=args.admin_token)

    def _stop(_sig: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        sup.shutdown()
    return 0


def _resolve_url(args: argparse.Namespace, default: str = "") -> str:
    return getattr(args, "sub_url", "") or getattr(args, "url", "") or os.environ.get("GPU_MUX_URL", "") or default


def cmd_status(args: argparse.Namespace) -> int:
    target_url = _resolve_url(args, default="")
    if target_url:
        out = _http_json(f"{target_url.rstrip('/')}/admin/status", token=args.admin_token)
    else:
        gpus = discover_host_gpus(_parse_gpus_arg(args.gpus))
        nvrm_ok, nvrm_msg = check_nvrm_abi_compatible()
        out = {
            "nvrm_abi": {"compatible": nvrm_ok, "detail": nvrm_msg},
            "gpus": [g.__dict__ for g in gpus],
        }
    print(json.dumps(out, indent=2))
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    target_url = _resolve_url(args, default="http://127.0.0.1:18080")
    payload: dict[str, Any] = {
        "endpoint_id": args.endpoint_id,
        "model": args.model,
        "source_type": args.source_type,
        "source_uri": args.source_uri,
        "mmproj_uri": args.mmproj_uri,
        "pipeline_tag": args.pipeline_tag,
        "artifact_format": args.artifact_format,
        "vram_quota_bytes": args.vram_mb * 1024 * 1024 if args.vram_mb > 0 else 0,
        "ctx_max": args.ctx_max,
        "engine_id": args.engine,
    }
    if args.gpu is not None:
        payload["gpu_index"] = args.gpu
    out = _http_json(f"{target_url.rstrip('/')}/admin/endpoints", method="POST", payload=payload, token=args.admin_token)
    print(json.dumps(out, indent=2))
    return 0


def cmd_down(args: argparse.Namespace) -> int:
    target_url = _resolve_url(args, default="http://127.0.0.1:18080")
    ep_id = args.endpoint_id_opt or args.endpoint_id_pos
    if not ep_id:
        raise ValueError("endpoint_id is required")
    out = _http_json(
        f"{target_url.rstrip('/')}/admin/endpoints/{ep_id}",
        method="DELETE",
        token=args.admin_token,
    )
    print(json.dumps(out, indent=2))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    gpus = discover_host_gpus(_parse_gpus_arg(args.gpus))
    if not gpus and args.synthetic_vram_mb > 0:
        gpus = [
            PhysicalGpuInfo(
                index=i,
                vendor="nvidia",
                arch_family="ampere",
                model="Synthetic-GPU",
                compute_cap="8.6",
                vram_mb=args.synthetic_vram_mb,
                pcie_addr=f"0000:0{i + 1}:00.0",
                free_vram_mb=args.synthetic_vram_mb,
            )
            for i in range(args.synthetic_count)
        ]
    cpus, ram_mb = host_cpu_ram_stats()
    node = HostNodeView(node_id="plan-node", accelerators=tuple(gpus), free_cpu=cpus, free_ram_mb=ram_mb)
    planner = BestFitLeasePlanner(BaremetalEngineRegistry(), LeasePolicy(enable_cpu_first=False))
    leases: dict[str, GpuHostLease] = {}
    steps: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(args.models.split(",")):
        part = raw_item.strip()
        if not part:
            continue
        model_id, _, pipe = part.partition(":")
        spec = build_model_spec(model_id, pipeline_tag=pipe)
        plan = planner.plan_endpoint(f"ep-{idx}", spec, [node], list(leases.values()))
        if plan.lease is not None:
            from dataclasses import replace

            leases[plan.lease.lease_id] = replace(plan.lease, state="READY")
        steps.append(
            {
                "endpoint_id": f"ep-{idx}",
                "model": spec.model_id,
                "pipeline_tag": spec.pipeline_tag,
                "action": plan.action,
                "engine_id": plan.engine_id,
                "quota_mb": plan.quota.total_mb,
                "lease_id": plan.lease.lease_id if plan.lease else None,
                "slot_id": plan.slot.slot_id if plan.slot else None,
                "free_lease_vram_mb": plan.lease.free_allocatable_vram_mb if plan.lease else None,
            }
        )
    print(json.dumps({"gpus": len(gpus), "placements": steps}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpu-mux", description="Bare-metal multi-endpoint GPU multiplexer")
    p.add_argument("--url", default="", help="Control-plane base URL (or GPU_MUX_URL)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_serve = sub.add_parser("serve", help="Run the gpu-mux control-plane and OpenAI router")
    s_serve.add_argument("--host", default="0.0.0.0")
    s_serve.add_argument("--port", type=int, default=18080)
    s_serve.add_argument("--gpus", default="all", help="Comma-separated GPU indices or 'all'")
    s_serve.add_argument("--max-slots", type=int, default=8)
    s_serve.add_argument("--system-reserve-mb", type=int, default=1024)
    s_serve.add_argument("--default-engine", default="auto")
    s_serve.add_argument("--node-id", default="local-baremetal")
    s_serve.add_argument("--ready-timeout", type=float, default=120.0)
    s_serve.add_argument("--enable-cpu-first", action="store_true")
    s_serve.add_argument("--bootstrap-json", default="")
    s_serve.add_argument("--admin-token", default=os.environ.get("GPU_MUX_ADMIN_TOKEN", ""))
    s_serve.set_defaults(func=cmd_serve)

    s_stat = sub.add_parser("status", help="Inspect daemon status or local bare-metal GPUs")
    s_stat.add_argument("--url", dest="sub_url", default="")
    s_stat.add_argument("--gpus", default="all")
    s_stat.add_argument("--admin-token", default=os.environ.get("GPU_MUX_ADMIN_TOKEN", ""))
    s_stat.set_defaults(func=cmd_status)

    s_up = sub.add_parser("up", help="Launch a model endpoint slot on a running daemon")
    s_up.add_argument("--url", dest="sub_url", default="")
    s_up.add_argument("--endpoint-id", required=True)
    s_up.add_argument("--model", required=True)
    s_up.add_argument("--source-type", default="local")
    s_up.add_argument("--source-uri", default="")
    s_up.add_argument("--mmproj-uri", default="")
    s_up.add_argument("--pipeline-tag", "--pipeline", dest="pipeline_tag", default="")
    s_up.add_argument("--artifact-format", "--format", dest="artifact_format", default="")
    s_up.add_argument("--vram-mb", type=int, default=0)
    s_up.add_argument("--ctx-max", type=int, default=8192)
    s_up.add_argument("--gpu", type=int, default=None)
    s_up.add_argument("--engine", default="auto")
    s_up.add_argument("--admin-token", default=os.environ.get("GPU_MUX_ADMIN_TOKEN", ""))
    s_up.set_defaults(func=cmd_up)

    s_dn = sub.add_parser("down", help="Stop and release an endpoint slot")
    s_dn.add_argument("--url", dest="sub_url", default="")
    s_dn.add_argument("endpoint_id_pos", nargs="?", default="", help="Endpoint ID to stop")
    s_dn.add_argument("--endpoint-id", dest="endpoint_id_opt", default="")
    s_dn.add_argument("--admin-token", default=os.environ.get("GPU_MUX_ADMIN_TOKEN", ""))
    s_dn.set_defaults(func=cmd_down)

    s_pl = sub.add_parser("plan", help="Dry-run Best-Fit placement across dl-catalog models")
    s_pl.add_argument("--models", required=True, help="Comma-separated model[:pipeline_tag] specs")
    s_pl.add_argument("--gpus", default="all")
    s_pl.add_argument("--synthetic-vram-mb", type=int, default=24576)
    s_pl.add_argument("--synthetic-count", type=int, default=1)
    s_pl.set_defaults(func=cmd_plan)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        sys.stderr.write(f"gpu-mux error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
