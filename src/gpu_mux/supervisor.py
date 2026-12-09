"""Multi-GPU, multi-slot bare-metal endpoint supervisor."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Optional

from .backends import WorkerLaunchSpec, build_worker_launch
from .catalog import BaremetalEngineRegistry, HostNodeView, build_model_spec
from .contracts import (
    EndpointSlot,
    GpuHostLease,
    LeaseNotEligible,
    LeasePolicy,
    PAGE_SIZE_BYTES,
    align_2mb,
    normalize_pipeline_tag,
)
from .planner import BestFitLeasePlanner
from .probe import PhysicalGpuInfo, allocate_free_port, discover_host_gpus, host_cpu_ram_stats, wait_http_ready


@dataclass
class ManagedWorker:
    lease_id: str
    slot: EndpointSlot
    gpu_indices: tuple[int, ...]
    launch: WorkerLaunchSpec
    requested_engine: str = "auto"
    proc: Optional[subprocess.Popen[bytes]] = None
    last_error: str = ""
    staged_weight_path: str = ""
    log_path: str = ""


class GpuMuxSupervisor:
    """Manages bare-metal GPU leases and up to `max_slots` worker processes per GPU."""

    def __init__(
        self,
        *,
        node_id: str = "local-baremetal",
        allowed_gpus: Optional[set[int]] = None,
        policy: Optional[LeasePolicy] = None,
        synthetic_gpus: Optional[list[PhysicalGpuInfo]] = None,
        default_engine: str = "auto",
        worker_host: str = "127.0.0.1",
        ready_timeout_sec: float = 120.0,
    ) -> None:
        self.node_id = node_id
        self.allowed_gpus = allowed_gpus
        self.policy = policy or LeasePolicy(enable_cpu_first=False, baremetal_system_reserve_mb=1024)
        self.synthetic_gpus = synthetic_gpus
        self.default_engine = default_engine
        self.worker_host = worker_host
        self.ready_timeout_sec = ready_timeout_sec
        self.registry = BaremetalEngineRegistry()
        self.planner = BestFitLeasePlanner(self.registry, self.policy)
        self._lock = threading.RLock()
        self._leases: dict[str, GpuHostLease] = {}
        self._workers: dict[str, ManagedWorker] = {}
        self._staging_dir = tempfile.mkdtemp(prefix="gpu-mux-weights-")

    def _current_gpus(self) -> list[PhysicalGpuInfo]:
        if self.synthetic_gpus is not None:
            return list(self.synthetic_gpus)
        return discover_host_gpus(self.allowed_gpus)

    def _effective_gpus_for_planning(self, gpus: list[PhysicalGpuInfo]) -> list[PhysicalGpuInfo]:
        leased_addrs = {
            acc.pcie_addr
            for lease in self._leases.values()
            if lease.state in ("BOOTING", "READY")
            for acc in lease.accelerators
        }
        effective: list[PhysicalGpuInfo] = []
        for g in gpus:
            if g.pcie_addr in leased_addrs:
                effective.append(g)
            else:
                usable_mb = g.free_vram_mb if g.free_vram_mb > 0 else g.vram_mb
                effective.append(replace(g, vram_mb=align_2mb(usable_mb)))
        return effective

    def create_endpoint(self, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint_id = str(payload.get("endpoint_id") or "").strip()
        model_id = str(payload.get("model") or payload.get("model_id") or "").strip()
        if not endpoint_id or not model_id:
            raise KeyError("Both 'endpoint_id' and 'model' (or 'model_id') are required")
        source_type = str(payload.get("source_type") or "local")
        source_uri = str(payload.get("source_uri") or "")
        mmproj_uri = str(payload.get("mmproj_uri") or "")
        pipeline_tag = str(payload.get("pipeline_tag") or "")
        artifact_format = str(payload.get("artifact_format") or "")
        family = str(payload.get("family") or "")
        vram_quota_bytes = int(payload.get("vram_quota_bytes") or 0)
        if not vram_quota_bytes and payload.get("vram_mb"):
            vram_quota_bytes = int(payload["vram_mb"]) * 1024 * 1024
        ctx_max = int(payload.get("ctx_max") or 8192)
        engine_override = str(payload.get("engine_id") or payload.get("engine") or self.default_engine)
        pref_gpu = payload.get("gpu_index")

        spec = build_model_spec(
            model_id,
            source_uri=source_uri,
            source_type=source_type,
            pipeline_tag=pipeline_tag,
            artifact_format=artifact_format,
            family=family,
            vram_quota_bytes=vram_quota_bytes,
            ctx_max=ctx_max,
            mmproj_uri=mmproj_uri,
        )

        with self._lock:
            if endpoint_id in self._workers:
                raise ValueError(f"endpoint_id '{endpoint_id}' already exists")
            gpus = self._current_gpus()
            if pref_gpu is not None:
                gpus = [g for g in gpus if g.index == int(pref_gpu)]
            plan_gpus = self._effective_gpus_for_planning(gpus)
            cpus, free_ram_mb = host_cpu_ram_stats()
            node = HostNodeView(
                node_id=self.node_id,
                accelerators=tuple(plan_gpus),
                free_cpu=cpus,
                free_ram_mb=free_ram_mb,
            )
            active = [
                l
                for l in self._leases.values()
                if pref_gpu is None or any(getattr(a, "index", -1) == int(pref_gpu) for a in l.accelerators)
            ]
            plan_engine = "auto"
            if engine_override not in ("auto", "mock", "baremetal-mux"):
                sub_eng = self.registry.get(engine_override)
                if sub_eng is None:
                    raise LeaseNotEligible([f"unknown engine: {engine_override}"])
                ok, reason = sub_eng.supports_model(spec)
                if not ok:
                    raise LeaseNotEligible([reason])
                if sub_eng.boot_mode != "baremetal-process" or sub_eng.nvrm_abi_exact:
                    plan_engine = engine_override

            plan = self.planner.plan_endpoint(
                endpoint_id=endpoint_id,
                model=spec,
                nodes=[node],
                active_leases=active,
                requested_engine=plan_engine,
                target_context_length=ctx_max,
            )
            for ev_id in plan.evict_lease_ids:
                self._leases.pop(ev_id, None)

            if plan.action == "boot_cpu_standalone":
                gpu_indices: tuple[int, ...] = ()
                gpu_uuids: tuple[str, ...] = ()
                total_gpu_mb = 0
                lease_id = f"cpu-{endpoint_id}"
                slot = EndpointSlot(
                    slot_id=0,
                    endpoint_id=endpoint_id,
                    model_id=spec.model_id,
                    family=spec.family,
                    quota=plan.quota,
                    context_length=ctx_max,
                    state="ALLOCATED",
                    pipeline_tag=spec.pipeline_tag,
                    artifact_format=spec.artifact_format,
                    source_type=source_type,
                    source_uri=spec.artifact_url,
                    mmproj_uri=mmproj_uri,
                )
            else:
                assert plan.lease is not None and plan.slot is not None
                lease = replace(plan.lease, state="READY")
                slot = replace(plan.slot, mmproj_uri=mmproj_uri, source_uri=spec.artifact_url, source_type=source_type)
                lease = self._update_lease_slot(lease, slot)
                self._leases[lease.lease_id] = lease
                lease_id = lease.lease_id
                gpu_indices = tuple(int(getattr(a, "index", 0)) for a in lease.accelerators)
                gpu_uuids = tuple(str(getattr(a, "uuid", "") or "") for a in lease.accelerators)
                total_gpu_mb = max(2048, lease.total_vram_mb)

            port = allocate_free_port(self.worker_host)
            slot = replace(slot, backend_port=port)
            if lease_id in self._leases:
                self._leases[lease_id] = self._update_lease_slot(self._leases[lease_id], slot)

            launch = build_worker_launch(
                slot_id=slot.slot_id,
                endpoint_id=endpoint_id,
                model_id=spec.model_id,
                source_uri=spec.artifact_url,
                mmproj_uri=mmproj_uri,
                pipeline_tag=spec.pipeline_tag,
                artifact_format=spec.artifact_format,
                port=port,
                gpu_indices=gpu_indices,
                gpu_uuids=gpu_uuids,
                vram_quota_mb=slot.quota.total_mb,
                total_gpu_vram_mb=total_gpu_mb or 24576,
                ctx_max=ctx_max,
                requested_engine=engine_override,
                host=self.worker_host,
            )
            mw = ManagedWorker(
                lease_id=lease_id,
                slot=slot,
                gpu_indices=gpu_indices,
                launch=launch,
                requested_engine=engine_override,
            )
            self._workers[endpoint_id] = mw

        if source_type != "http-put":
            try:
                self._spawn_and_wait(mw)
            except Exception:
                self.delete_endpoint(endpoint_id)
                raise
        return self.serialize_slot(mw)

    @staticmethod
    def _update_lease_slot(lease: GpuHostLease, updated: EndpointSlot) -> GpuHostLease:
        new_slots = tuple(updated if s.endpoint_id == updated.endpoint_id else s for s in lease.slots)
        return replace(lease, slots=new_slots)

    def _set_slot_state(self, mw: ManagedWorker, state: str, error: str = "") -> None:
        with self._lock:
            mw.slot = replace(mw.slot, state=state)  # type: ignore[arg-type]
            mw.last_error = error
            if mw.lease_id in self._leases:
                self._leases[mw.lease_id] = self._update_lease_slot(self._leases[mw.lease_id], mw.slot)

    @staticmethod
    def _tail_file(path: str, max_chars: int = 600) -> str:
        if not path or not os.path.isfile(path):
            return ""
        try:
            with open(path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 4096))
                return fh.read().decode("utf-8", errors="replace").strip()[-max_chars:]
        except OSError:
            return ""

    def _spawn_and_wait(self, mw: ManagedWorker) -> None:
        self._set_slot_state(mw, "LOADING")
        os.makedirs(self._staging_dir, exist_ok=True)
        log_path = os.path.join(self._staging_dir, f"worker-slot-{mw.slot.slot_id}.log")
        mw.log_path = log_path
        try:
            log_fh = open(log_path, "wb")
            try:
                proc = subprocess.Popen(
                    mw.launch.argv,
                    env=mw.launch.env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            finally:
                log_fh.close()
            mw.proc = proc
        except Exception as exc:
            self._set_slot_state(mw, "ERROR", str(exc))
            raise RuntimeError(f"Failed to launch worker for {mw.slot.endpoint_id}: {exc}") from exc

        deadline = time.monotonic() + self.ready_timeout_sec
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = self._tail_file(log_path)
                self._set_slot_state(mw, "ERROR", f"exited({proc.returncode}): {out}")
                raise RuntimeError(f"Worker {mw.slot.endpoint_id} exited early: {mw.last_error}")
            ok, _ = wait_http_ready(mw.launch.health_url, timeout_sec=1.2, poll_sec=0.25)
            if ok:
                self._set_slot_state(mw, "READY")
                return
        out = self._tail_file(log_path)
        self._terminate_proc(proc)
        self._set_slot_state(mw, "ERROR", f"readiness timeout: {out}")
        raise RuntimeError(f"Worker {mw.slot.endpoint_id} timed out waiting for {mw.launch.health_url}: {out}")

    def upload_slot_weights(
        self, lease_or_slot: int | str, raw_bytes: bytes, expected_sha256: str = ""
    ) -> dict[str, Any]:
        if expected_sha256:
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest.lower() != expected_sha256.lower():
                raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {digest}")

        with self._lock:
            target: Optional[ManagedWorker] = None
            if isinstance(lease_or_slot, str) and lease_or_slot in self._workers:
                target = self._workers[lease_or_slot]
            else:
                sid = int(lease_or_slot)
                for w in self._workers.values():
                    if w.slot.slot_id == sid:
                        target = w
                        break
            if target is None:
                raise KeyError(f"slot {lease_or_slot} not found")
            ext = ".gguf" if target.slot.artifact_format == "gguf" else ".bin"
            dest = os.path.join(self._staging_dir, f"{target.slot.endpoint_id}{ext}")
            with open(dest, "wb") as fh:
                fh.write(raw_bytes)
            target.staged_weight_path = dest
            target.slot = replace(target.slot, source_uri=dest)
            lease_vram = self._leases[target.lease_id].total_vram_mb if target.lease_id in self._leases else 24576
            target.launch = build_worker_launch(
                slot_id=target.slot.slot_id,
                endpoint_id=target.slot.endpoint_id,
                model_id=target.slot.model_id,
                source_uri=dest,
                mmproj_uri=target.slot.mmproj_uri,
                pipeline_tag=target.slot.pipeline_tag,
                artifact_format=target.slot.artifact_format,
                port=target.slot.backend_port,
                gpu_indices=target.gpu_indices,
                vram_quota_mb=target.slot.quota.total_mb,
                total_gpu_vram_mb=lease_vram or 24576,
                ctx_max=target.slot.context_length,
                requested_engine=target.requested_engine or self.default_engine,
                host=self.worker_host,
            )

        self._spawn_and_wait(target)
        return self.serialize_slot(target)

    @staticmethod
    def _terminate_proc(proc: Optional[subprocess.Popen[bytes]]) -> None:
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def delete_endpoint(self, key: str) -> dict[str, Any]:
        with self._lock:
            mw = self._workers.pop(key, None)
            if mw is None and key.isdigit():
                sid = int(key)
                for eid, cand in list(self._workers.items()):
                    if cand.slot.slot_id == sid:
                        mw = self._workers.pop(eid)
                        break
            if mw is None:
                raise KeyError(f"endpoint/slot '{key}' not found")
            if mw.lease_id in self._leases:
                updated = self._leases[mw.lease_id].without_endpoint(mw.slot.endpoint_id, now_epoch=time.time())
                if not updated.slots:
                    self._leases.pop(mw.lease_id, None)
                else:
                    self._leases[mw.lease_id] = updated
        self._terminate_proc(mw.proc)
        if mw.staged_weight_path and os.path.isfile(mw.staged_weight_path):
            try:
                os.remove(mw.staged_weight_path)
            except OSError:
                pass
        return {"released": mw.slot.endpoint_id, "slot_id": mw.slot.slot_id}

    def resolve_ready_worker(
        self, *, endpoint_id: str = "", model_id: str = "", pipeline_tag: str = ""
    ) -> tuple[Optional[ManagedWorker], int, str]:
        with self._lock:
            if endpoint_id:
                mw = self._workers.get(endpoint_id)
                if mw is None:
                    return None, 404, f"unknown endpoint_id '{endpoint_id}'"
                if mw.slot.state == "LOADING":
                    return None, 503, f"endpoint '{endpoint_id}' is LOADING"
                if mw.slot.state != "READY":
                    return None, 503, f"endpoint '{endpoint_id}' in state {mw.slot.state}"
                return mw, 200, "ok"

            norm_pipe = normalize_pipeline_tag(pipeline_tag) if pipeline_tag else ""
            for mw in self._workers.values():
                if model_id and mw.slot.model_id != model_id and mw.slot.endpoint_id != model_id:
                    continue
                if norm_pipe and mw.slot.pipeline_tag != norm_pipe:
                    continue
                if mw.slot.state == "READY":
                    return mw, 200, "ok"
                if mw.slot.state == "LOADING":
                    return None, 503, f"slot {mw.slot.endpoint_id} is LOADING"
            return None, 404, "no matching READY endpoint slot"

    @staticmethod
    def serialize_slot(mw: ManagedWorker) -> dict[str, Any]:
        s = mw.slot
        pid = mw.proc.pid if mw.proc is not None and mw.proc.poll() is None else None
        return {
            "slot_id": s.slot_id,
            "lease_id": mw.lease_id,
            "state": s.state,
            "endpoint_id": s.endpoint_id,
            "model": s.model_id,
            "family": s.family,
            "pipeline_tag": s.pipeline_tag,
            "artifact_format": s.artifact_format,
            "gpu_indices": list(mw.gpu_indices),
            "backend_port": s.backend_port,
            "backend_kind": mw.launch.backend_kind,
            "worker_pid": pid,
            "vram_quota_bytes": s.quota.total_mb * 1024 * 1024,
            "vram_used_bytes": s.quota.total_mb * 1024 * 1024 if s.state == "READY" else 0,
            "ctx_max": s.context_length,
            "active_requests": 0,
        }

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            now = int(time.time())
            return [
                {
                    "id": mw.slot.model_id,
                    "endpoint_id": mw.slot.endpoint_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "gpu-mux",
                    "pipeline_tag": mw.slot.pipeline_tag,
                    "artifact_format": mw.slot.artifact_format,
                    "gpu_indices": list(mw.gpu_indices),
                    "state": mw.slot.state,
                }
                for mw in self._workers.values()
                if mw.slot.state == "READY"
            ]

    def status_snapshot(self) -> dict[str, Any]:
        gpus = self._current_gpus()
        with self._lock:
            slots = [self.serialize_slot(mw) for mw in self._workers.values()]
            leases = list(self._leases.values())

        total_vram_mb = sum(g.vram_mb for g in gpus)
        reserve_mb = self.policy.system_reserve_for_boot_mode("baremetal-process") * len(gpus) if gpus else 0
        booked_mb = sum(l.used_slot_vram_mb for l in leases)
        free_mb = max(0, total_vram_mb - reserve_mb - booked_mb)
        first = gpus[0] if gpus else None
        return {
            "lease_id": leases[0].lease_id if len(leases) == 1 else f"host-{self.node_id}",
            "engine_id": "gpu-mux-baremetal",
            "gpu": {
                "vendor": first.vendor if first else "cpu",
                "model": first.model if first else "CPU-only",
                "pci_bdf": first.pcie_addr if first else "0000:00:00.0",
                "compute_cap": first.compute_cap if first else "0.0",
                "temp_c": max((g.temp_c for g in gpus), default=0),
                "pstate": first.pstate if first else "P0",
                "count": len(gpus),
                "devices": [
                    {
                        "index": g.index,
                        "model": g.model,
                        "pci_bdf": g.pci_bdf if hasattr(g, "pci_bdf") else g.pcie_addr,
                        "vram_total_mb": g.vram_mb,
                        "vram_used_mb": g.used_vram_mb,
                        "vram_free_mb": g.free_vram_mb,
                        "temp_c": g.temp_c,
                    }
                    for g in gpus
                ],
            },
            "vram": {
                "page_size_bytes": PAGE_SIZE_BYTES,
                "total_bytes": total_vram_mb * 1024 * 1024,
                "system_reserve_bytes": reserve_mb * 1024 * 1024,
                "allocated_bytes": booked_mb * 1024 * 1024,
                "free_bytes": free_mb * 1024 * 1024,
                "free_pages_2mb": free_mb // 2,
            },
            "leases": [
                {
                    "lease_id": l.lease_id,
                    "engine_id": l.engine_id,
                    "state": l.state,
                    "gpu_indices": [getattr(a, "index", 0) for a in l.accelerators],
                    "allocatable_vram_mb": l.allocatable_vram_mb,
                    "free_allocatable_vram_mb": l.free_allocatable_vram_mb,
                    "slot_count": len(l.slots),
                    "max_slots": l.max_slots,
                }
                for l in leases
            ],
            "max_slots": self.policy.default_max_slots_per_lease * max(1, len(gpus)),
            "slots": slots,
        }

    def shutdown(self) -> None:
        with self._lock:
            keys = list(self._workers.keys())
        for k in keys:
            try:
                self.delete_endpoint(k)
            except Exception:
                pass
        shutil.rmtree(self._staging_dir, ignore_errors=True)

