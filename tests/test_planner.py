"""Unit tests for gpu_mux contracts and BestFitLeasePlanner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional
import unittest

from gpu_mux import (
    BestFitLeasePlanner,
    GpuHostLease,
    LeaseNotEligible,
    LeasePolicy,
    align_2mb,
    compute_slot_quota,
)


@dataclass(frozen=True)
class FakeAcc:
    vendor: str
    arch_family: str = "ampere"
    model: str = "RTX A5000"
    compute_cap: str = "8.6"
    vram_mb: int = 24576
    pcie_addr: str = "0000:01:00.0"


@dataclass(frozen=True)
class FakeModel:
    source: str = "hf"
    model_id: str = "Qwen/Qwen3-8B-GGUF"
    family: str = "qwen3"
    artifact_format: str = "gguf"
    quantization: str = "Q4_K_M"
    artifact_url: str = ""
    sha256: str = ""
    size_bytes: int = 5000 * 1024 * 1024
    estimated_vram_mb: int = 6000
    context_length: int = 8192
    pipeline_tag: str = "text-generation"
    requires_mmproj: bool = False
    min_gpus: int = 1


@dataclass(frozen=True)
class FakeEngine:
    engine_id: str
    vendor: str
    boot_mode: str = "linux-vm"
    formats: tuple[str, ...] = ("gguf", "asmbin")
    overhead_cpu: int = 2
    overhead_ram_mb: int = 2048
    overhead_os_disk_gb: int = 0
    nic_model: str = "virtio-net"
    firmware: str = "bios"
    machine_type: str = "q35"
    pci_rombar: Optional[int] = None
    efi_image_ref: str = ""
    api_port: int = 8080
    probe: object = None
    preferred_delivery: str = "host-cache-block"
    priority: int = 60
    max_gpus: int = 4

    def supports_model(self, model: FakeModel) -> tuple[bool, str]:
        if model.artifact_format not in self.formats:
            return False, "unsupported format"
        return True, "ok"

    def compatible_accelerator(
        self,
        accelerators: Iterable[FakeAcc],
        required_vram_mb: int,
        required_tier: str = "T1",
        min_gpus: int = 1,
    ) -> Optional[tuple[FakeAcc, str, str]]:
        matched = [a for a in accelerators if a.vendor == self.vendor]
        if min_gpus <= 1:
            for a in matched:
                if self.vendor == "cpu" or a.vram_mb >= required_vram_mb:
                    return a, "T1", "ok"
            return None
        if len(matched) >= min_gpus and sum(a.vram_mb for a in matched) >= required_vram_mb:
            return matched[0], "T1", "multi-gpu"
        return None


class FakeRegistry:
    def __init__(self, engines: list[FakeEngine]):
        self._map = {e.engine_id: e for e in engines}

    def get(self, engine_id: str) -> Optional[FakeEngine]:
        return self._map.get(engine_id)

    def ordered(self, preferred: str = "auto") -> list[FakeEngine]:
        if preferred != "auto":
            return [self._map[preferred]] if preferred in self._map else []
        return sorted(self._map.values(), key=lambda e: -e.priority)


@dataclass(frozen=True)
class FakeNode:
    node_id: str
    accelerators: tuple[FakeAcc, ...]
    online: bool = True
    free_cpu: int = 16
    free_ram_mb: int = 65536
    free_disk_gb: int = 100
    supported_boot_modes: frozenset[str] = frozenset({"multiboot-baremetal", "uefi-baremetal", "linux-vm"})
    supported_deliveries: frozenset[str] = frozenset({"host-cache-block"})
    owner_active: bool = False
    is_local: bool = True


class TestBestFitLeasePlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.gpu_eng = FakeEngine("llm-asm-uefi-mux", vendor="nvidia", boot_mode="uefi-baremetal", priority=100)
        self.cpu_eng = FakeEngine(
            "llm-asm-cpu-os", vendor="cpu", boot_mode="multiboot-baremetal", formats=("asmbin",), priority=80
        )
        self.registry = FakeRegistry([self.gpu_eng, self.cpu_eng])
        self.planner = BestFitLeasePlanner(self.registry)

    def test_2mb_alignment_and_quota(self) -> None:
        self.assertEqual(align_2mb(0), 0)
        self.assertEqual(align_2mb(1), 2)
        self.assertEqual(align_2mb(2047), 2048)
        m = FakeModel(size_bytes=1501 * 1024 * 1024, estimated_vram_mb=1901)
        q = compute_slot_quota(m)
        self.assertEqual(q.total_mb % 2, 0)
        self.assertGreaterEqual(q.total_mb, 1902)

    def test_cpu_first_offload_preserves_gpus(self) -> None:
        node = FakeNode(
            "node-a",
            accelerators=(
                FakeAcc(vendor="nvidia", model="RTX A5000", vram_mb=24576, pcie_addr="0000:01:00.0"),
                FakeAcc(vendor="cpu", model="EPYC", vram_mb=0, pcie_addr=""),
            ),
        )
        tiny = FakeModel(
            model_id="Qwen/Qwen3-0.6B",
            artifact_format="asmbin",
            size_bytes=640 * 1024 * 1024,
            estimated_vram_mb=1024,
        )
        plan = self.planner.plan_endpoint("ep-tiny", tiny, [node])
        self.assertEqual(plan.action, "boot_cpu_standalone")
        self.assertEqual(plan.engine_id, "llm-asm-cpu-os")
        self.assertIsNone(plan.lease)

    def test_best_fit_picks_8gb_over_24gb_gpu(self) -> None:
        gpu_8g = FakeAcc(vendor="nvidia", model="RTX 3070", vram_mb=8192, pcie_addr="0000:01:00.0")
        gpu_24g = FakeAcc(vendor="nvidia", model="RTX A5000", vram_mb=24576, pcie_addr="0000:41:00.0")
        node = FakeNode("node-a", accelerators=(gpu_24g, gpu_8g))
        m4b = FakeModel(model_id="Qwen/Qwen3-4B", size_bytes=2600 * 1024 * 1024, estimated_vram_mb=3400)

        plan = self.planner.plan_endpoint("ep-4b", m4b, [node])
        self.assertEqual(plan.action, "boot_lease")
        self.assertEqual(plan.accelerators[0].pcie_addr, "0000:01:00.0")

        # Now a 19 GiB model still fits on the untouched 24 GiB GPU!
        lease_8g = GpuHostLease(
            lease_id=plan.lease.lease_id,
            node_id="node-a",
            engine_id="llm-asm-uefi-mux",
            boot_mode="uefi-baremetal",
            accelerators=(gpu_8g,),
            system_reserve_mb=768,
            state="READY",
            slots=plan.lease.slots,
        )
        m32b = FakeModel(model_id="Qwen/Qwen3-32B", size_bytes=18000 * 1024 * 1024, estimated_vram_mb=20480)
        plan_big = self.planner.plan_endpoint("ep-32b", m32b, [node], active_leases=[lease_8g])
        self.assertEqual(plan_big.action, "boot_lease")
        self.assertEqual(plan_big.accelerators[0].pcie_addr, "0000:41:00.0")

    def test_reuse_active_lease_packs_multiple_endpoints(self) -> None:
        gpu_24g = FakeAcc(vendor="nvidia", model="RTX A5000", vram_mb=24576, pcie_addr="0000:41:00.0")
        node = FakeNode("node-a", accelerators=(gpu_24g,))
        m8b = FakeModel(size_bytes=5000 * 1024 * 1024, estimated_vram_mb=6200)

        first = self.planner.plan_endpoint("ep-1", m8b, [node])
        self.assertEqual(first.action, "boot_lease")
        ready_lease = GpuHostLease(
            lease_id=first.lease.lease_id,
            node_id="node-a",
            engine_id=first.engine_id,
            boot_mode="uefi-baremetal",
            accelerators=(gpu_24g,),
            system_reserve_mb=768,
            state="READY",
            slots=first.lease.slots,
        )

        m_embed = FakeModel(model_id="BAAI/bge-m3", size_bytes=1200 * 1024 * 1024, estimated_vram_mb=2400)
        second = self.planner.plan_endpoint("ep-2", m_embed, [node], active_leases=[ready_lease])
        self.assertEqual(second.action, "reuse_lease")
        self.assertEqual(second.slot.slot_id, 1)
        self.assertEqual(len(second.lease.slots), 2)

    def test_idle_lease_reclaim_and_on_demand_eviction(self) -> None:
        gpu_24g = FakeAcc(vendor="nvidia", model="RTX A5000", vram_mb=24576, pcie_addr="0000:41:00.0")
        node = FakeNode("node-a", accelerators=(gpu_24g,))
        idle_lease = GpuHostLease(
            lease_id="lease-idle01",
            node_id="node-a",
            engine_id="vllm-other",
            boot_mode="linux-vm",
            accelerators=(gpu_24g,),
            system_reserve_mb=1024,
            state="READY",
            slots=(),
            idle_since_epoch=100.0,
        )
        reclaim = self.planner.reclaimable_leases([idle_lease], now_epoch=500.0)
        self.assertEqual([l.lease_id for l in reclaim], ["lease-idle01"])

        m8b = FakeModel(size_bytes=5000 * 1024 * 1024, estimated_vram_mb=6200)
        plan = self.planner.plan_endpoint(
            "ep-new", m8b, [node], active_leases=[idle_lease], requested_engine="llm-asm-uefi-mux"
        )
        self.assertEqual(plan.action, "boot_lease")
        self.assertEqual(plan.evict_lease_ids, ("lease-idle01",))

        no_evict_planner = BestFitLeasePlanner(
            self.registry, LeasePolicy(allow_idle_lease_eviction=False)
        )
        with self.assertRaises(LeaseNotEligible):
            no_evict_planner.plan_endpoint(
                "ep-new", m8b, [node], active_leases=[idle_lease], requested_engine="llm-asm-uefi-mux"
            )


if __name__ == "__main__":
    unittest.main()

