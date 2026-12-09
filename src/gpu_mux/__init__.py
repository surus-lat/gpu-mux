"""gpu_mux: Bare-metal multi-endpoint GPU multiplexer and Best-Fit VRAM lease scheduler."""
from __future__ import annotations

from .catalog import (
    ALL_PIPELINES,
    DL_CATALOG_DOMAINS,
    BaremetalEngine,
    BaremetalEngineRegistry,
    HostNodeView,
    ModelSpec,
    build_model_spec,
)
from .contracts import (
    DOMAIN_TO_PIPELINE_TAG,
    PAGE_SIZE_BYTES,
    PAGE_SIZE_MB,
    PIPELINE_TO_OPENAI_ROUTE,
    AcceleratorLike,
    ArtifactFormat,
    EndpointSlot,
    EngineLike,
    EngineRegistryLike,
    GpuHostLease,
    LeaseAllocationPlan,
    LeaseNotEligible,
    LeasePolicy,
    LeaseState,
    ModelLike,
    NodeLike,
    PipelineTag,
    PlacementAction,
    SlotQuota,
    SlotState,
    WeightSourceType,
    align_2mb,
    compute_slot_quota,
    normalize_pipeline_tag,
)
from .planner import BestFitLeasePlanner
from .probe import PhysicalGpuInfo, check_nvrm_abi_compatible, discover_host_gpus
from .server import create_http_server
from .supervisor import GpuMuxSupervisor

__all__ = [
    "ALL_PIPELINES",
    "DL_CATALOG_DOMAINS",
    "DOMAIN_TO_PIPELINE_TAG",
    "PAGE_SIZE_BYTES",
    "PAGE_SIZE_MB",
    "PIPELINE_TO_OPENAI_ROUTE",
    "AcceleratorLike",
    "ArtifactFormat",
    "BaremetalEngine",
    "BaremetalEngineRegistry",
    "BestFitLeasePlanner",
    "EndpointSlot",
    "EngineLike",
    "EngineRegistryLike",
    "GpuHostLease",
    "GpuMuxSupervisor",
    "HostNodeView",
    "LeaseAllocationPlan",
    "LeaseNotEligible",
    "LeasePolicy",
    "LeaseState",
    "ModelLike",
    "ModelSpec",
    "NodeLike",
    "PhysicalGpuInfo",
    "PipelineTag",
    "PlacementAction",
    "SlotQuota",
    "SlotState",
    "WeightSourceType",
    "align_2mb",
    "build_model_spec",
    "check_nvrm_abi_compatible",
    "compute_slot_quota",
    "create_http_server",
    "discover_host_gpus",
    "normalize_pipeline_tag",
]

__version__ = "0.2.0"
