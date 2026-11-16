"""Part 3: Differentiable Tier-3 Optical Bench Twin, SLM/Camera hardware models & closed-loop optimization."""

from optilab.twin.bench_twin import (
    CameraSensorModel,
    build_target_intensity_tensor,
    CompiledBenchWavefront,
    OptimizationResult,
    SLMHardwareModel,
    compile_bench_wavefront,
    default_torch_device,
    infer_alignment_errors_from_camera,
    optimize_slm_to_target,
)
from optilab.twin.triage import analyze_alignment_triage
__all__ = [
    "CameraSensorModel",
    "build_target_intensity_tensor",
    "CompiledBenchWavefront",
    "OptimizationResult",
    "SLMHardwareModel",
    "compile_bench_wavefront",
    "default_torch_device",
    "infer_alignment_errors_from_camera",
    "optimize_slm_to_target",
    "analyze_alignment_triage",
]
