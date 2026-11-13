"""Part 3: Error modeling, sensitivity/Monte Carlo analysis, and SLM+Camera digital twin."""

from optilab.twin.error_model import (
    InstrumentErrorSpec,
    MonteCarloReport,
    compute_intensity_metrics,
    compute_jacobian_sensitivity,
    run_monte_carlo_tolerance,
)
from optilab.twin.slm_camera import (
    AlignmentErrorConfig,
    CameraSensorModel,
    OptimizationResult,
    SLMCameraOptimizer,
    SLMHardwareModel,
)

__all__ = [
    "AlignmentErrorConfig",
    "CameraSensorModel",
    "InstrumentErrorSpec",
    "MonteCarloReport",
    "OptimizationResult",
    "SLMCameraOptimizer",
    "SLMHardwareModel",
    "compute_intensity_metrics",
    "compute_jacobian_sensitivity",
    "run_monte_carlo_tolerance",
]
