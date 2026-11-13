"""Part 2: Ideal Gaussian ABCD/q and PyTorch differentiable diffraction simulation."""

from optilab.sim.diffraction import (
    WavefieldGrid,
    angular_spectrum_propagate,
    apply_thin_lens,
    apply_zernike_aberration,
    zernike_basis,
)
from optilab.sim.gaussian import (
    BeamSamplePoint,
    ComponentBeamReport,
    GaussianBeamState,
    GaussianSimulationResult,
    abcd_propagate_q,
    complex_q_from_waist,
    curvature_radius_mm,
    divergence_half_angle_rad,
    propagate_gaussian_workbench,
    rayleigh_range_mm,
    spot_radius_mm,
    waist_offset_mm,
    waist_radius_mm,
)
from optilab.sim.camera_sim import simulate_camera_capture
from optilab.sim.tolerance import (
    DEFAULT_ERROR_SPEC,
    analyze_workbench_tolerance,
    normalize_error_spec,
)

__all__ = [
    "BeamSamplePoint",
    "ComponentBeamReport",
    "GaussianBeamState",
    "GaussianSimulationResult",
    "WavefieldGrid",
    "abcd_propagate_q",
    "angular_spectrum_propagate",
    "apply_thin_lens",
    "apply_zernike_aberration",
    "complex_q_from_waist",
    "curvature_radius_mm",
    "divergence_half_angle_rad",
    "propagate_gaussian_workbench",
    "rayleigh_range_mm",
    "spot_radius_mm",
    "waist_offset_mm",
    "waist_radius_mm",
    "zernike_basis",
    "DEFAULT_ERROR_SPEC",
    "analyze_workbench_tolerance",
    "normalize_error_spec",
    "simulate_camera_capture",
]
