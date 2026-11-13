"""Tests for Part 3: Error sensitivity, Monte Carlo tolerance, and SLM+Camera optimization."""

from __future__ import annotations

import math
import torch

from optilab.sim.diffraction import (
    WavefieldGrid,
    angular_spectrum_propagate,
    apply_thin_lens,
    apply_zernike_aberration,
)
from optilab.twin.error_model import (
    InstrumentErrorSpec,
    compute_intensity_metrics,
    compute_jacobian_sensitivity,
    run_monte_carlo_tolerance,
)
from optilab.twin.slm_camera import (
    AlignmentErrorConfig,
    CameraSensorModel,
    SLMCameraOptimizer,
    SLMHardwareModel,
)


def test_jacobian_sensitivity_and_monte_carlo() -> None:
    grid = WavefieldGrid(nx=96, ny=96, dx_um=25.0, wavelength_nm=632.8)
    u0 = grid.make_gaussian_beam(waist_radius_mm=0.50)
    with torch.no_grad():
        ideal = angular_spectrum_propagate(apply_thin_lens(u0, grid, focal_length_mm=150.0), grid, distance_mm=150.0)
        ideal_peak = float(torch.max(torch.abs(ideal) ** 2).item())

    def metrics_fn(p: torch.Tensor) -> torch.Tensor:
        u = apply_thin_lens(
            u0, grid, focal_length_mm=150.0 * (1.0 + p[6]), decenter_mm=(p[0], p[1]), tilt_rad=(p[3], p[4])
        )
        u = apply_zernike_aberration(u, grid, p[7:], radius_mm=0.8)
        u_cam = angular_spectrum_propagate(u, grid, distance_mm=150.0 + p[2])
        return compute_intensity_metrics(torch.abs(u_cam) ** 2, grid, ideal_peak=ideal_peak)

    jac = compute_jacobian_sensitivity(
        metrics_fn,
        torch.zeros(11, dtype=grid.dtype),
        metric_names=["cx", "cy", "w", "strehl"],
    )
    assert jac["matrix"].shape == (4, 11)
    assert abs(jac["cx"][0]) > 0.5  # lateral decenter shifts centroid
    assert abs(jac["cy"][1]) > 0.5

    def mc_fn(perts: dict[str, torch.Tensor]) -> torch.Tensor:
        p = perts["l1"]
        u = apply_thin_lens(u0, grid, focal_length_mm=150.0 * (1.0 + p[6]), decenter_mm=(p[0], p[1]))
        u = apply_zernike_aberration(u, grid, p[7:], radius_mm=0.8)
        u_cam = angular_spectrum_propagate(u, grid, distance_mm=150.0 + p[2])
        return torch.abs(u_cam) ** 2

    mc = run_monte_carlo_tolerance(
        mc_fn,
        specs=[InstrumentErrorSpec("l1", pos_std_mm=(0.05, 0.05, 0.5), focal_rel_std=0.005, zernike_std_rad=0.1)],
        grid=grid,
        num_trials=20,
        seed=7,
    )
    assert mc.centroid_rms_mm > 0.0
    # Shorter randomly sampled focal lengths produce slightly higher peak intensity than nominal f
    assert 0.0 < mc.strehl_p10 <= mc.strehl_p50 <= mc.strehl_p90 <= 1.25


def test_slm_camera_wavefront_compensation_and_calibration() -> None:
    grid = WavefieldGrid(nx=128, ny=128, dx_um=25.0, wavelength_nm=632.8)
    slm = SLMHardwareModel(
        nx=128, ny=128, pixel_pitch_um=25.0, bit_depth=8, fill_factor=0.92, crosstalk_sigma_px=0.45
    )
    cam = CameraSensorModel(nx=128, ny=128, pixel_pitch_um=25.0)
    err_cfg = AlignmentErrorConfig(
        lens_decenter_x_mm=0.4,
        lens_decenter_y_mm=-0.3,
        lens_defocus_mm=4.0,
        zernike_coeffs_rad=[0.0, 0.0, 0.0, 1.0, 1.4, -0.7, 0.0, 0.5, 0.9],
    )
    opt = SLMCameraOptimizer(grid=grid, slm=slm, camera=cam, error_config=err_cfg)

    res = opt.optimize_wavefront_compensation(steps=80, lr=0.25)
    assert res.initial_strehl < 0.35
    assert res.final_strehl > 0.85
    assert res.strehl_gain > 2.5
    assert res.target_pcc > 0.90

    # Phase-diversity error calibration test
    probes = [
        torch.full((128, 128), math.pi, dtype=grid.dtype),
        math.pi + 1.5 * ((grid.X ** 2 + grid.Y ** 2) / (1.0 ** 2)),
        math.pi - 1.5 * ((grid.X ** 2 + grid.Y ** 2) / (1.0 ** 2)),
        math.pi + 1.2 * ((grid.X ** 2 - grid.Y ** 2) / (1.0 ** 2)),
    ]
    true_dx, true_dy, true_dz = 0.25, -0.18, 2.0
    with torch.no_grad():
        meas = [
            opt.forward_optical_bench(p, decenter_x_mm=true_dx, decenter_y_mm=true_dy, defocus_mm=true_dz)
            for p in probes
        ]
    est = opt.calibrate_alignment_errors_from_camera(meas, probes, steps=80, lr=0.03)
    assert abs(est["decenter_x_mm"] - true_dx) < 0.02
    assert abs(est["decenter_y_mm"] - true_dy) < 0.02
