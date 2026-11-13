"""Command-line end-to-end demo for OptiLab CAD, Gaussian/Diffraction Sim, and SLM+Camera Twin."""

from __future__ import annotations

import math
import numpy as np
import torch

from optilab.cad.constraints import (
    AxialDistanceConstraint,
    CoaxialConstraint,
    MirrorReflectionConstraint,
    OpticalBenchAssembly,
    TablePlaneConstraint,
    make_camera,
    make_laser_source,
    make_mirror,
    make_thin_lens,
)
from optilab.core.se3 import Pose6D
from optilab.sim.diffraction import (
    WavefieldGrid,
    angular_spectrum_propagate,
    apply_thin_lens,
    apply_zernike_aberration,
)
from optilab.sim.gaussian import propagate_gaussian_workbench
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


def main() -> None:
    print("=== OptiLab CAD & Differentiable Optical Digital Twin Demo ===\n")

    # ------------------------------------------------------------------
    # Part 1: 4f Folded Optical Bench SE(3) Geometric Constraint Solving
    # ------------------------------------------------------------------
    rng = np.random.default_rng(7)
    assembly = OpticalBenchAssembly()

    f1 = 100.0
    f2 = 150.0
    assembly.add_node(
        make_laser_source(
            "laser",
            pose=Pose6D(x=0.0, y=0.0, z=100.0, rx=0.0, ry=0.0, rz=0.0),
            fixed=True,
            wavelength_nm=632.8,
            waist_radius_mm=0.5,
        )
    )

    def jitter_pose(x: float, y: float, rz: float) -> Pose6D:
        return Pose6D(
            x=x + float(rng.uniform(-12.0, 12.0)),
            y=y + float(rng.uniform(-12.0, 12.0)),
            z=100.0 + float(rng.uniform(-8.0, 8.0)),
            rx=float(np.deg2rad(rng.uniform(-6.0, 6.0))),
            ry=float(np.deg2rad(rng.uniform(-6.0, 6.0))),
            rz=rz + float(np.deg2rad(rng.uniform(-7.0, 7.0))),
        )

    assembly.add_node(make_mirror("m1", pose=jitter_pose(150.0, 0.0, -math.pi / 4.0)))
    assembly.add_node(make_thin_lens("l1", focal_length_mm=f1, pose=jitter_pose(150.0, 100.0, math.pi / 2.0)))
    assembly.add_node(make_thin_lens("l2", focal_length_mm=f2, pose=jitter_pose(150.0, 100.0 + f1 + f2, math.pi / 2.0)))
    assembly.add_node(make_camera("cam", pose=jitter_pose(150.0, 100.0 + f1 + f2 + f2, math.pi / 2.0)))

    for nid in ["m1", "l1", "l2", "cam"]:
        assembly.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))

    assembly.add_constraint(MirrorReflectionConstraint("laser", "out", "m1", "normal", "l1", "in", bend_angle_deg=90.0))
    assembly.add_constraint(AxialDistanceConstraint("laser", "out", "m1", "normal", distance_mm=150.0))
    assembly.add_constraint(AxialDistanceConstraint("m1", "normal", "l1", "in", distance_mm=100.0))
    assembly.add_constraint(CoaxialConstraint("l1", "out", "l2", "in"))
    assembly.add_constraint(AxialDistanceConstraint("l1", "out", "l2", "in", distance_mm=f1 + f2))
    assembly.add_constraint(CoaxialConstraint("l2", "out", "cam", "in"))
    assembly.add_constraint(AxialDistanceConstraint("l2", "out", "cam", "in", distance_mm=f2))

    report = assembly.solve_constraints()
    segments = assembly.trace_optical_axis()
    print("[Part 1] SE(3) Geometric Constraint Solver")
    print(f"  Converged     : {report.converged} (nfev={report.iterations})")
    print(f"  Max Residual  : {report.max_residual:.3e}")
    print(f"  DoF Remaining : {report.dof_remaining} / {report.dof_total}")
    for seg in segments:
        print(f"  Segment {seg.from_node_id} -> {seg.to_node_id}: length={seg.length_mm:.4f} mm, dir={np.round(seg.direction, 4).tolist()}")

    # ------------------------------------------------------------------
    # Part 2: Ideal Gaussian ABCD/q Simulation
    # ------------------------------------------------------------------
    gauss = propagate_gaussian_workbench(assembly)
    print("\n[Part 2] Gaussian ABCD/q Propagation")
    print(f"  Final Spot Radius (Cam): wx={gauss.final_state.wx_mm:.5f} mm, wy={gauss.final_state.wy_mm:.5f} mm")
    print(f"  Cumulative Gouy Phase  : {gauss.final_state.gouy_phase_rad:.4f} rad")
    print(f"  Power Transmission     : {gauss.final_state.power_transmission:.6f}")

    # ------------------------------------------------------------------
    # Part 3: Error Sensitivity, Monte Carlo & SLM+Camera Compensation
    # ------------------------------------------------------------------
    grid = WavefieldGrid(nx=128, ny=128, dx_um=25.0, wavelength_nm=632.8)
    u0 = grid.make_gaussian_beam(waist_radius_mm=0.60)
    with torch.no_grad():
        ideal_focus = angular_spectrum_propagate(
            apply_thin_lens(u0, grid, focal_length_mm=200.0), grid, distance_mm=200.0
        )
        ideal_peak = float(torch.max(torch.abs(ideal_focus) ** 2).item())

    def path_metrics_fn(p: torch.Tensor) -> torch.Tensor:
        u = apply_thin_lens(
            u0, grid, focal_length_mm=200.0 * (1.0 + p[6]), decenter_mm=(p[0], p[1]), tilt_rad=(p[3], p[4])
        )
        u = apply_zernike_aberration(u, grid, p[7:], radius_mm=1.0)
        u_cam = angular_spectrum_propagate(u, grid, distance_mm=200.0 + p[2])
        intensity = torch.abs(u_cam) ** 2
        return compute_intensity_metrics(intensity, grid, ideal_peak=ideal_peak)

    jac = compute_jacobian_sensitivity(
        path_metrics_fn,
        torch.zeros(13, dtype=grid.dtype),
        metric_names=["cx_mm", "cy_mm", "w_mm", "strehl"],
    )
    print("\n[Part 3A] Autograd Jacobian Sensitivity & Monte Carlo Tolerance")
    print(f"  d(cx)/d(dx) = {jac['cx_mm'][0]:.4f}, d(cy)/d(dy) = {jac['cy_mm'][1]:.4f}")

    def mc_path_fn(perts: dict[str, torch.Tensor]) -> torch.Tensor:
        p = perts["lens1"]
        u = apply_thin_lens(
            u0, grid, focal_length_mm=200.0 * (1.0 + p[6]), decenter_mm=(p[0], p[1]), tilt_rad=(p[3], p[4])
        )
        u = apply_zernike_aberration(u, grid, p[7:], radius_mm=1.0)
        u_cam = angular_spectrum_propagate(u, grid, distance_mm=200.0 + p[2])
        return torch.abs(u_cam) ** 2

    mc_report = run_monte_carlo_tolerance(
        mc_path_fn,
        specs=[
            InstrumentErrorSpec(
                "lens1",
                pos_std_mm=(0.05, 0.05, 0.5),
                rot_std_mrad=(0.5, 0.5, 0.0),
                focal_rel_std=0.005,
                zernike_std_rad=0.15,
            )
        ],
        grid=grid,
        num_trials=24,
    )
    print(
        f"  MC Centroid RMS={mc_report.centroid_rms_mm:.4f} mm | "
        f"Strehl P10/P50/P90 = {mc_report.strehl_p10:.3f}/{mc_report.strehl_p50:.3f}/{mc_report.strehl_p90:.3f}"
    )

    slm_opt = SLMCameraOptimizer(
        grid=grid,
        slm=SLMHardwareModel(nx=128, ny=128, pixel_pitch_um=25.0, bit_depth=8, fill_factor=0.92, crosstalk_sigma_px=0.45),
        camera=CameraSensorModel(nx=128, ny=128, pixel_pitch_um=25.0),
        error_config=AlignmentErrorConfig(
            lens_decenter_x_mm=0.4,
            lens_decenter_y_mm=-0.3,
            lens_defocus_mm=4.0,
            zernike_coeffs_rad=[0.0, 0.0, 0.0, 1.0, 1.4, -0.7, 0.0, 0.5, 0.9],
        ),
    )
    opt_res = slm_opt.optimize_wavefront_compensation(steps=80, lr=0.35)
    print("\n[Part 3B] SLM + Camera Closed-Loop Wavefront Compensation")
    print(
        f"  Strehl: {opt_res.initial_strehl:.4f} -> {opt_res.final_strehl:.4f} "
        f"(gain={opt_res.strehl_gain:.2f}x, PCC={opt_res.target_pcc:.4f})"
    )

    # Phase diversity error calibration
    probes = [
        torch.full((128, 128), math.pi, dtype=grid.dtype),
        math.pi + 1.5 * ((grid.X ** 2 + grid.Y ** 2) / (1.0 ** 2)),
        math.pi - 1.5 * ((grid.X ** 2 + grid.Y ** 2) / (1.0 ** 2)),
        math.pi + 1.2 * ((grid.X ** 2 - grid.Y ** 2) / (1.0 ** 2)),
    ]
    true_dx, true_dy, true_dz = 0.25, -0.18, 2.5
    with torch.no_grad():
        meas = [
            slm_opt.forward_optical_bench(
                p, decenter_x_mm=true_dx, decenter_y_mm=true_dy, defocus_mm=true_dz
            )
            for p in probes
        ]
    est = slm_opt.calibrate_alignment_errors_from_camera(meas, probes, steps=80, lr=0.03)
    print("\n[Part 3C] Phase Diversity Alignment Error Calibration")
    print(
        f"  True (dx, dy, dz) = ({true_dx:.3f}, {true_dy:.3f}, {true_dz:.3f}) mm | "
        f"Est = ({est['decenter_x_mm']:.4f}, {est['decenter_y_mm']:.4f}, {est['defocus_mm']:.4f}) mm"
    )
    print("\nDemo completed successfully.")


if __name__ == "__main__":
    main()
