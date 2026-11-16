"""Command-line end-to-end demo for OptiLab CAD, Gaussian/Diffraction Sim, and Tier-3 Bench Twin."""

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
    make_slm,
    make_thin_lens,
)
from optilab.core.se3 import Pose6D
from optilab.sim.diffraction import (
    compute_autograd_jacobian,
    compute_intensity_metrics,
)
from optilab.sim.gaussian import propagate_gaussian_workbench
from optilab.sim.tolerance import analyze_workbench_tolerance
from optilab.twin.bench_twin import (
    compile_bench_wavefront,
    infer_alignment_errors_from_camera,
    optimize_slm_to_target,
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
    # Part 2: Ideal Gaussian ABCD/q & Tier-2 Tolerance Analysis
    # ------------------------------------------------------------------
    gauss = propagate_gaussian_workbench(assembly)
    print("\n[Part 2] Gaussian ABCD/q Propagation & Tier-2 Tolerance")
    print(f"  Final Spot Radius (Cam): wx={gauss.final_state.wx_mm:.5f} mm, wy={gauss.final_state.wy_mm:.5f} mm")
    print(f"  Cumulative Gouy Phase  : {gauss.final_state.gouy_phase_rad:.4f} rad")
    mc_report = analyze_workbench_tolerance(
        assembly,
        {"l1": {"pos_std_mm": 0.05, "tilt_std_mrad": 0.5, "focal_rel_std": 0.005}},
        num_trials=24,
    )
    print(
        f"  Tier-2 MC Centroid RMS={mc_report['monte_carlo']['centroid_rms_mm']:.4f} mm | "
        f"Within-Aperture={100.0 * mc_report['monte_carlo']['within_aperture_rate']:.1f}%"
    )

    # ------------------------------------------------------------------
    # Part 3: Unified Tier-3 Differentiable Wavefront DAG Compiler
    # ------------------------------------------------------------------
    slm_bench = OpticalBenchAssembly()
    slm_bench.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True, wavelength_nm=632.8, waist_radius_mm=0.60))
    slm_bench.add_node(make_slm("slm1", pose=Pose6D(50.0, 0.0, 100.0), pixel_pitch_um=25.0))
    slm_bench.add_node(make_thin_lens("lens1", focal_length_mm=200.0, pose=Pose6D(70.0, 0.0, 100.0)))
    slm_bench.add_node(make_camera("cam1", pose=Pose6D(270.0, 0.0, 100.0)))
    slm_bench.add_constraint(CoaxialConstraint("laser1", "out", "slm1", "in"))
    slm_bench.add_constraint(AxialDistanceConstraint("laser1", "out", "slm1", "in", distance_mm=50.0))
    slm_bench.add_constraint(CoaxialConstraint("slm1", "out", "lens1", "in"))
    slm_bench.add_constraint(AxialDistanceConstraint("slm1", "out", "lens1", "in", distance_mm=20.0))
    slm_bench.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    slm_bench.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=200.0))
    slm_bench.solve_constraints()

    err_specs = {
        "lens1": {
            "dx_mm": 0.4,
            "dy_mm": -0.3,
            "dz_mm": 4.0,
            "zernike_oblique_astig_rad": 1.0,
            "zernike_defocus_rad": 1.4,
            "zernike_vertical_astig_rad": -0.7,
        }
    }
    compiled = compile_bench_wavefront(slm_bench, error_specs=err_specs, nx=128, dx_um=25.0, device="auto")
    ideal_peak = float(torch.max(compiled.ideal_reference_intensity()).item())

    def path_metrics_fn(p: torch.Tensor) -> torch.Tensor:
        intensity = compiled.forward(
            perturbation_overrides={"lens1": {"dx_mm": p[0], "dy_mm": p[1], "dz_mm": p[2]}}
        )
        return compute_intensity_metrics(intensity, compiled.grid, ideal_peak=ideal_peak)

    jac = compute_autograd_jacobian(
        path_metrics_fn,
        torch.zeros(3, dtype=compiled.grid.dtype, device=compiled.grid.device),
        metric_names=["cx_mm", "cy_mm", "w_mm", "strehl"],
    )
    print(f"\n[Part 3A] Tier-3 Autograd Jacobian (device={compiled.grid.device})")
    print(f"  d(cx)/d(dx) = {jac['cx_mm'][0]:.4f}, d(cy)/d(dy) = {jac['cy_mm'][1]:.4f}")

    opt_res = optimize_slm_to_target(compiled, slm_node_id="slm1", steps=80, lr=0.35)
    print("\n[Part 3B] Tier-3 SLM + Camera Closed-Loop Wavefront Compensation")
    print(
        f"  Strehl: {opt_res.initial_strehl:.4f} -> {opt_res.final_strehl:.4f} "
        f"(gain={opt_res.strehl_gain:.2f}x, PCC={opt_res.target_pcc:.4f})"
    )

    clean_compiled = compile_bench_wavefront(slm_bench, error_specs=None, nx=128, dx_um=25.0, device=compiled.grid.device)
    g = clean_compiled.grid
    probes = [
        torch.full((128, 128), math.pi, dtype=g.dtype, device=g.device),
        math.pi + 1.5 * ((g.X ** 2 + g.Y ** 2) / (1.0 ** 2)),
        math.pi - 1.5 * ((g.X ** 2 + g.Y ** 2) / (1.0 ** 2)),
        math.pi + 1.2 * ((g.X ** 2 - g.Y ** 2) / (1.0 ** 2)),
    ]
    true_dx, true_dy, true_dz = 0.25, -0.18, 2.5
    with torch.no_grad():
        meas = [
            clean_compiled.forward(
                slm_phase_overrides={"slm1": p},
                perturbation_overrides={"lens1": {"dx_mm": true_dx, "dy_mm": true_dy, "dz_mm": true_dz}},
            )
            for p in probes
        ]
    est = infer_alignment_errors_from_camera(clean_compiled, "lens1", probes, meas, steps=80, lr=0.03)
    print("\n[Part 3C] Tier-3 Phase Diversity Alignment Error Calibration")
    print(
        f"  True (dx, dy, dz) = ({true_dx:.3f}, {true_dy:.3f}, {true_dz:.3f}) mm | "
        f"Est = ({est['decenter_x_mm']:.4f}, {est['decenter_y_mm']:.4f}, {est['defocus_mm']:.4f}) mm"
    )
    print("\nDemo completed successfully.")


if __name__ == "__main__":
    main()
