"""Tests for Part 1: SE(3) Lie algebra & SolidWorks-style optical bench geometric constraints."""

from __future__ import annotations

import math
import numpy as np
import pytest

from optilab.cad.constraints import (
    AxialDistanceConstraint,
    CoaxialConstraint,
    MirrorReflectionConstraint,
    OpticalBenchAssembly,
    PositionPinConstraint,
    TablePlaneConstraint,
    make_camera,
    make_laser_source,
    make_mirror,
    make_thin_lens,
)
from optilab.core.se3 import Pose6D, se3_exp, se3_log, so3_exp, so3_log


def test_se3_exp_log_roundtrip() -> None:
    rng = np.random.default_rng(123)
    for _ in range(10):
        omega = rng.uniform(-0.8, 0.8, size=3)
        R = so3_exp(omega)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.allclose(so3_log(R), omega, atol=1e-11)

        xi = rng.uniform(-1.0, 1.0, size=6)
        T = se3_exp(xi)
        assert np.allclose(se3_log(T), xi, atol=1e-11)


def test_4f_folded_optical_bench_constraint_solve() -> None:
    rng = np.random.default_rng(2025)
    f1, f2 = 100.0, 150.0

    assembly = OpticalBenchAssembly()
    assembly.add_node(
        make_laser_source(
            "laser",
            pose=Pose6D(x=0.0, y=0.0, z=100.0, rx=0.0, ry=0.0, rz=0.0),
            fixed=True,
        )
    )

    def perturb(x: float, y: float, rz: float) -> Pose6D:
        return Pose6D(
            x=x + float(rng.uniform(-15.0, 15.0)),
            y=y + float(rng.uniform(-15.0, 15.0)),
            z=100.0 + float(rng.uniform(-15.0, 15.0)),
            rx=float(np.deg2rad(rng.uniform(-8.0, 8.0))),
            ry=float(np.deg2rad(rng.uniform(-8.0, 8.0))),
            rz=rz + float(np.deg2rad(rng.uniform(-8.0, 8.0))),
        )

    assembly.add_node(make_mirror("m1", pose=perturb(150.0, 0.0, -math.pi / 4.0)))
    assembly.add_node(make_thin_lens("l1", focal_length_mm=f1, pose=perturb(150.0, 100.0, math.pi / 2.0)))
    assembly.add_node(make_thin_lens("l2", focal_length_mm=f2, pose=perturb(150.0, 100.0 + f1 + f2, math.pi / 2.0)))
    assembly.add_node(make_camera("cam", pose=perturb(150.0, 100.0 + f1 + f2 + f2, math.pi / 2.0)))

    for nid in ["m1", "l1", "l2", "cam"]:
        assembly.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))

    assembly.add_constraint(
        MirrorReflectionConstraint("laser", "out", "m1", "normal", "l1", "in", bend_angle_deg=90.0)
    )
    assembly.add_constraint(AxialDistanceConstraint("laser", "out", "m1", "normal", distance_mm=150.0))
    assembly.add_constraint(AxialDistanceConstraint("m1", "normal", "l1", "in", distance_mm=100.0))
    assembly.add_constraint(CoaxialConstraint("l1", "out", "l2", "in"))
    assembly.add_constraint(AxialDistanceConstraint("l1", "out", "l2", "in", distance_mm=f1 + f2))
    assembly.add_constraint(CoaxialConstraint("l2", "out", "cam", "in"))
    assembly.add_constraint(AxialDistanceConstraint("l2", "out", "cam", "in", distance_mm=f2))

    report = assembly.solve_constraints()
    assert report.converged is True
    assert report.max_residual < 1e-8
    assert report.dof_remaining == 0

    segments = assembly.trace_optical_axis()
    assert len(segments) == 4
    # Incoming axis along +x, folded axis strictly orthogonal (90 deg bend)
    dot_bend = float(np.dot(segments[0].direction, segments[1].direction))
    assert abs(dot_bend) < 1e-8
    assert abs(segments[0].length_mm - 150.0) < 1e-7
    assert abs(segments[1].length_mm - 100.0) < 1e-7
    assert abs(segments[2].length_mm - (f1 + f2)) < 1e-7
    assert abs(segments[3].length_mm - f2) < 1e-7


def test_overconstrained_conflict_detection_and_missing_port() -> None:
    assembly = OpticalBenchAssembly()
    assembly.add_node(make_laser_source("laser", pose=Pose6D(0.0, 0.0, 100.0), fixed=True))
    assembly.add_node(make_thin_lens("l1", focal_length_mm=100.0, pose=Pose6D(100.0, 0.0, 100.0)))

    with pytest.raises(KeyError, match="Available ports"):
        assembly.add_constraint(CoaxialConstraint("laser", "nonexistent", "l1", "in"))

    assembly.add_constraint(TablePlaneConstraint("l1", height_mm=100.0))
    assembly.add_constraint(CoaxialConstraint("laser", "out", "l1", "in"))
    assembly.add_constraint(AxialDistanceConstraint("laser", "out", "l1", "in", distance_mm=100.0))
    assembly.add_constraint(AxialDistanceConstraint("laser", "out", "l1", "in", distance_mm=140.0))

    report = assembly.solve_constraints()
    assert report.converged is False
    assert len(report.conflicting_constraints) >= 1


def test_beamsplitter_dual_arm_and_aperture_constraints() -> None:
    from optilab.cad.constraints import make_aperture, make_beamsplitter
    from optilab.sim.gaussian import propagate_gaussian_workbench

    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser", pose=Pose6D(0.0, 0.0, 100.0), fixed=True))
    asm.add_node(make_beamsplitter("bs1", split_ratio=0.35, pose=Pose6D(105.0, 4.0, 100.0, rz=-math.pi / 4.0)))
    asm.add_node(make_aperture("ap_t", aperture_radius_mm=3.0, pose=Pose6D(180.0, 2.0, 100.0)))
    asm.add_node(make_camera("cam_t", pose=Pose6D(260.0, -3.0, 100.0)))
    asm.add_node(make_camera("cam_r", pose=Pose6D(100.0, 120.0, 100.0, rz=math.pi / 2.0)))

    for nid in ["bs1", "ap_t", "cam_t", "cam_r"]:
        asm.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))

    asm.add_constraint(MirrorReflectionConstraint("laser", "out", "bs1", "normal", "cam_r", "in", bend_angle_deg=90.0))
    asm.add_constraint(AxialDistanceConstraint("laser", "out", "bs1", "normal", distance_mm=100.0))
    asm.add_constraint(AxialDistanceConstraint("bs1", "normal", "cam_r", "in", distance_mm=120.0))
    asm.add_constraint(CoaxialConstraint("laser", "out", "ap_t", "in"))
    asm.add_constraint(AxialDistanceConstraint("bs1", "normal", "ap_t", "in", distance_mm=80.0))
    asm.add_constraint(CoaxialConstraint("ap_t", "out", "cam_t", "in"))
    asm.add_constraint(AxialDistanceConstraint("ap_t", "out", "cam_t", "in", distance_mm=70.0))

    report = asm.solve_constraints()
    assert report.converged is True
    assert report.max_residual < 1e-7

    segs = asm.trace_optical_axis()
    branches = {(s.to_node_id, s.branch_id): s.branch_power for s in segs}
    assert abs(branches[("cam_r", "R")] - 0.35) < 1e-6
    assert abs(branches[("cam_t", "T")] - 0.65) < 1e-6

    gauss = propagate_gaussian_workbench(asm, sample_points_per_segment=6)
    cam_r_rep = next(r for r in gauss.component_reports if r.node_id == "cam_r")
    cam_t_rep = next(r for r in gauss.component_reports if r.node_id == "cam_t")
    assert abs(cam_r_rep.state_after.power_transmission - 0.35) < 1e-3
    assert cam_t_rep.state_after.power_transmission <= 0.65 + 1e-6


def test_cascaded_oblique_mirror_and_reflective_slm_solve() -> None:
    from optilab.cad.constraints import make_slm

    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(100.0, 100.0, 100.0, rz=math.pi), fixed=True))
    asm.add_node(make_mirror("m1", pose=Pose6D(-375.0, 100.0, 100.0, rz=3.06)))
    asm.add_node(make_slm("slm1", pose=Pose6D(125.0, 50.0, 100.0, rz=0.0), fixed=True, geometry_mode="reflective"))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=100.0, pose=Pose6D(-84.0, 26.0, 100.0, rz=-3.12)))
    asm.add_node(make_camera("cam1", pose=Pose6D(-184.0, 24.0, 100.0, rz=-3.12)))

    for nid in ["m1", "lens1", "cam1"]:
        asm.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "m1", "normal", distance_mm=475.0))
    asm.add_constraint(MirrorReflectionConstraint("laser1", "out", "m1", "normal", "slm1", "normal"))
    asm.add_constraint(MirrorReflectionConstraint("m1", "normal", "slm1", "normal", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("slm1", "normal", "lens1", "in", distance_mm=210.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=100.0))

    report = asm.solve_constraints()
    assert report.converged is True
    assert report.max_residual < 1e-8
    assert report.dof_remaining == 0

    segs = asm.trace_optical_axis()
    assert [(s.from_node_id, s.to_node_id) for s in segs] == [
        ("laser1", "m1"),
        ("m1", "slm1"),
        ("slm1", "lens1"),
        ("lens1", "cam1"),
    ]
    assert abs(segs[2].incidence_angle_rad) < 1e-6


def test_position_pin_axial_symmetry_and_svd_unconstrained_modes() -> None:
    from optilab.cad.constraints import make_slm

    # 1. Ungrounded assembly with free reflection angle + free camera distance -> exact 3 + 1 + 1 = 5 DoF diagnosis
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(550.0, 0.0, 100.0, rz=math.pi), fixed=False))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=75.0, pose=Pose6D(300.0, 0.0, 100.0, rz=math.pi)))
    asm.add_node(make_slm("slm1", pose=Pose6D(-100.0, 0.0, 100.0, rz=-3.07), geometry_mode="reflective"))
    asm.add_node(make_camera("cam1", pose=Pose6D(150.0, 35.0, 100.0, rz=0.14)))
    for nid in ("laser1", "lens1", "slm1", "cam1"):
        asm.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))
    asm.add_constraint(CoaxialConstraint("laser1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "lens1", "in", distance_mm=250.0))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "slm1", "normal", distance_mm=400.0))
    asm.add_constraint(MirrorReflectionConstraint("lens1", "out", "slm1", "normal", "cam1", "in"))

    rep = asm.solve_constraints()
    assert rep.converged is True
    assert rep.dof_remaining == 5
    assert sum(m.dof for m in rep.unconstrained_modes) == rep.dof_remaining
    kinds = {m.kind for m in rep.unconstrained_modes}
    assert kinds == {"rigid_body", "node_free", "coupled"}

    # 2. Pin cam1 XY position on an M6 hole while leaving yaw free + fix laser1 -> 0 DoF fully constrained
    asm.nodes["laser1"].fixed = True
    asm.add_constraint(PositionPinConstraint("cam1", x_mm=150.0, y_mm=25.0))
    rep_pin = asm.solve_constraints()
    assert rep_pin.converged is True
    assert rep_pin.max_residual < 1e-10
    assert rep_pin.dof_remaining == 0
    assert rep_pin.unconstrained_modes == []
    assert abs(asm.nodes["cam1"].pose.x - 150.0) < 1e-8
    assert abs(asm.nodes["cam1"].pose.y - 25.0) < 1e-8

    # 3. Reversed axial_distance(cam1.in -> slm1.normal) converges cleanly with locked bend angle
    asm_rev = OpticalBenchAssembly()
    asm_rev.add_node(make_laser_source("laser1", pose=Pose6D(200.0, 0.0, 100.0, rz=math.pi), fixed=True))
    asm_rev.add_node(make_slm("slm1", pose=Pose6D(-200.0, 0.0, 100.0, rz=-3.07), geometry_mode="reflective"))
    asm_rev.add_node(make_camera("cam1", pose=Pose6D(50.0, 35.0, 100.0, rz=0.14)))
    for nid in ("slm1", "cam1"):
        asm_rev.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))
    asm_rev.add_constraint(AxialDistanceConstraint("laser1", "out", "slm1", "normal", distance_mm=400.0))
    asm_rev.add_constraint(
        MirrorReflectionConstraint("laser1", "out", "slm1", "normal", "cam1", "in", bend_angle_deg=172.0)
    )
    asm_rev.add_constraint(AxialDistanceConstraint("cam1", "in", "slm1", "normal", distance_mm=250.0))

    rep_rev = asm_rev.solve_constraints()
    assert rep_rev.converged is True
    assert rep_rev.max_residual < 1e-9
    assert rep_rev.dof_remaining == 0
    segs_rev = asm_rev.trace_optical_axis()
    assert abs(segs_rev[1].length_mm - 250.0) < 1e-7
    assert abs(math.degrees(segs_rev[0].incidence_angle_rad) - 4.0) < 1e-6
