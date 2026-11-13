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
