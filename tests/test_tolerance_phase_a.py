"""Tests for Phase A: Augmented ABCD tolerance, Tornado sensitivity, Monte Carlo, and API/MCP."""

from __future__ import annotations

import json
import math
from fastapi.testclient import TestClient

from optilab.api.server import app, session
from optilab.api.session import make_default_project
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
from optilab.sim.tolerance import analyze_workbench_tolerance


client = TestClient(app)


def test_lens_decenter_and_mirror_tilt_analytical_kicks() -> None:
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=100.0, pose=Pose6D(150.0, 0.0, 100.0)))
    asm.add_node(make_camera("cam1", pose=Pose6D(350.0, 0.0, 100.0)))
    asm.add_constraint(TablePlaneConstraint("lens1", height_mm=100.0))
    asm.add_constraint(TablePlaneConstraint("cam1", height_mm=100.0))
    asm.add_constraint(CoaxialConstraint("laser1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "lens1", "in", distance_mm=150.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=200.0))
    asm.solve_constraints()

    # Lens decenter dx=0.2mm with f=100mm -> ray kick +0.2/100 = +0.002 rad -> over d2=200mm -> cx_cam = +0.40mm
    rep = analyze_workbench_tolerance(
        asm,
        error_specs={"lens1": {"dx_mm": 0.2, "pos_std_mm": 0.05, "tilt_std_mrad": 0.2, "focal_rel_std": 0.01}},
        num_trials=40,
    )
    assert rep["has_beam"] is True
    assert abs(rep["deterministic_bias"]["target_cx_mm"] - 0.4) < 1e-5

    # Mirror tilt test: 1.0 mrad mirror tilt -> 2.0 mrad beam deflection -> 0.40 mm over 200 mm
    asm_m = OpticalBenchAssembly()
    asm_m.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True))
    asm_m.add_node(make_mirror("m1", pose=Pose6D(100.0, 0.0, 100.0, rz=-math.pi / 4.0)))
    asm_m.add_node(make_camera("cam1", pose=Pose6D(100.0, 200.0, 100.0, rz=math.pi / 2.0)))
    asm_m.add_constraint(TablePlaneConstraint("m1", height_mm=100.0))
    asm_m.add_constraint(TablePlaneConstraint("cam1", height_mm=100.0))
    asm_m.add_constraint(MirrorReflectionConstraint("laser1", "out", "m1", "normal", "cam1", "in", bend_angle_deg=90.0))
    asm_m.add_constraint(AxialDistanceConstraint("laser1", "out", "m1", "normal", distance_mm=100.0))
    asm_m.add_constraint(AxialDistanceConstraint("m1", "normal", "cam1", "in", distance_mm=200.0))
    asm_m.solve_constraints()

    rep_m = analyze_workbench_tolerance(
        asm_m,
        error_specs={"m1": {"tilt_x_mrad": 1.0}},
        num_trials=30,
    )
    assert abs(rep_m["deterministic_bias"]["target_cx_mm"] - 0.4) < 1e-5


def test_session_tolerance_api_and_mcp_integration() -> None:
    session.replace_project(make_default_project(), record_history=False, action_label="test_tol_reset")

    snap = client.patch(
        "/api/v1/session/nodes/lens1",
        json={"error_spec": {"pos_std_mm": 0.05, "dx_mm": 0.15, "focal_rel_std": 0.02}},
    )
    assert snap.status_code == 200
    data = snap.json()
    tol = data["tolerance_report"]
    assert tol is not None
    assert tol["has_beam"] is True
    assert abs(tol["deterministic_bias"]["target_cx_mm"] - 0.3) < 1e-4
    assert tol["monte_carlo"]["num_trials"] == 120
    assert len(tol["tornado_ranking"]) >= 2

    # Invalid negative pos_std_mm rejected cleanly with HTTP 400
    bad = client.patch("/api/v1/session/nodes/lens1", json={"error_spec": {"pos_std_mm": -0.1}})
    assert bad.status_code == 400

    # Dedicated tolerance endpoint & MCP analyze_tolerance
    tol_resp = client.get("/api/v1/session/tolerance?num_trials=80")
    assert tol_resp.status_code == 200
    assert tol_resp.json()["monte_carlo"]["num_trials"] == 80

    mcp_resp = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "analyze_tolerance", "arguments": {"num_trials": 50}},
        },
    )
    assert mcp_resp.status_code == 200
    mcp_payload = json.loads(mcp_resp.json()["result"]["content"][0]["text"])
    assert mcp_payload["monte_carlo"]["num_trials"] == 50

    # Restore clean zero bias
    client.patch("/api/v1/session/nodes/lens1", json={"error_spec": {"dx_mm": 0.0, "pos_std_mm": 0.02, "focal_rel_std": 0.005}})
