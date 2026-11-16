"""Tests for SLM classification, PhaseLayer stack, slm.set_phase(), PNG export, and REST/MCP APIs."""

from __future__ import annotations

import json
import math
import numpy as np
from fastapi.testclient import TestClient

from optilab.api.server import app, session
from optilab.api.session import make_default_project
from optilab.cad.constraints import (
    AxialDistanceConstraint,
    MirrorReflectionConstraint,
    OpticalBenchAssembly,
    TablePlaneConstraint,
    make_camera,
    make_laser_source,
    make_slm,
)
from optilab.core.se3 import Pose6D


client = TestClient(app)


def test_reflective_slm_folding_and_constraint_solve() -> None:
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True))
    asm.add_node(
        make_slm(
            "slm1",
            pose=Pose6D(145.0, 3.0, 100.0, rz=-math.pi / 4.0 + 0.05),
            geometry_mode="reflective",
            modulation_mode="phase",
        )
    )
    asm.add_node(make_camera("cam1", pose=Pose6D(148.0, 210.0, 100.0, rz=math.pi / 2.0 - 0.04)))
    asm.add_constraint(TablePlaneConstraint("slm1", height_mm=100.0))
    asm.add_constraint(TablePlaneConstraint("cam1", height_mm=100.0))
    asm.add_constraint(
        MirrorReflectionConstraint("laser1", "out", "slm1", "normal", "cam1", "in", bend_angle_deg=90.0)
    )
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "slm1", "normal", distance_mm=150.0))
    asm.add_constraint(AxialDistanceConstraint("slm1", "normal", "cam1", "in", distance_mm=200.0))

    rep = asm.solve_constraints()
    assert rep.converged is True
    assert rep.max_residual < 1e-8
    segs = asm.trace_optical_axis()
    assert len(segs) == 2
    assert abs(float(np.dot(segs[0].direction, segs[1].direction))) < 1e-8


def test_slm_set_phase_layers_physics_and_png_export() -> None:
    session.replace_project(make_default_project(), record_history=False, action_label="test_slm_reset")

    # Add transmissive SLM to session
    snap = client.post(
        "/api/v1/session/nodes",
        json={"kind": "slm", "id": "slm1", "pose": {"x": 0.0, "y": 0.0}},
    ).json()
    assert "slm1" in snap["slm_previews"]

    # Switch to reflective mode and amplitude mode via PATCH
    patched = client.patch(
        "/api/v1/session/nodes/slm1",
        json={"geometry_mode": "reflective", "modulation_mode": "amplitude"},
    )
    assert patched.status_code == 200
    assert patched.json()["slm_previews"]["slm1"]["geometry_mode"] == "reflective"
    assert patched.json()["slm_previews"]["slm1"]["modulation_mode"] == "amplitude"

    # Switch back to transmissive phase mode and load layers via Python slm.set_phase() & add_layer()
    client.patch(
        "/api/v1/session/nodes/slm1",
        json={"geometry_mode": "transmissive", "modulation_mode": "phase"},
    )
    slm = session.get_slm("slm1")
    arr = np.linspace(0.0, 4.0 * math.pi, 32 * 32, dtype=np.float64).reshape(32, 32)
    out = slm.set_phase(arr, wrap=True, label="ramp_test")
    assert out.shape == (32, 32)
    assert float(np.max(out)) < 2.0 * math.pi

    # Add grating and digital lens layer -> verify REST preview and PNG export
    slm.add_layer("grating", {"tx_mrad": 2.5, "ty_mrad": -1.0})
    slm.add_layer("lens", {"focal_length_mm": 400.0})

    prev_resp = client.get("/api/v1/session/slm/slm1/preview?nx=64&ny=64")
    assert prev_resp.status_code == 200
    prev = prev_resp.json()
    assert prev["effective_tilt_mrad"] == [2.5, -1.0]
    assert abs(prev["effective_focal_mm"] - 400.0) < 1e-3

    png_resp = client.get("/api/v1/session/slm/slm1/export.png?width=64&height=64")
    assert png_resp.status_code == 200
    assert png_resp.headers["content-type"] == "image/png"
    assert png_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Test MCP slm_set_phase
    mcp = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 55,
            "method": "tools/call",
            "params": {
                "name": "slm_set_phase",
                "arguments": {"node_id": "slm1", "phase": [[0.0, 1.5], [3.0, 4.5]], "label": "mcp_test"},
            },
        },
    )
    assert mcp.status_code == 200
    payload = json.loads(mcp.json()["result"]["content"][0]["text"])
    assert "slm1" in payload["slm_previews"]

    # Clean up slm1
    client.delete("/api/v1/session/nodes/slm1")
