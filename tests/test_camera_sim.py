"""Tests for Camera Sensor physical imaging simulation (noise, ADC saturation, binning, API/MCP)."""

from __future__ import annotations

import json
from fastapi.testclient import TestClient

from optilab.api.server import app, session
from optilab.api.session import make_default_project
from optilab.cad.constraints import (
    AxialDistanceConstraint,
    CoaxialConstraint,
    OpticalBenchAssembly,
    TablePlaneConstraint,
    make_camera,
    make_laser_source,
    make_thin_lens,
)
from optilab.core.se3 import Pose6D
from optilab.sim.camera_sim import simulate_camera_capture


client = TestClient(app)


def test_camera_sensor_saturation_binning_and_noise() -> None:
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=100.0, pose=Pose6D(150.0, 0.0, 100.0)))
    cam = make_camera("cam1", pose=Pose6D(350.0, 0.0, 100.0))
    cam.params.update({
        "bit_depth": 12.0,
        "exposure_gain": 1.0,
        "read_noise_e": 3.0,
        "full_well_ke": 10.0,
        "binning": 1.0,
    })
    asm.add_node(cam)
    asm.add_constraint(TablePlaneConstraint("lens1", height_mm=100.0))
    asm.add_constraint(TablePlaneConstraint("cam1", height_mm=100.0))
    asm.add_constraint(CoaxialConstraint("laser1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "lens1", "in", distance_mm=150.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=200.0))
    asm.solve_constraints()

    # Normal exposure: clean unsaturated Gaussian spot
    res_norm = simulate_camera_capture(asm, grid_size=64, seed=42)
    assert res_norm["has_beam"] is True
    assert res_norm["measured"]["is_saturated"] is False
    assert res_norm["measured"]["snr_db"] > 25.0
    assert abs(res_norm["measured"]["wx_mm"] - res_norm["truth"]["wx_mm"]) < 0.08

    # Overexposure gain=5.0: triggers ADC saturation clipping and inflates apparent D4sigma width
    cam.params["exposure_gain"] = 5.0
    res_sat = simulate_camera_capture(asm, grid_size=64, seed=42)
    assert res_sat["measured"]["is_saturated"] is True
    assert res_sat["measured"]["saturated_pixels"] > 0
    assert res_sat["measured"]["peak_adu"] == 4095
    assert res_sat["measured"]["wx_mm"] > res_norm["measured"]["wx_mm"]

    # Binning=2 halves pixel sampling count across spot
    cam.params["exposure_gain"] = 1.0
    cam.params["binning"] = 2.0
    res_bin = simulate_camera_capture(asm, grid_size=64, seed=42)
    assert abs(res_bin["truth"]["spot_diameter_px"] * 2.0 - res_norm["truth"]["spot_diameter_px"]) < 0.2


def test_camera_sim_session_rest_and_mcp() -> None:
    session.replace_project(make_default_project(), record_history=False, action_label="test_cam_reset")

    snap = client.get("/api/v1/session").json()
    assert snap["camera_preview"] is not None
    assert snap["camera_preview"]["has_beam"] is True

    # Adjust camera exposure_gain via PATCH
    patched = client.patch("/api/v1/session/nodes/cam1", json={"params": {"exposure_gain": 4.0, "bit_depth": 10.0}})
    assert patched.status_code == 200
    preview = patched.json()["camera_preview"]
    assert preview["sensor"]["bit_depth"] == 10
    assert preview["measured"]["is_saturated"] is True
    assert preview["measured"]["peak_adu"] == 1023

    # Dedicated REST endpoint & MCP tool
    r_sim = client.get("/api/v1/session/camera-sim?grid_size=48&seed=7")
    assert r_sim.status_code == 200
    assert r_sim.json()["sensor"]["grid_size"] == 48

    mcp = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 77,
            "method": "tools/call",
            "params": {"name": "simulate_camera_frame", "arguments": {"grid_size": 48, "seed": 9}},
        },
    )
    assert mcp.status_code == 200
    payload = json.loads(mcp.json()["result"]["content"][0]["text"])
    assert payload["has_beam"] is True

    # Restore clean defaults
    client.patch("/api/v1/session/nodes/cam1", json={"params": {"exposure_gain": 1.0, "bit_depth": 12.0}})
