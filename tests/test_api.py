"""API contract tests for FastAPI endpoints."""

from __future__ import annotations

import math
from fastapi.testclient import TestClient

from optilab.api.server import app


client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "torch_version" in data


def test_cad_solve_and_gaussian_sim_endpoints() -> None:
    payload = {
        "nodes": [
            {"id": "laser", "kind": "laser", "pose": {"x": 0, "y": 0, "z": 100, "rx": 0, "ry": 0, "rz": 0}, "fixed": True, "params": {"wavelength_nm": 632.8, "waist_radius_mm": 0.5}},
            {"id": "m1", "kind": "mirror", "pose": {"x": 154, "y": 3, "z": 98, "rx": 0.04, "ry": 0, "rz": -math.pi / 4 + 0.05}, "fixed": False, "params": {}},
            {"id": "l1", "kind": "lens", "pose": {"x": 148, "y": 104, "z": 102, "rx": 0, "ry": 0.03, "rz": math.pi / 2 - 0.04}, "fixed": False, "params": {"focal_length_mm": 100.0}},
            {"id": "cam", "kind": "camera", "pose": {"x": 152, "y": 195, "z": 100, "rx": 0, "ry": 0, "rz": math.pi / 2}, "fixed": False, "params": {}},
        ],
        "constraints": [
            {"type": "table_plane", "node_id": "m1", "height_mm": 100},
            {"type": "table_plane", "node_id": "l1", "height_mm": 100},
            {"type": "table_plane", "node_id": "cam", "height_mm": 100},
            {"type": "mirror_reflection", "in_node": "laser", "in_port": "out", "mirror_node": "m1", "mirror_port": "normal", "out_node": "l1", "out_port": "in", "bend_angle_deg": 90.0},
            {"type": "axial_distance", "node_a": "laser", "port_a": "out", "node_b": "m1", "port_b": "normal", "distance_mm": 150.0},
            {"type": "axial_distance", "node_a": "m1", "port_a": "normal", "node_b": "l1", "port_b": "in", "distance_mm": 100.0},
            {"type": "coaxial", "node_a": "l1", "port_a": "out", "node_b": "cam", "port_b": "in"},
            {"type": "axial_distance", "node_a": "l1", "port_a": "out", "node_b": "cam", "port_b": "in", "distance_mm": 100.0},
        ],
    }
    solve_resp = client.post("/api/v1/cad/solve", json=payload)
    assert solve_resp.status_code == 200
    solve_data = solve_resp.json()
    assert solve_data["report"]["converged"] is True
    assert solve_data["report"]["max_residual"] < 1e-7
    assert len(solve_data["segments"]) == 3

    sim_resp = client.post(
        "/api/v1/sim/gaussian",
        json={"nodes": payload["nodes"], "constraints": payload["constraints"], "solve_first": True},
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert len(sim_data["samples"]) > 10
    assert sim_data["final_state"]["wx_mm"] > 0.0


def test_session_diffraction_camera_sim_endpoint() -> None:
    resp = client.get("/api/v1/session/camera-sim?physics_engine=diffraction&view_mode=custom_fov&custom_fov_mm=0.8&grid_size=64")
    assert resp.status_code == 200
    data = resp.json()
    assert data["has_beam"] is True
    assert data["physics_engine"] == "diffraction"
    assert data["measured"]["peak_adu"] > 0

def test_registry_bom_and_disabled_constraint() -> None:
    reg_resp = client.get("/api/v1/registry")
    assert reg_resp.status_code == 200
    kinds = {c["kind"] for c in reg_resp.json()["components"]}
    assert {"laser", "lens", "camera"}.issubset(kinds)

    payload = {
        "nodes": [
            {"id": "laser", "kind": "laser", "pose": {"x": 0, "y": 0, "z": 100, "rx": 0, "ry": 0, "rz": 0}, "fixed": True, "params": {"wavelength_nm": 632.8, "waist_radius_mm": 0.5}},
            {"id": "l1", "kind": "lens", "pose": {"x": 125, "y": 15, "z": 100, "rx": 0, "ry": 0, "rz": 0.1}, "fixed": False, "params": {"focal_length_mm": 100.0}},
            {"id": "cam", "kind": "camera", "pose": {"x": 225, "y": -10, "z": 100, "rx": 0, "ry": 0, "rz": -0.1}, "fixed": False, "params": {}},
        ],
        "constraints": [
            {"id": "c1", "type": "table_plane", "node_id": "l1", "height_mm": 100, "enabled": True},
            {"id": "c2", "type": "table_plane", "node_id": "cam", "height_mm": 100, "enabled": True},
            {"id": "c3", "type": "coaxial", "node_a": "laser", "port_a": "out", "node_b": "l1", "port_b": "in", "enabled": True},
            {"id": "c4", "type": "axial_distance", "node_a": "laser", "port_a": "out", "node_b": "l1", "port_b": "in", "distance_mm": 100.0, "enabled": True},
            # Conflicting axial distance disabled (suppressed) -> solve still converges cleanly
            {"id": "c4_conflict", "type": "axial_distance", "node_a": "laser", "port_a": "out", "node_b": "l1", "port_b": "in", "distance_mm": 180.0, "enabled": False},
            {"id": "c5", "type": "coaxial", "node_a": "l1", "port_a": "out", "node_b": "cam", "port_b": "in", "enabled": True},
            {"id": "c6", "type": "axial_distance", "node_a": "l1", "port_a": "out", "node_b": "cam", "port_b": "in", "distance_mm": 100.0, "enabled": True},
        ],
    }
    solve_resp = client.post("/api/v1/cad/solve", json=payload)
    assert solve_resp.status_code == 200
    assert solve_resp.json()["report"]["converged"] is True
    assert abs(solve_resp.json()["report"]["poses"]["l1"]["x"] - 100.0) < 1e-6
    assert abs(solve_resp.json()["report"]["poses"]["cam"]["x"] - 200.0) < 1e-6

    bom_resp = client.post("/api/v1/project/export-bom", json={"nodes": payload["nodes"], "grid_pitch_mm": 25.0})
    assert bom_resp.status_code == 200
    assert len(bom_resp.json()["items"]) == 3


def test_invalid_zero_focal_length_returns_400() -> None:
    resp = client.post(
        "/api/v1/sim/gaussian",
        json={
            "nodes": [
                {"id": "laser1", "kind": "laser", "pose": {"x": 0, "y": 0, "z": 100, "rx": 0, "ry": 0, "rz": 0}, "fixed": True, "params": {"wavelength_nm": 632.8, "waist_radius_mm": 0.5}},
                {"id": "lens1", "kind": "lens", "pose": {"x": 100, "y": 0, "z": 100, "rx": 0, "ry": 0, "rz": 0}, "fixed": False, "params": {"focal_length_mm": 0}},
            ],
            "constraints": [],
        },
    )
    assert resp.status_code == 400
    assert "focal_length_mm" in resp.json()["detail"]
