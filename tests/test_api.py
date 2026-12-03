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


def test_discriminated_constraint_schema_position_pin_and_legacy_normalization() -> None:
    from optilab.api.server import session
    from optilab.api.session import make_default_project

    session.replace_project(make_default_project(), record_history=False, action_label="test_reset")

    # Legacy bloated constraint fields (extra nulls + unrelated defaults) are accepted and stripped cleanly
    put_resp = client.put(
        "/api/v1/session/project",
        json={
            "name": "Legacy Cleanup Test",
            "nodes": [
                {"id": "laser1", "kind": "laser", "pose": {"x": 0, "y": 0, "z": 100, "rx": 0, "ry": 0, "rz": 0}, "fixed": True, "params": {}},
                {"id": "cam1", "kind": "camera", "pose": {"x": 200, "y": 0, "z": 100, "rx": 0, "ry": 0, "rz": 0}, "fixed": False, "params": {}},
            ],
            "constraints": [
                {"id": "c1", "type": "table_plane", "node_id": "cam1", "height_mm": 100.0, "node_a": None, "distance_mm": None, "anti_parallel": True},
                {"id": "c2", "type": "coaxial", "node_a": "laser1", "port_a": "out", "node_b": "cam1", "port_b": "in", "height_mm": 100.0, "bend_angle_deg": None},
            ],
            "record_history": False,
        },
    )
    assert put_resp.status_code == 200
    snap = put_resp.json()
    c2 = next(c for c in snap["project"]["constraints"] if c["id"] == "c2")
    assert set(c2.keys()) == {"id", "type", "enabled", "node_a", "port_a", "node_b", "port_b"}
    assert snap["solve_report"]["dof_remaining"] == 1
    assert snap["solve_report"]["unconstrained_modes"][0]["node_ids"] == ["cam1"]

    # Add position_pin via REST and verify clean serialization + full constraint solve
    pin_resp = client.post(
        "/api/v1/session/constraints",
        json={"type": "position_pin", "node_id": "cam1", "x_mm": 225.0, "y_mm": 0.0},
    )
    assert pin_resp.status_code == 200
    pin_snap = pin_resp.json()
    pin_c = next(c for c in pin_snap["project"]["constraints"] if c["type"] == "position_pin")
    assert set(pin_c.keys()) == {"id", "type", "enabled", "node_id", "x_mm", "y_mm"}
    assert pin_snap["solve_report"]["converged"] is True
    assert pin_snap["solve_report"]["dof_remaining"] == 0

    # Patch table_plane snap_grid_mm via REST, then clear via null
    snap_on = client.patch("/api/v1/session/constraints/c1", json={"snap_grid_mm": 25.0})
    assert snap_on.status_code == 200
    c1_on = next(c for c in snap_on.json()["project"]["constraints"] if c["id"] == "c1")
    assert c1_on["snap_grid_mm"] == 25.0

    snap_off = client.patch("/api/v1/session/constraints/c1", json={"snap_grid_mm": None})
    assert snap_off.status_code == 200
    c1_off = next(c for c in snap_off.json()["project"]["constraints"] if c["id"] == "c1")
    assert "snap_grid_mm" not in c1_off

    # Patch position_pin coordinates via MCP
    mcp_patch = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "patch_constraint",
                "arguments": {"constraint_id": pin_c["id"], "x_mm": 250.0, "y_mm": 0.0},
            },
        },
    )
    assert mcp_patch.status_code == 200
    import json as _json
    mcp_data = _json.loads(mcp_patch.json()["result"]["content"][0]["text"])
    cam_node = next(n for n in mcp_data["project"]["nodes"] if n["id"] == "cam1")
    assert abs(cam_node["pose"]["x"] - 250.0) < 1e-6


def test_batch_transform_delete_and_bench_resize_endpoints() -> None:
    from optilab.api.server import session
    from optilab.api.session import make_default_project

    session.replace_project(make_default_project(), record_history=False, action_label="test_batch_reset")

    # Resize bench table dimensions & verify persistence + undo
    bench_resp = client.patch(
        "/api/v1/session/bench",
        json={"widthMm": 1800, "heightMm": 1200, "gridPitchMm": 25.0},
    )
    assert bench_resp.status_code == 200
    bench = bench_resp.json()["project"]["bench"]
    assert bench["widthMm"] == 1800.0
    assert bench["heightMm"] == 1200.0

    # Invalid bench size rejected cleanly
    bad_bench = client.patch("/api/v1/session/bench", json={"widthMm": 100})
    assert bad_bench.status_code == 400

    # Add a position_pin on lens1, then batch move lens1 + cam1 together with sync_position_pins=True
    pin_resp = client.post(
        "/api/v1/session/constraints",
        json={"type": "position_pin", "node_id": "lens1", "x_mm": 0.0, "y_mm": 0.0},
    )
    assert pin_resp.status_code == 200
    batch_resp = client.patch(
        "/api/v1/session/nodes/batch",
        json={
            "updates": [
                {"id": "lens1", "pose": {"x": 25.0, "y": 50.0}},
                {"id": "cam1", "pose": {"x": 125.0, "y": 50.0}},
            ],
            "sync_position_pins": True,
        },
    )
    assert batch_resp.status_code == 200
    snap = batch_resp.json()
    pin = next(c for c in snap["project"]["constraints"] if c["type"] == "position_pin" and c["node_id"] == "lens1")
    assert abs(pin["x_mm"] - 25.0) < 1e-6
    assert abs(pin["y_mm"] - 50.0) < 1e-6

    # Batch delete lens1 and cam1 in one undo step
    del_resp = client.post("/api/v1/session/nodes/batch-delete", json={"node_ids": ["lens1", "cam1"]})
    assert del_resp.status_code == 200
    remaining_ids = {n["id"] for n in del_resp.json()["project"]["nodes"]}
    assert remaining_ids == {"laser1"}

    # Single Undo restores both nodes
    undo_resp = client.post("/api/v1/session/undo")
    assert undo_resp.status_code == 200
    restored_ids = {n["id"] for n in undo_resp.json()["project"]["nodes"]}
    assert {"laser1", "lens1", "cam1"}.issubset(restored_ids)
