"""Tests for collaborative SharedProjectSession, WebSocket broadcast, merit/sensitivity, and MCP."""

from __future__ import annotations

import json
from fastapi.testclient import TestClient

from optilab.api.server import app, session
from optilab.api.session import make_default_project


client = TestClient(app)


def _reset_session() -> None:
    session.replace_project(make_default_project(), record_history=False, action_label="test_reset")


def test_session_atomic_crud_bounds_and_undo_redo() -> None:
    _reset_session()

    snap0 = client.get("/api/v1/session").json()
    rev0 = snap0["revision"]
    assert len(snap0["project"]["nodes"]) == 3
    assert snap0["solve_report"]["converged"] is True

    # Invalid parameter bounds rejected cleanly with HTTP 400
    bad_zero = client.patch("/api/v1/session/nodes/lens1", json={"params": {"focal_length_mm": 0.0}})
    assert bad_zero.status_code == 400
    bad_min = client.patch("/api/v1/session/nodes/laser1", json={"params": {"wavelength_nm": 50.0}})
    assert bad_min.status_code == 400

    # Valid atomic patch on lens1 focal_length_mm
    patched = client.patch("/api/v1/session/nodes/lens1", json={"params": {"focal_length_mm": 200.0}})
    assert patched.status_code == 200
    p_data = patched.json()
    assert p_data["revision"] == rev0 + 1
    assert p_data["can_undo"] is True
    lens1 = next(n for n in p_data["project"]["nodes"] if n["id"] == "lens1")
    assert lens1["params"]["focal_length_mm"] == 200.0

    # Add a new camera node atomically
    added = client.post("/api/v1/session/nodes", json={"kind": "lens", "pose": {"x": 75.0, "y": 0.0}})
    assert added.status_code == 200
    assert len(added.json()["project"]["nodes"]) == 4

    # Undo back twice -> restores 3 nodes and f=100
    u1 = client.post("/api/v1/session/undo").json()
    assert len(u1["project"]["nodes"]) == 3
    u2 = client.post("/api/v1/session/undo").json()
    lens1_restored = next(n for n in u2["project"]["nodes"] if n["id"] == "lens1")
    assert lens1_restored["params"]["focal_length_mm"] == 100.0

    # Redo restores f=200
    r1 = client.post("/api/v1/session/redo").json()
    lens1_redone = next(n for n in r1["project"]["nodes"] if n["id"] == "lens1")
    assert lens1_redone["params"]["focal_length_mm"] == 200.0


def test_session_evaluate_merit_and_sensitivity() -> None:
    _reset_session()
    resp = client.get("/api/v1/session/evaluate")
    assert resp.status_code == 200
    data = resp.json()
    assert data["has_beam"] is True
    assert data["target_node_id"] == "cam1"
    assert data["metrics"]["spot_radius_avg_mm"] > 0.0
    assert len(data["sensitivities"]) >= 3
    targets = [s["target"] for s in data["sensitivities"]]
    assert any("lens1.focal_length_mm" in t for t in targets)


def test_websocket_broadcast_on_agent_mutation() -> None:
    _reset_session()
    with client.websocket_connect("/api/v1/session/ws") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "session_snapshot"
        init_rev = init_msg["data"]["revision"]

        # Simulate external Agent patching focal_length_mm via REST
        resp = client.patch("/api/v1/session/nodes/lens1", json={"params": {"focal_length_mm": 160.0}})
        assert resp.status_code == 200

        push_msg = ws.receive_json()
        assert push_msg["type"] == "session_snapshot"
        assert push_msg["data"]["revision"] == init_rev + 1
        lens1 = next(n for n in push_msg["data"]["project"]["nodes"] if n["id"] == "lens1")
        assert lens1["params"]["focal_length_mm"] == 160.0


def test_mcp_jsonrpc_tool_workflow() -> None:
    _reset_session()

    init = client.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init.status_code == 200
    assert init.json()["result"]["serverInfo"]["name"] == "optilab-cad-mcp"

    tools = client.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = {t["name"] for t in tools.json()["result"]["tools"]}
    assert {"get_bench_state", "patch_component", "evaluate_beam_merit", "undo"}.issubset(tool_names)

    call_patch = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "patch_component",
                "arguments": {"node_id": "lens1", "params": {"focal_length_mm": 180.0}},
            },
        },
    )
    assert call_patch.status_code == 200
    patched_payload = json.loads(call_patch.json()["result"]["content"][0]["text"])
    lens1 = next(n for n in patched_payload["project"]["nodes"] if n["id"] == "lens1")
    assert lens1["params"]["focal_length_mm"] == 180.0

    call_eval = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "evaluate_beam_merit", "arguments": {}},
        },
    )
    eval_payload = json.loads(call_eval.json()["result"]["content"][0]["text"])
    assert eval_payload["has_beam"] is True
    assert eval_payload["metrics"]["wx_mm"] > 0.0

    call_undo = client.post(
        "/api/v1/mcp",
        json={"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "undo", "arguments": {}}},
    )
    undo_payload = json.loads(call_undo.json()["result"]["content"][0]["text"])
    lens1_u = next(n for n in undo_payload["project"]["nodes"] if n["id"] == "lens1")
    assert lens1_u["params"]["focal_length_mm"] == 100.0



def test_project_lifecycle_create_rename_open_duplicate_delete() -> None:
    _reset_session()

    created = client.post(
        "/api/v1/projects/new",
        json={"name": "迈克尔逊干涉仪实验", "template": "empty", "bench": {"gridPitchMm": 25.0}},
    )
    assert created.status_code == 200
    c_data = created.json()
    new_pid = c_data["project_id"]
    assert c_data["project"]["name"] == "迈克尔逊干涉仪实验"
    assert len(c_data["project"]["nodes"]) == 0
    empty_cam = client.get("/api/v1/session/camera-sim?view_mode=full_sensor&grid_size=96")
    assert empty_cam.status_code == 200
    assert empty_cam.json()["has_beam"] is False
    empty_tol = client.get("/api/v1/session/tolerance")
    assert empty_tol.status_code == 200
    assert empty_tol.json()["has_beam"] is False
    empty_put = client.put("/api/v1/session/project", json={"name": "迈克尔逊干涉仪实验", "nodes": [], "constraints": []})
    assert empty_put.status_code == 200

    renamed = client.patch("/api/v1/session/project/rename", json={"name": "马赫曾德尔干涉仪 v2"})
    assert renamed.status_code == 200
    assert renamed.json()["project"]["name"] == "马赫曾德尔干涉仪 v2"

    dup = client.post("/api/v1/projects/duplicate", json={"name": "干涉仪备份"})
    assert dup.status_code == 200
    dup_pid = dup.json()["project_id"]
    assert dup_pid != new_pid
    assert dup.json()["project"]["name"] == "干涉仪备份"

    listed = client.get("/api/v1/projects")
    assert listed.status_code == 200
    pids = {p["project_id"] for p in listed.json()["projects"]}
    assert {new_pid, dup_pid}.issubset(pids)

    opened = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "open_project", "arguments": {"project_id": new_pid}},
        },
    )
    assert opened.status_code == 200
    open_payload = json.loads(opened.json()["result"]["content"][0]["text"])
    assert open_payload["project_id"] == new_pid
    assert open_payload["project"]["name"] == "马赫曾德尔干涉仪 v2"

    deleted = client.delete(f"/api/v1/projects/{dup_pid}")
    assert deleted.status_code == 200
    rem_pids = {p["project_id"] for p in deleted.json()["projects"]}
    assert dup_pid not in rem_pids

    client.post("/api/v1/projects/laser-lens-camera/open")
    client.delete(f"/api/v1/projects/{new_pid}")