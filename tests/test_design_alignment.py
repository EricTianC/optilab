"""Regression coverage for display-only DAG rays and nominal design edits."""

import math

import pytest
from fastapi.testclient import TestClient

import optilab.api.server as server
from optilab.api.session import SharedProjectSession


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "session", SharedProjectSession(storage_dir=tmp_path))
    monkeypatch.setattr(server, "ws_hub", server.WebSocketHub())
    with TestClient(server.app) as test_client:
        yield test_client


def _node(node_id, kind, x, y, rz=0.0, *, z=100.0, fixed=False, params=None, **fields):
    return {
        "id": node_id, "kind": kind, "fixed": fixed,
        "pose": {"x": x, "y": y, "z": z, "rz": rz},
        "params": params or {}, **fields,
    }


def _project(client, nodes, *, constraints=(), stage="design"):
    response = client.put("/api/v1/session/project", json={
        "name": "DAG alignment", "workflow_stage": stage, "nodes": nodes,
        "constraints": constraints,
    })
    response.raise_for_status()
    return response.json()


def _align(client, source, target, **options):
    return client.post("/api/v1/session/align", json={
        "node_id": source, "target_node_id": target, **options,
    })


def _by_id(snapshot):
    return {node["id"]: node for node in snapshot["project"]["nodes"]}


def test_escaped_split_branch_can_be_routed_without_touching_other_arm(client):
    before = _project(client, [
        _node("laser", "laser", -125, 0, fixed=True),
        _node("split", "beamsplitter", 0, 0, -math.pi / 4, fixed=True, params={"split_ratio": 0.3}),
        _node("cam_t", "camera", 100, 0, fixed=True),
        _node("cam_r", "camera", 40, 100),
    ])
    assert [(s["branch_id"], s["to_node_id"]) for s in before["segments"]] == [("main", "split"), ("T", "cam_t")]
    [ray] = before["escaped_rays"]
    assert ray["from_node_id"] == "split"
    assert ray["branch_id"] == "R"
    assert ray["branch_power"] == pytest.approx(0.3)
    assert ray["parent_segment_index"] == 0
    assert ray["direction"] == pytest.approx([0, 1, 0])
    assert ray["end_mm"][1] == pytest.approx(before["project"]["bench"]["heightMm"] / 2)

    ambiguous = _align(client, "split", "cam_r", mode="place_target")
    assert ambiguous.status_code == 400
    assert client.get("/api/v1/session").json()["revision"] == before["revision"]
    response = _align(client, "split", "cam_r", mode="place_target", branch_id="R", expected_revision=before["revision"])
    response.raise_for_status()
    after = response.json()
    assert after["escaped_rays"] == []
    assert after["segments"][:2] == before["segments"]
    assert [(s["branch_id"], s["to_node_id"]) for s in after["segments"][2:]] == [("R", "cam_r")]
    assert _by_id(after)["cam_r"]["pose"]["x"] == pytest.approx(0)
    for node_id in ("laser", "split", "cam_t"):
        assert _by_id(after)[node_id] == _by_id(before)[node_id]


def test_reflective_slm_aim_preserves_layer_stack_and_undoes_pose(client):
    _project(client, [
        _node("laser", "laser", -125, 0, fixed=True),
        _node("slm", "slm", 0, 0, -math.pi / 4, geometry_mode="reflective"),
        _node("camera", "camera", 100, 100, math.pi / 4, fixed=True),
    ], constraints=[{"id": "height", "type": "table_plane", "node_id": "slm", "height_mm": 100}])
    loaded = client.post("/api/v1/session/slm/slm/set-phase", json={"phase": [[0.0, 0.8], [0.3, 1.2]]})
    loaded.raise_for_status()
    before = loaded.json()
    assert before["escaped_rays"][0]["from_node_id"] == "slm"
    response = _align(client, "slm", "camera")
    response.raise_for_status()
    aligned = response.json()
    assert aligned["segments"][-1]["to_node_id"] == "camera"
    assert aligned["escaped_rays"] == []
    slm = _by_id(aligned)["slm"]
    assert slm["geometry_mode"] == "reflective"
    assert slm["phase_layers"] == _by_id(before)["slm"]["phase_layers"]
    assert aligned["project"]["constraints"] == before["project"]["constraints"]
    undo = client.post("/api/v1/session/undo").json()
    assert undo["escaped_rays"][0]["from_node_id"] == "slm"
    assert _by_id(undo)["slm"]["pose"] == pytest.approx(_by_id(before)["slm"]["pose"])


@pytest.mark.parametrize("stage", ["align", "live"])
def test_design_only_alignment_cannot_bypass_stage_freeze(client, stage):
    before = _project(client, [
        _node("laser", "laser", 0, 0), _node("camera", "camera", 100, 40),
    ], stage=stage)
    response = _align(client, "laser", "camera", project_id=before["project_id"], expected_revision=before["revision"])
    assert response.status_code == 400
    assert "frozen" in response.json()["detail"]
    after = client.get("/api/v1/session").json()
    assert after["revision"] == before["revision"]
    assert after["project"] == before["project"]


def test_stale_or_constrained_alignment_is_atomic(client):
    before = _project(client, [
        _node("laser", "laser", 0, 0),
        _node("camera", "camera", 100, 0, z=160, fixed=True),
    ], constraints=[{"id": "height", "type": "table_plane", "node_id": "laser", "height_mm": 100}])
    assert _align(client, "laser", "camera", expected_revision=before["revision"] - 1).status_code == 400
    assert _align(client, "laser", "camera").status_code == 400
    after = client.get("/api/v1/session").json()
    assert after["revision"] == before["revision"]
    assert after["project"] == before["project"]
    assert after["escaped_rays"] == before["escaped_rays"]
