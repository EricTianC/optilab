"""End-to-end tests for Lightroom-style 3-stage workflow, triage, hardware bridge, probe calibration & MCP."""

from __future__ import annotations

import base64
import math
from fastapi.testclient import TestClient
import numpy as np

from optilab.api.server import app, session

client = TestClient(app)


def _setup_slm_bench_project(workflow_stage: str = "design") -> dict:
    resp = client.put(
        "/api/v1/session/project",
        json={
            "name": "Lightroom Workflow SLM Bench",
            "workflow_stage": workflow_stage,
            "nodes": [
                {
                    "id": "laser1",
                    "kind": "laser",
                    "pose": {"x": 0.0, "y": 0.0, "z": 100.0},
                    "fixed": True,
                    "params": {"wavelength_nm": 632.8, "waist_radius_mm": 0.6, "m2": 1.0},
                },
                {
                    "id": "slm1",
                    "kind": "slm",
                    "pose": {"x": 50.0, "y": 0.0, "z": 100.0},
                    "fixed": False,
                    "params": {"pixel_pitch_um": 25.0, "aperture_radius_mm": 8.0},
                    "geometry_mode": "transmissive",
                    "modulation_mode": "phase",
                    "phase_layers": [],
                },
                {
                    "id": "lens1",
                    "kind": "lens",
                    "pose": {"x": 70.0, "y": 0.0, "z": 100.0},
                    "fixed": False,
                    "params": {"focal_length_mm": 200.0, "aperture_radius_mm": 12.7},
                },
                {
                    "id": "cam1",
                    "kind": "camera",
                    "pose": {"x": 270.0, "y": 0.0, "z": 100.0},
                    "fixed": False,
                    "params": {
                        "aperture_radius_mm": 5.0,
                        "sensor_width_mm": 10.0,
                        "sensor_height_mm": 10.0,
                        "pixel_pitch_um": 3.45,
                        "bit_depth": 12.0,
                    },
                },
            ],
            "constraints": [
                {"id": "c1", "enabled": True, "type": "table_plane", "node_id": "slm1", "height_mm": 100.0},
                {"id": "c2", "enabled": True, "type": "table_plane", "node_id": "lens1", "height_mm": 100.0},
                {"id": "c3", "enabled": True, "type": "table_plane", "node_id": "cam1", "height_mm": 100.0},
                {"id": "c4", "enabled": True, "type": "coaxial", "node_a": "laser1", "port_a": "out", "node_b": "slm1", "port_b": "in"},
                {"id": "c5", "enabled": True, "type": "axial_distance", "node_a": "laser1", "port_a": "out", "node_b": "slm1", "port_b": "in", "distance_mm": 50.0},
                {"id": "c6", "enabled": True, "type": "coaxial", "node_a": "slm1", "port_a": "out", "node_b": "lens1", "port_b": "in"},
                {"id": "c7", "enabled": True, "type": "axial_distance", "node_a": "slm1", "port_a": "out", "node_b": "lens1", "port_b": "in", "distance_mm": 20.0},
                {"id": "c8", "enabled": True, "type": "coaxial", "node_a": "lens1", "port_a": "out", "node_b": "cam1", "port_b": "in"},
                {"id": "c9", "enabled": True, "type": "axial_distance", "node_a": "lens1", "port_a": "out", "node_b": "cam1", "port_b": "in", "distance_mm": 200.0},
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_scenario_a_stage_freeze_and_roundtrip() -> None:
    snap0 = _setup_slm_bench_project("design")
    assert snap0["project"]["workflow_stage"] == "design"
    assert snap0["solve_report"]["geometry_frozen"] is False
    lens_pose0 = next(n["pose"] for n in snap0["project"]["nodes"] if n["id"] == "lens1")
    n_constraints0 = len(snap0["project"]["constraints"])

    # Switch to align stage -> nominal geometry frozen
    r_align = client.patch("/api/v1/session/stage", json={"stage": "align"})
    assert r_align.status_code == 200
    snap_align = r_align.json()
    assert snap_align["project"]["workflow_stage"] == "align"
    assert snap_align["solve_report"]["geometry_frozen"] is True

    # Pose edits and constraint additions must fail with HTTP 400
    r_pose_err = client.patch(
        "/api/v1/session/nodes/lens1",
        json={"pose": {"x": 95.0}},
    )
    assert r_pose_err.status_code == 400
    r_constr_err = client.post(
        "/api/v1/session/constraints",
        json={"type": "table_plane", "node_id": "lens1", "height_mm": 100.0},
    )
    assert r_constr_err.status_code == 400

    # error_spec edits succeed while nominal pose stays strictly unchanged
    r_err = client.patch(
        "/api/v1/session/nodes/lens1",
        json={"error_spec": {"dx_mm": 0.25}},
    )
    assert r_err.status_code == 200
    snap_err = r_err.json()
    lens_pose1 = next(n["pose"] for n in snap_err["project"]["nodes"] if n["id"] == "lens1")
    assert lens_pose1 == lens_pose0
    assert next(n["error_spec"]["dx_mm"] for n in snap_err["project"]["nodes"] if n["id"] == "lens1") == 0.25

    # Roundtrip back to design restores constraint solving without data loss
    r_design = client.patch("/api/v1/session/stage", json={"stage": "design"})
    assert r_design.status_code == 200
    snap_design = r_design.json()
    assert snap_design["solve_report"]["geometry_frozen"] is False
    assert len(snap_design["project"]["constraints"]) == n_constraints0


def test_scenario_b_triage_human_vs_slm_compensation() -> None:
    _setup_slm_bench_project("align")

    # Small decenter on lens1 -> no clipping, within SLM blaze budget -> slm_absorbable
    r_patch = client.patch(
        "/api/v1/session/nodes/lens1",
        json={"error_spec": {"dx_mm": 0.20, "dy_mm": 0.0}},
    )
    assert r_patch.status_code == 200

    r_triage = client.get("/api/v1/session/triage")
    assert r_triage.status_code == 200
    triage = r_triage.json()
    assert triage["has_beam"] is True
    assert triage["summary"]["slm_absorbable_count"] >= 1
    assert triage["slm_budget"]["budget_pct"] < 30.0

    cam_before = client.get("/api/v1/session/camera-sim?view_mode=auto_roi").json()
    assert abs(cam_before["measured"]["cx_mm"]) > 0.15

    r_comp = client.post("/api/v1/session/triage/compensate")
    assert r_comp.status_code == 200
    cam_after = client.get("/api/v1/session/camera-sim?view_mode=auto_roi").json()
    assert abs(cam_after["measured"]["cx_mm"]) < 0.015

    # Large upstream laser tilt -> downstream clipping > 20% -> human_must_adjust with mrad knob instruction
    r_tilt = client.patch(
        "/api/v1/session/nodes/laser1",
        json={"error_spec": {"tilt_x_mrad": 45.0}},
    )
    assert r_tilt.status_code == 200
    triage2 = client.get("/api/v1/session/triage").json()
    assert triage2["summary"]["human_must_count"] >= 1
    assert any(sc["clipping_loss"] > 0.20 for sc in triage2["surface_clearances"])
    human_items = [it for it in triage2["items"] if it["category"] == "human_must_adjust"]
    assert human_items
    assert any("mrad" in it["message"] for it in human_items)


def test_scenario_c_virtual_rig_probe_calibration_and_spot_array_synthesis() -> None:
    _setup_slm_bench_project("live")
    client.post(
        "/api/v1/hardware/config",
        json={
            "mode": "virtual_rig",
            "rig_truth_offsets": {
                "lens1": {"dx_mm": 0.22, "dy_mm": -0.15, "dz_mm": 1.6},
            },
        },
    )

    r_cal = client.post("/api/v1/session/calibrate-probes", json={})
    assert r_cal.status_code == 200, r_cal.text
    cal = r_cal.json()
    assert cal["infer_node_id"] == "lens1"
    inferred = cal["inferred_offset"]
    assert abs(inferred["dx_mm"] - 0.22) < 0.025
    assert abs(inferred["dy_mm"] - (-0.15)) < 0.025
    assert cal["residual_after_mm"] < 0.2 * max(cal["residual_before_mm"], 1e-6)

    lens_err = next(
        n["error_spec"] for n in cal["snapshot"]["project"]["nodes"] if n["id"] == "lens1"
    )
    assert abs(lens_err["dx_mm"] - 0.22) < 0.025

    r_synth = client.post(
        "/api/v1/session/synthesize-target",
        json={
            "target_spec": {"kind": "spot_array", "rows": 3, "cols": 3},
            "steps": 55,
            "lr": 0.34,
            "grid_size": 96,
        },
    )
    assert r_synth.status_code == 200, r_synth.text
    synth = r_synth.json()
    assert synth["target_pcc"] > 0.85
    slm_layers = next(
        n["phase_layers"] for n in synth["snapshot"]["project"]["nodes"] if n["id"] == "slm1"
    )
    assert any(l.get("id") == "synthesized_target" for l in slm_layers)


def test_scenario_d_external_stream_push_and_mcp_human_escalation() -> None:
    _setup_slm_bench_project("live")
    r_cfg = client.post("/api/v1/hardware/config", json={"mode": "external_stream"})
    assert r_cfg.status_code == 200

    # Synthetic 128x128 8-bit frame with Gaussian spot shifted to (+0.18 mm, -0.09 mm)
    w, h = 128, 128
    pitch_mm = 3.45e-3
    xs = (np.arange(w) - 0.5 * (w - 1)) * pitch_mm
    ys = (np.arange(h) - 0.5 * (h - 1)) * pitch_mm
    X, Y = np.meshgrid(xs, ys)
    img = (
        10.0
        + 210.0 * np.exp(-2.0 * (((X - 0.12) ** 2 + (Y + 0.06) ** 2) / (0.04 ** 2)))
    )
    arr_u16 = np.clip(np.round(img), 0, 255).astype("<u2")
    b64 = base64.b64encode(arr_u16.tobytes()).decode("ascii")

    r_push = client.post(
        "/api/v1/hardware/camera/cam1/push-frame",
        json={"width": w, "height": h, "bit_depth": 8, "adu_u16_b64": b64},
    )
    assert r_push.status_code == 200, r_push.text
    assert r_push.json()["hardware_status"]["external_cameras"]["cam1"]["frame_seq"] == 1

    r_cap = client.get("/api/v1/hardware/capture?view_mode=woi&woi_x0_mm=-0.22&woi_y0_mm=-0.22&woi_x1_mm=0.22&woi_y1_mm=0.22")
    assert r_cap.status_code == 200, r_cap.text
    cap = r_cap.json()
    assert cap["source_mode"] == "external_stream"
    assert cap["measured"]["peak_adu"] >= 200
    assert abs(cap["measured"]["cx_mm"] - 0.12) < 0.015
    assert abs(cap["measured"]["cy_mm"] - (-0.06)) < 0.015

    # MCP human intervention escalation & clear
    r_esc = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "request_human_intervention",
                "arguments": {
                    "title": "请手动微调 M1 俯仰旋钮",
                    "reason": "光束在 SLM 边缘截光 24%",
                    "node_id": "m1",
                    "knob_instruction": "m1.tilt_x_mrad -2.5 mrad",
                    "severity": "critical",
                },
            },
        },
    )
    assert r_esc.status_code == 200
    snap1 = client.get("/api/v1/session").json()
    assert snap1["human_escalation"] is not None
    assert snap1["human_escalation"]["node_id"] == "m1"

    r_clr = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "clear_human_intervention", "arguments": {}},
        },
    )
    assert r_clr.status_code == 200
    snap2 = client.get("/api/v1/session").json()
    assert snap2["human_escalation"] is None

    # Restore twin_sim mode cleanly
    client.post("/api/v1/hardware/config", json={"mode": "twin_sim"})
