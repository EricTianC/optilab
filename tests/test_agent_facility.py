"""Tests for the Harness-Agnostic Facility layer: digest, diff, Bench Transaction IR,
hardware contract selftest, /JOIN.md + topic docs, static UI serving, and `optilab` CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import numpy as np
import pytest
from fastapi.testclient import TestClient

from optilab import agent_cli
import optilab.api.server as server
from optilab.api.session import SharedProjectSession
from optilab.devices.adapters import (
    CallableCameraAdapter,
    InMemoryMockCameraAdapter,
    InMemoryMockSLMAdapter,
)
from optilab.devices.selftest import run_hardware_selftest, selftest_from_specs


@pytest.fixture
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(server, "session", SharedProjectSession(storage_dir=tmp_path))
    monkeypatch.setenv("OPTILAB_SERVE_UI", "0")
    with TestClient(server.app) as client:
        yield client


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_data_dir_env_and_docs_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "isolated_projects"
    monkeypatch.setenv("OPTILAB_DATA_DIR", str(data_dir))
    sess = SharedProjectSession()
    assert sess.storage_dir == data_dir
    assert data_dir.is_dir()

    monkeypatch.setattr(server, "session", sess)
    monkeypatch.setenv("OPTILAB_SERVE_UI", "0")
    with TestClient(server.app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["storage_dir"] == str(data_dir)
        assert h["ui_served"] is False

        r_join = client.get("/JOIN.md")
        assert r_join.status_code == 200
        assert "OptiLab" in r_join.text
        assert "optilab" in r_join.text
        assert "Idempotent Deploy" in r_join.text

        r_topics = client.get("/api/v1/docs")
        assert r_topics.status_code == 200
        assert "hardware" in r_topics.json()["topics"]

        r_hw = client.get("/api/v1/docs/hardware")
        assert r_hw.status_code == 200
        assert "hw selftest" in r_hw.text

        r_404 = client.get("/api/v1/docs/nonexistent")
        assert r_404.status_code == 404


def test_digest_diff_and_transaction_ir(isolated_client: TestClient) -> None:
    client = isolated_client

    r_dig0 = client.get("/api/v1/session/digest")
    assert r_dig0.status_code == 200
    dig0 = r_dig0.json()
    rev0 = dig0["revision"]
    assert dig0["workflow_stage"] == "design"
    assert dig0["beam"]["has_beam"] is True
    assert dig0["beam"]["target"]["transmission"] is not None
    assert dig0["beam"]["target"]["waist_offset_x_mm"] is not None
    assert len(json.dumps(dig0)) < len(json.dumps(client.get("/api/v1/session").json()))

    # Create empty project and build a laser -> slm -> lens -> camera bench atomically via dry_run first
    r_new = client.post("/api/v1/projects/new", json={"name": "IR Bench", "template": "empty"})
    assert r_new.status_code == 200
    rev_empty = r_new.json()["revision"]

    ops = [
        {"op": "add_node", "kind": "laser", "id": "laser1", "pose": {"x": 0, "y": 0, "z": 100}, "fixed": True},
        {"op": "add_node", "kind": "slm", "id": "slm1", "pose": {"x": 80, "y": 0, "z": 100}},
        {"op": "add_node", "kind": "lens", "id": "l1", "pose": {"x": 140, "y": 0, "z": 100}, "params": {"focal_length_mm": 120.0}},
        {"op": "add_node", "kind": "camera", "id": "cam1", "pose": {"x": 260, "y": 0, "z": 100}},
        {"op": "add_constraint", "type": "coaxial", "node_a": "laser1", "port_a": "out", "node_b": "slm1", "port_b": "in"},
        {"op": "add_constraint", "type": "axial_distance", "node_a": "laser1", "port_a": "out", "node_b": "slm1", "port_b": "in", "distance_mm": 80.0},
        {"op": "add_constraint", "type": "coaxial", "node_a": "slm1", "port_a": "out", "node_b": "l1", "port_b": "in"},
        {"op": "add_constraint", "type": "axial_distance", "node_a": "slm1", "port_a": "out", "node_b": "l1", "port_b": "in", "distance_mm": 60.0},
        {"op": "add_constraint", "type": "coaxial", "node_a": "l1", "port_a": "out", "node_b": "cam1", "port_b": "in"},
        {"op": "add_constraint", "type": "axial_distance", "node_a": "l1", "port_a": "out", "node_b": "cam1", "port_b": "in", "distance_mm": 120.0},
    ]

    # 1. Dry-run validates without mutating session
    r_dry = client.post(
        "/api/v1/session/apply",
        json={"ops": ops, "dry_run": True, "expected_revision": rev_empty},
    )
    assert r_dry.status_code == 200
    dry = r_dry.json()
    assert dry["applied"] is False
    assert dry["dry_run"] is True
    assert dry["revision"] == rev_empty
    assert dry["digest"]["solve"]["converged"] is True
    assert dry["digest"]["beam"]["segment_count"] == 3
    assert len(client.get("/api/v1/session/digest").json()["nodes"]) == 0

    # 2. Commit atomically as a single revision & undo step
    r_commit = client.post(
        "/api/v1/session/apply",
        json={"ops": ops, "dry_run": False, "expected_revision": rev_empty},
    )
    assert r_commit.status_code == 200
    committed = r_commit.json()
    assert committed["applied"] is True
    assert committed["revision"] == rev_empty + 1
    assert len(committed["digest"]["nodes"]) == 4

    # 3. Optimistic concurrency conflict (stale expected_revision)
    r_conflict = client.post(
        "/api/v1/session/apply",
        json={"ops": [{"op": "set_stage", "stage": "align"}], "expected_revision": rev_empty},
    )
    assert r_conflict.status_code == 409
    assert r_conflict.json()["detail"]["code"] == "revision_conflict"

    # 4. Atomic rollback on invalid mid-batch op
    rev_now = committed["revision"]
    r_bad = client.post(
        "/api/v1/session/apply",
        json={
            "ops": [
                {"op": "patch_node", "node_id": "l1", "params": {"focal_length_mm": 150.0}},
                {"op": "patch_node", "node_id": "l1", "params": {"focal_length_mm": 0.0}},
            ],
            "expected_revision": rev_now,
        },
    )
    assert r_bad.status_code == 400
    assert r_bad.json()["detail"]["op_index"] == 1
    assert client.get("/api/v1/session/digest").json()["revision"] == rev_now
    l1_node = next(n for n in client.get("/api/v1/session/digest").json()["nodes"] if n["id"] == "l1")
    assert l1_node["params"]["focal_length_mm"] == 120.0

    # 5. Semantic diff tracks changes accurately
    r_diff = client.get("/api/v1/session/diff", params={"since_revision": rev_empty})
    assert r_diff.status_code == 200
    diff = r_diff.json()
    assert diff["has_changes"] is True
    assert len(diff["nodes_added"]) == 4
    assert len(diff["constraints_added"]) == 10

    # 6. Stage freeze enforced inside transaction IR
    r_align = client.post(
        "/api/v1/session/apply",
        json={"ops": [{"op": "set_stage", "stage": "align"}], "expected_revision": rev_now},
    )
    assert r_align.status_code == 200
    r_frozen = client.post(
        "/api/v1/session/apply",
        json={"ops": [{"op": "patch_node", "node_id": "l1", "pose": {"x": 155.0}}]},
    )
    assert r_frozen.status_code == 400
    assert r_frozen.json()["detail"]["code"] == "stage_frozen"

    # 7. Single undo after switching back reverts cleanly
    client.post("/api/v1/session/undo")  # undo set_stage
    client.post("/api/v1/session/undo")  # undo entire 10-op build transaction
    assert len(client.get("/api/v1/session/digest").json()["nodes"]) == 0
    assert rev0 >= 1


def test_hardware_selftest_passes_and_catches_bugs(isolated_client: TestClient) -> None:
    # 1. Passing coupled mock SLM + Camera (including live grating smoke test)
    res_ok = selftest_from_specs(
        slm_spec="mock",
        camera_spec="mock",
        slm_kwargs={"resolution": (128, 128), "settle_time_ms": 0.0},
        camera_kwargs={"sensor_resolution": (256, 256), "zero_order_flux_adu_per_ms": 0.0},
        live_smoke=True,
        smoke_tilt_mrad=2.5,
    )
    assert res_ok["ok"] is True
    assert res_ok["failed"] == 0
    names = {c["name"]: c for c in res_ok["checks"]}
    assert names["coupled_slm_camera_sync"]["passed"] is True
    assert names["coupled_slm_camera_sync"]["metrics"]["centroid_shift_px"] > 1.0

    # 2. Catches transposed (nx, ny) camera driver bug
    bad_cam = CallableCameraAdapter(
        grab_frame_fn=lambda: np.zeros((120, 80), dtype=np.uint8),  # transposed! resolution is (120, 80) -> shape should be (80, 120)
        sensor_resolution=(120, 80),
        bit_depth=8,
    )
    res_bad_shape = run_hardware_selftest(camera=bad_cam)
    bad_cam.close()
    assert res_bad_shape["ok"] is False
    bad_checks = {c["name"]: c for c in res_bad_shape["checks"]}
    assert bad_checks["camera_frame_shape_dtype_finite"]["passed"] is False

    # 3. Catches uncoupled / stale camera frame during live smoke test
    slm = InMemoryMockSLMAdapter(resolution=(64, 64), settle_time_ms=0.0)
    static_cam = InMemoryMockCameraAdapter(
        sensor_resolution=(64, 64),
        coupled_slm=None,
        read_noise_adu=0.0,
        zero_order_flux_adu_per_ms=0.0,
    )
    res_stale = run_hardware_selftest(slm=slm, camera=static_cam, live_smoke=True)
    static_cam.close()
    slm.close()
    assert res_stale["ok"] is False
    stale_checks = {c["name"]: c for c in res_stale["checks"]}
    assert stale_checks["coupled_slm_camera_sync"]["passed"] is False

    # 4. HTTP endpoint works with specs & SaturationError returns structured 409
    r_http = isolated_client.post(
        "/api/v1/hardware/selftest",
        json={
            "slm_driver_spec": "mock",
            "camera_driver_spec": "mock",
            "slm_driver_kwargs": {"resolution": [64, 64], "settle_time_ms": 0.0},
            "camera_driver_kwargs": {"sensor_resolution": [128, 128], "zero_order_flux_adu_per_ms": 0.0},
            "live_smoke": True,
        },
    )
    assert r_http.status_code == 200
    assert r_http.json()["ok"] is True

    isolated_client.post(
        "/api/v1/hardware/config",
        json={
            "mode": "local_driver",
            "slm_driver_spec": "mock",
            "camera_driver_spec": "mock",
            "camera_driver_kwargs": {
                "sensor_resolution": [128, 128],
                "signal_offset_px": [0.0, 0.0],
                "signal_flux_adu_per_ms": 1e9,
                "zero_order_flux_adu_per_ms": 1e9,
            },
        },
    )
    r_sat = isolated_client.post(
        "/api/v1/hardware/camera/auto-expose",
        json={"roi_px": [40, 40, 48, 48], "min_ms": 0.01, "max_ms": 1.0},
    )
    assert r_sat.status_code == 409
    assert r_sat.json()["detail"]["code"] == "saturation_error"


def test_single_port_static_ui_serving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>OptiLab UI</body></html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    monkeypatch.setattr(server, "session", SharedProjectSession(storage_dir=tmp_path / "proj"))
    monkeypatch.setenv("OPTILAB_SERVE_UI", "1")
    monkeypatch.setenv("OPTILAB_STATIC_DIR", str(dist))
    with TestClient(server.app) as client:
        assert client.get("/api/v1/health").json()["ui_served"] is True
        assert "OptiLab UI" in client.get("/").text
        assert "console.log" in client.get("/assets/app.js").text
        assert "OptiLab" in client.get("/JOIN.md").text
        assert client.get("/api/v1/nonexistent").status_code == 404


def test_mcp_facility_tools(isolated_client: TestClient) -> None:
    def _mcp(tool: str, args: dict | None = None) -> dict:
        r = isolated_client.post(
            "/api/v1/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": args or {}},
            },
        )
        assert r.status_code == 200
        res = r.json()["result"]
        assert not res.get("isError"), res
        return json.loads(res["content"][0]["text"])

    dig = _mcp("get_bench_digest")
    rev = dig["revision"]
    dry = _mcp(
        "apply_bench_transaction",
        {"ops": [{"op": "set_stage", "stage": "align"}], "dry_run": True, "expected_revision": rev},
    )
    assert dry["applied"] is False
    committed = _mcp(
        "apply_bench_transaction",
        {"ops": [{"op": "set_stage", "stage": "align"}], "dry_run": False, "expected_revision": rev},
    )
    assert committed["applied"] is True
    diff = _mcp("get_bench_diff", {"since_revision": rev})
    assert diff["stage_change"] == {"before": "design", "after": "align"}

    st = _mcp(
        "run_hardware_selftest",
        {
            "slm_driver_spec": "mock",
            "camera_driver_spec": "mock",
            "slm_driver_kwargs": {"resolution": [64, 64], "settle_time_ms": 0.0},
            "camera_driver_kwargs": {"sensor_resolution": [64, 64], "zero_order_flux_adu_per_ms": 0.0},
            "live_smoke": True,
        },
    )
    assert st["ok"] is True


def test_cli_end_to_end_lifecycle_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Offline doc & local selftest
    assert agent_cli.main(["doc", "exit-codes"]) == agent_cli.EXIT_OK
    assert "expected_revision" in capsys.readouterr().out

    assert (
        agent_cli.main(
            [
                "hw",
                "selftest",
                "--slm",
                "mock",
                "--camera",
                "mock",
                "--slm-kwargs",
                '{"resolution":[64,64],"settle_time_ms":0}',
                "--camera-kwargs",
                '{"sensor_resolution":[128,128],"zero_order_flux_adu_per_ms":0}',
                "--live-smoke",
                "--json",
            ]
        )
        == agent_cli.EXIT_OK
    )
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # Live background daemon lifecycle: up -> doctor -> digest -> apply -> diff -> camera PNG -> escalate -> down
    port = _free_tcp_port()
    base_url = f"http://127.0.0.1:{port}"
    data_dir = tmp_path / "cli_data"
    try:
        rc = agent_cli.main(
            ["up", "--port", str(port), "--data-dir", str(data_dir), "--no-ui", "--cpu", "--json"]
        )
        assert rc == agent_cli.EXIT_OK
        up_out = json.loads(capsys.readouterr().out)
        assert up_out["ok"] is True
        assert up_out["api_url"] == base_url

        assert agent_cli.main(["doctor", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        doc_out = json.loads(capsys.readouterr().out)
        assert doc_out["server_reachable"] is True

        assert agent_cli.main(["digest", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        dig = json.loads(capsys.readouterr().out)
        rev1 = dig["revision"]

        # Dry-run & commit
        assert (
            agent_cli.main(
                [
                    "apply",
                    "--url",
                    base_url,
                    "--ops",
                    '[{"op":"patch_node","node_id":"lens1","params":{"focal_length_mm":150}}]',
                    "--dry-run",
                    "--expected-revision",
                    str(rev1),
                    "--json",
                ]
            )
            == agent_cli.EXIT_OK
        )
        assert json.loads(capsys.readouterr().out)["dry_run"] is True

        assert (
            agent_cli.main(
                [
                    "apply",
                    "--url",
                    base_url,
                    "--ops",
                    '[{"op":"patch_node","node_id":"lens1","params":{"focal_length_mm":150}}]',
                    "--expected-revision",
                    str(rev1),
                    "--json",
                ]
            )
            == agent_cli.EXIT_OK
        )
        assert json.loads(capsys.readouterr().out)["revision"] == rev1 + 1

        # Stale revision -> EXIT_CONFLICT (5)
        rc_conf = agent_cli.main(
            [
                "apply",
                "--url",
                base_url,
                "--ops",
                '[{"op":"set_stage","stage":"align"}]',
                "--expected-revision",
                str(rev1),
                "--json",
            ]
        )
        assert rc_conf == agent_cli.EXIT_CONFLICT
        capsys.readouterr()

        # Diff since rev1
        assert agent_cli.main(["diff", "--url", base_url, "--since", str(rev1), "--json"]) == agent_cli.EXIT_OK
        diff_out = json.loads(capsys.readouterr().out)
        assert diff_out["nodes_modified"][0]["id"] == "lens1"

        # Stage align -> pose edit yields EXIT_VALIDATION (2)
        assert agent_cli.main(["stage", "align", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        capsys.readouterr()
        rc_frz = agent_cli.main(
            [
                "apply",
                "--url",
                base_url,
                "--ops",
                '[{"op":"patch_node","node_id":"lens1","pose":{"x":120}}]',
                "--json",
            ]
        )
        assert rc_frz == agent_cli.EXIT_VALIDATION
        capsys.readouterr()

        # Simulate camera -> PNG written cleanly to file
        png_path = tmp_path / "spot.png"
        assert (
            agent_cli.main(
                ["sim", "camera", "--url", base_url, "--out", str(png_path), "--json"]
            )
            == agent_cli.EXIT_OK
        )
        cam_out = json.loads(capsys.readouterr().out)
        assert png_path.is_file() and png_path.stat().st_size > 50
        assert cam_out["saved_png"] == str(png_path.resolve())

        # Escalate raise & clear
        assert (
            agent_cli.main(
                [
                    "escalate",
                    "raise",
                    "--url",
                    base_url,
                    "--title",
                    "Add ND2",
                    "--reason",
                    "Signal saturated",
                    "--knob",
                    "Insert OD2 filter",
                    "--json",
                ]
            )
            == agent_cli.EXIT_OK
        )
        capsys.readouterr()
        assert agent_cli.main(["escalate", "clear", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        capsys.readouterr()

        # Saturated hardware auto-expose -> EXIT_SATURATION (3)
        assert (
            agent_cli.main(
                [
                    "hw",
                    "config",
                    "--url",
                    base_url,
                    "--mode",
                    "local_driver",
                    "--slm-driver",
                    "mock",
                    "--camera-driver",
                    "mock",
                    "--camera-kwargs",
                    '{"sensor_resolution":[128,128],"signal_offset_px":[0,0],"signal_flux_adu_per_ms":1000000000,"zero_order_flux_adu_per_ms":1000000000}',
                    "--json",
                ]
            )
            == agent_cli.EXIT_OK
        )
        capsys.readouterr()
        rc_sat = agent_cli.main(
            [
                "hw",
                "auto-expose",
                "--url",
                base_url,
                "--roi",
                "40,40,48,48",
                "--min-ms",
                "0.01",
                "--max-ms",
                "1.0",
                "--json",
            ]
        )
        assert rc_sat == agent_cli.EXIT_SATURATION
        capsys.readouterr()
    finally:
        agent_cli.main(["down", "--port", str(port), "--json"])
        capsys.readouterr()


def test_eval_toolbox_contract_t1_to_t4(isolated_client: TestClient, tmp_path: Path) -> None:
    client = isolated_client
    rev0 = client.get("/api/v1/session/digest").json()["revision"]

    # List & selftest all 4 built-in deterministic evaluators
    r_list = client.get("/api/v1/evals")
    assert r_list.status_code == 200
    names = {e["name"] for e in r_list.json()["evaluators"]}
    assert {"bench_integrity", "beam_merit", "alignment_readiness", "spot_array_uniformity"} <= names

    for ev_name in ("bench_integrity", "beam_merit", "alignment_readiness", "spot_array_uniformity"):
        r_st = client.post("/api/v1/evals/selftest", json={"evaluator": ev_name, "require_selftest": True})
        assert r_st.status_code == 200
        assert r_st.json()["ok"] is True, r_st.json()

        r_run = client.post("/api/v1/evals/run", json={"evaluator": ev_name, "params": {}, "as_gate": True})
        assert r_run.status_code == 200
        env = r_run.json()
        assert env["evaluator"] == ev_name
        assert env["deterministic"] is True
        assert env["advisory_only"] is False
        assert env["provenance"]["revision"] == rev0
        assert isinstance(env["metrics"], dict)

    # T1: Running evaluators never mutates session revision
    assert client.get("/api/v1/session/digest").json()["revision"] == rev0

    # T1 negative: mutating evaluator rejected by selftest & register
    mutating_code = """
from optilab.evals import EvalContext, Evaluator

def evaluate(ctx: EvalContext, params: dict) -> dict:
    ctx.project["name"] = "corrupted"
    return {"passed": True, "summary": "mutated", "metrics": {"x": 1}, "findings": [], "artifacts": []}

def selftest() -> None:
    assert evaluate(EvalContext.make_fixture(), {})["passed"] is True

EVALUATOR = Evaluator(
    name="bad_mutator",
    version="0.1.0",
    description="Mutates context",
    deterministic=True,
    evaluate_fn=evaluate,
    selftest_fn=selftest,
)
"""
    r_bad_mut = client.post("/api/v1/evals/register", json={"source_code": mutating_code})
    assert r_bad_mut.status_code == 400
    assert "selftest" in r_bad_mut.json()["detail"].lower()

    # T3 negative: non-deterministic evaluator lying as deterministic=True rejected
    flaky_code = """
from optilab.evals import EvalContext, Evaluator

_COUNT = 0
def evaluate(ctx: EvalContext, params: dict) -> dict:
    global _COUNT
    _COUNT += 1
    return {"passed": True, "summary": "flaky", "metrics": {"call": _COUNT}, "findings": [], "artifacts": []}

def selftest() -> None:
    assert evaluate(EvalContext.make_fixture(), {})["passed"] is True

EVALUATOR = Evaluator(
    name="flaky_liar",
    version="0.1.0",
    description="Claims deterministic but changes across calls",
    deterministic=True,
    evaluate_fn=evaluate,
    selftest_fn=selftest,
)
"""
    r_bad_flaky = client.post("/api/v1/evals/register", json={"source_code": flaky_code})
    assert r_bad_flaky.status_code == 400

    # T3 positive/negative: advisory evaluator (deterministic=False) registers & runs, but blocked from as_gate=True
    advisory_code = """
from optilab.evals import EvalContext, Evaluator

def evaluate(ctx: EvalContext, params: dict) -> dict:
    return {"passed": True, "summary": "advisory note", "metrics": {"nodes": len(ctx.project["nodes"])}, "findings": [], "artifacts": []}

def selftest() -> None:
    assert evaluate(EvalContext.make_fixture(), {})["passed"] is True

EVALUATOR = Evaluator(
    name="advisory_review",
    version="0.1.0",
    description="Non-deterministic advisory evaluator",
    deterministic=False,
    evaluate_fn=evaluate,
    selftest_fn=selftest,
)
"""
    r_adv_reg = client.post("/api/v1/evals/register", json={"source_code": advisory_code})
    assert r_adv_reg.status_code == 200
    r_adv_run = client.post("/api/v1/evals/run", json={"evaluator": "advisory_review", "as_gate": False})
    assert r_adv_run.status_code == 200
    assert r_adv_run.json()["advisory_only"] is True
    r_adv_gate = client.post("/api/v1/evals/run", json={"evaluator": "advisory_review", "as_gate": True})
    assert r_adv_gate.status_code == 400
    assert "advisory" in r_adv_gate.json()["detail"].lower()

    # T4 ratchet: custom deterministic evaluator registers, runs via REST + MCP, and unregisters cleanly
    good_code = """
from optilab.evals import EvalContext, Evaluator

def evaluate(ctx: EvalContext, params: dict) -> dict:
    lenses = [n for n in ctx.project.get("nodes", []) if n.get("kind") == "lens"]
    min_lenses = int(params.get("min_lenses", 1))
    passed = len(lenses) >= min_lenses
    return {
        "passed": passed,
        "summary": f"Found {len(lenses)} lens(es)",
        "metrics": {"lens_count": len(lenses)},
        "findings": [],
        "artifacts": [],
    }

def selftest() -> None:
    res = evaluate(EvalContext.make_fixture(), {"min_lenses": 1})
    assert res["passed"] is True

EVALUATOR = Evaluator(
    name="lens_count_check",
    version="0.1.0",
    description="Verify minimum number of lenses on bench",
    deterministic=True,
    evaluate_fn=evaluate,
    selftest_fn=selftest,
)
"""
    r_reg = client.post("/api/v1/evals/register", json={"source_code": good_code})
    assert r_reg.status_code == 200
    assert r_reg.json()["evaluator"]["name"] == "lens_count_check"

    r_mcp = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "run_evaluator", "arguments": {"evaluator": "lens_count_check", "as_gate": True}},
        },
    )
    assert r_mcp.status_code == 200
    mcp_res = json.loads(r_mcp.json()["result"]["content"][0]["text"])
    assert mcp_res["passed"] is True
    assert mcp_res["metrics"]["lens_count"] >= 1

    # Refuses unregistering built-in, succeeds unregistering custom
    assert client.delete("/api/v1/evals/bench_integrity").status_code == 400
    assert client.delete("/api/v1/evals/lens_count_check").status_code == 200
    assert client.delete("/api/v1/evals/advisory_review").status_code == 200


def test_contract_v01_cli_show_occ_provenance_and_eval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # O5: doc --json & topics
    assert agent_cli.main(["doc", "topics", "--json"]) == agent_cli.EXIT_OK
    assert "eval" in json.loads(capsys.readouterr().out)["topics"]
    assert agent_cli.main(["doc", "eval", "--json"]) == agent_cli.EXIT_OK
    assert "C_toolbox" in json.loads(capsys.readouterr().out)["content"]

    # G2: missing --file returns clean EXIT_VALIDATION (2)
    assert agent_cli.main(["apply", "--file", str(tmp_path / "missing.json"), "--json"]) == agent_cli.EXIT_VALIDATION
    capsys.readouterr()

    port = _free_tcp_port()
    base_url = f"http://127.0.0.1:{port}"
    data_dir = tmp_path / "v01_data"
    other_dir = tmp_path / "other_data"
    try:
        assert (
            agent_cli.main(["up", "--port", str(port), "--data-dir", str(data_dir), "--no-ui", "--cpu", "--json"])
            == agent_cli.EXIT_OK
        )
        capsys.readouterr()

        # D3 silent-corruption guard: `up --data-dir <other>` on same port fails cleanly
        assert (
            agent_cli.main(["up", "--port", str(port), "--data-dir", str(other_dir), "--no-ui", "--cpu", "--json"])
            == agent_cli.EXIT_HARDWARE
        )
        capsys.readouterr()

        assert agent_cli.main(["digest", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        dig = json.loads(capsys.readouterr().out)
        rev1 = dig["revision"]

        # O3: read-open lossless drill-down (`show`)
        assert agent_cli.main(["show", "node", "lens1", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        node_show = json.loads(capsys.readouterr().out)
        assert node_show["node"]["id"] == "lens1"
        assert "rx" in node_show["node"]["pose"]
        assert node_show["beam_report"] is not None

        assert agent_cli.main(["show", "node", "does_not_exist", "--url", base_url, "--json"]) == agent_cli.EXIT_VALIDATION
        capsys.readouterr()

        assert agent_cli.main(["show", "beam", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        assert len(json.loads(capsys.readouterr().out)["component_reports"]) >= 2

        snap_file = tmp_path / "snapshot.json"
        assert agent_cli.main(["show", "project", "--out", str(snap_file), "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        snap_rcpt = json.loads(capsys.readouterr().out)
        assert snap_file.is_file() and snap_rcpt["revision"] == rev1

        # W2: apply --dry-run includes diff blast radius
        assert (
            agent_cli.main(
                [
                    "apply",
                    "--url",
                    base_url,
                    "--ops",
                    '[{"op":"patch_node","node_id":"lens1","params":{"focal_length_mm":140}}]',
                    "--dry-run",
                    "--expected-revision",
                    str(rev1),
                    "--json",
                ]
            )
            == agent_cli.EXIT_OK
        )
        dry_res = json.loads(capsys.readouterr().out)
        assert dry_res["diff"]["nodes_modified"][0]["id"] == "lens1"

        # W3: OCC on `stage`
        assert agent_cli.main(["stage", "align", "--expected-revision", str(rev1 + 99), "--url", base_url, "--json"]) == agent_cli.EXIT_CONFLICT
        capsys.readouterr()
        assert agent_cli.main(["stage", "align", "--expected-revision", str(rev1), "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        rev2 = json.loads(capsys.readouterr().out)["revision"]
        assert rev2 == rev1 + 1

        # O4: camera provenance + tolerance --out + spot_array_uniformity on saved PNG
        cam_png = tmp_path / "cam_prov.png"
        assert agent_cli.main(["sim", "camera", "--out", str(cam_png), "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        cam_out = json.loads(capsys.readouterr().out)
        assert cam_out["provenance"]["revision"] == rev2
        assert cam_png.is_file()

        tol_json = tmp_path / "tol.json"
        assert (
            agent_cli.main(["sim", "tolerance", "--trials", "15", "--out", str(tol_json), "--url", base_url, "--json"])
            == agent_cli.EXIT_OK
        )
        tol_out = json.loads(capsys.readouterr().out)
        assert tol_json.is_file() and tol_out["saved_json"] == str(tol_json.resolve())
        assert "samples" not in (tol_out.get("monte_carlo") or {})

        # C_toolbox CLI: eval list / run / gate / register / unregister
        assert agent_cli.main(["eval", "list", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        assert len(json.loads(capsys.readouterr().out)["evaluators"]) >= 4

        assert (
            agent_cli.main(
                [
                    "eval",
                    "run",
                    "spot_array_uniformity",
                    "--params",
                    json.dumps({"image_path": str(cam_png), "allow_saturation": True}),
                    "--gate",
                    "--url",
                    base_url,
                    "--json",
                ]
            )
            == agent_cli.EXIT_OK
        )
        ev_img = json.loads(capsys.readouterr().out)
        assert ev_img["metrics"]["source"] == "file"
        assert ev_img["provenance"]["revision"] == rev2

        # Failing threshold with --gate exits EXIT_VALIDATION (2)
        assert (
            agent_cli.main(
                [
                    "eval",
                    "run",
                    "beam_merit",
                    "--params",
                    '{"max_spot_radius_mm": 0.00001}',
                    "--gate",
                    "--url",
                    base_url,
                    "--json",
                ]
            )
            == agent_cli.EXIT_VALIDATION
        )
        capsys.readouterr()

        # Register custom evaluator from disk via CLI ratchet
        custom_py = tmp_path / "my_eval.py"
        custom_py.write_text(
            """from optilab.evals import EvalContext, Evaluator

def evaluate(ctx: EvalContext, params: dict) -> dict:
    return {"passed": True, "summary": "ok", "metrics": {"n": len(ctx.project["nodes"])}, "findings": [], "artifacts": []}

def selftest() -> None:
    assert evaluate(EvalContext.make_fixture(), {})["passed"] is True

EVALUATOR = Evaluator(
    name="cli_ratchet_eval",
    version="0.1.0",
    description="CLI registered test evaluator",
    deterministic=True,
    evaluate_fn=evaluate,
    selftest_fn=selftest,
)
""",
            encoding="utf-8",
        )
        assert agent_cli.main(["eval", "selftest", str(custom_py), "--require-selftest", "--json"]) == agent_cli.EXIT_OK
        capsys.readouterr()
        assert agent_cli.main(["eval", "register", str(custom_py), "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        capsys.readouterr()
        assert agent_cli.main(["eval", "run", "cli_ratchet_eval", "--gate", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        assert json.loads(capsys.readouterr().out)["metrics"]["n"] >= 1
        assert agent_cli.main(["eval", "unregister", "cli_ratchet_eval", "--url", base_url, "--json"]) == agent_cli.EXIT_OK
        capsys.readouterr()
    finally:
        # D3: idempotent `down` (first stops, second succeeds with already_stopped=True)
        assert agent_cli.main(["down", "--port", str(port), "--json"]) == agent_cli.EXIT_OK
        capsys.readouterr()
        assert agent_cli.main(["down", "--port", str(port), "--json"]) == agent_cli.EXIT_OK
        assert json.loads(capsys.readouterr().out)["already_stopped"] is True
