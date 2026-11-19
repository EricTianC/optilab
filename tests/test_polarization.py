"""Optical and session regressions for Jones fields on the Tier-3 DAG."""

import json
import math

from fastapi.testclient import TestClient
import pytest
import torch

import optilab.api.server as server
from optilab.api.session import SharedProjectSession, build_assembly_from_dicts
from optilab.sim.gaussian import propagate_gaussian_workbench
from optilab.sim.tolerance import analyze_workbench_tolerance
from optilab.twin.bench_twin import compile_bench_wavefront


def _node(node_id, kind, x, y=0.0, *, rz=0.0, params=None):
    return {"id": node_id, "kind": kind, "pose": {"x": x, "y": y, "z": 100.0, "rz": rz}, "params": params or {}}


def _compile(assembly):
    return compile_bench_wavefront(assembly, nx=48, dx_um=90.0, device="cpu")


def test_polarizer_malus_law_and_quarter_wave_plate_handedness():
    laser = _node("source", "laser", 0, params={"polarization_angle_deg": 45.0})
    detector = _node("detector", "camera", 90)
    baseline = _compile(build_assembly_from_dicts([laser, detector], []))
    power = float(baseline.forward().sum())
    for axis, fraction in [(15.0, 0.75), (135.0, 0.0)]:
        analyzer = _node("analyzer", "polarizer", 40, params={"axis_angle_deg": axis})
        filtered = _compile(build_assembly_from_dicts([laser, analyzer, detector], []))
        assert float(filtered.forward().sum()) / power == pytest.approx(fraction, abs=1e-6)

    retarder = _node("retarder", "quarter_wave_plate", 40)
    circular = _compile(build_assembly_from_dicts([laser, retarder, detector], []))
    stokes = circular.detector_stokes(circular.forward_field())
    assert stokes["s0"] == pytest.approx(power, rel=1e-6)
    for key, value in {"s1": 0.0, "s2": 0.0, "s3": 1.0}.items():
        assert stokes[key] / stokes["s0"] == pytest.approx(value, abs=1e-6)

    # A tilted plate must not redirect the chief ray along its port normal.
    tilted = _node("retarder", "quarter_wave_plate", 40, rz=math.pi / 6)
    trace = build_assembly_from_dicts([laser, tilted, detector], []).trace_optical_axis()
    assert trace[-1].to_node_id == detector["id"]
    assert trace[-1].direction == pytest.approx([1.0, 0.0, 0.0])


def test_selective_slm_changes_relative_phase_and_is_differentiable():
    assembly = build_assembly_from_dicts([
        _node("source", "laser", 0, params={"polarization_angle_deg": 45.0}),
        _node("modulator", "slm", 25, params={"polarization_selective": 1.0, "fill_factor": 1.0, "crosstalk_sigma_px": 0.0}),
        _node("detector", "camera", 50),
    ], [])
    compiled = _compile(assembly)

    def field_for(phase):
        return compiled.forward_field(slm_phase_overrides={"modulator": phase.expand(48, 48)})

    zero = compiled.detector_stokes(field_for(torch.tensor(0.0, dtype=compiled.grid.dtype)))
    half = compiled.detector_stokes(field_for(torch.tensor(math.pi, dtype=compiled.grid.dtype)))
    assert half["s0"] == pytest.approx(zero["s0"], rel=1e-6)
    assert zero["s2"] / zero["s0"] == pytest.approx(1.0, abs=1e-6)
    assert half["s2"] / half["s0"] == pytest.approx(-1.0, abs=1e-6)

    phase = torch.tensor(0.6, dtype=compiled.grid.dtype, requires_grad=True)
    u = field_for(phase)
    correlation = (u[0].conj() * u[1]).real.sum()
    correlation.backward()
    assert abs(phase.grad.item()) > 0.1


def test_split_branches_interfere_only_in_shared_polarization():
    def arm_total(r_params, offset):
        bench = build_assembly_from_dicts([
            _node("source", "laser", 0, params={"polarization_angle_deg": 45.0}),
            _node("split", "beamsplitter", 60, rz=-math.pi / 4),
            _node("mirror_t", "mirror", 110, rz=math.pi, params={"reflectance_p": 0.0}),
            _node("mirror_r", "mirror", 60, 50, rz=-math.pi / 2, params=r_params),
            _node("detector", "camera", 60, -50, rz=math.pi / 2),
        ], [])
        compiled = compile_bench_wavefront(
            bench, error_specs={"mirror_t": {"dz_mm": offset}}, nx=48, dx_um=90.0, device="cpu",
        )
        return float(compiled.forward().sum())

    quarter_wave_mm = 632.8e-6 / 4
    orthogonal_dark = arm_total({"reflectance_s": 0.0}, 0.0)
    orthogonal_shifted = arm_total({"reflectance_s": 0.0}, quarter_wave_mm)
    assert orthogonal_dark > 0.05
    assert orthogonal_shifted == pytest.approx(orthogonal_dark, rel=0.02)
    shared = [arm_total({"reflectance_p": 0.0}, offset) for offset in (0.0, quarter_wave_mm)]
    assert min(shared) < 0.1 * max(shared)


def test_named_lenses_are_optically_equivalent_in_all_engines():
    def assembly(kinds):
        return build_assembly_from_dicts([
            _node("source", "laser", 0, params={"waist_radius_mm": 0.35}),
            _node("coll", kinds[0], 25, params={"focal_length_mm": 25.0}),
            _node("collect", kinds[1], 50, params={"focal_length_mm": 55.0}),
            _node("detector", "camera", 100),
        ], [])

    named = assembly(("collimator", "collector"))
    ordinary = assembly(("lens", "lens"))
    assert propagate_gaussian_workbench(named).final_state.qx == pytest.approx(propagate_gaussian_workbench(ordinary).final_state.qx)
    assert torch.allclose(_compile(named).forward(), _compile(ordinary).forward(), rtol=1e-8, atol=1e-12)
    entries = []
    for bench in (named, ordinary):
        result = analyze_workbench_tolerance(bench, error_specs={"coll": {"focal_rel_std": 0.03}}, num_trials=20)
        entry = next(e for e in result["tornado_ranking"] if e["node_id"] == "coll")
        entries.append(entry)
    assert entries[0]["focal_rel_std"] == 0.03
    assert entries[0]["spot_size_change_rss_mm"] > 0.0
    assert entries[0]["spot_size_change_rss_mm"] == entries[1]["spot_size_change_rss_mm"]


def test_session_reports_diffraction_stokes_and_persists_optic_params(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "session", SharedProjectSession(storage_dir=tmp_path))
    monkeypatch.setattr(server, "ws_hub", server.WebSocketHub())
    with TestClient(server.app) as client:
        create = client.post("/api/v1/projects/new", json={"name": "Jones bench", "template": "empty"})
        create.raise_for_status()
        saved = client.put("/api/v1/session/project", json={"name": "Jones bench", "constraints": [], "nodes": [
            _node("source", "laser", 0, params={"waist_radius_mm": 0.25, "polarization_angle_deg": 45.0}),
            _node("retarder", "quarter_wave_plate", 30, params={"retardance_deg": 90.0}),
            _node("detector", "camera", 60),
        ]})
        saved.raise_for_status()
        project_id = saved.json()["project_id"]
        diff = client.get("/api/v1/session/camera-sim", params={"physics_engine": "diffraction", "grid_size": 64, "include_overview": True})
        diff.raise_for_status()
        sim = diff.json()
        assert sim["image_adu"] and sim["overview_adu"]
        assert sim["stokes"]["s3"] / sim["stokes"]["s0"] == pytest.approx(1.0, abs=1e-5)
        gaussian = client.get("/api/v1/session/camera-sim", params={"physics_engine": "gaussian", "grid_size": 64})
        gaussian.raise_for_status()
        assert "stokes" not in gaussian.json()
        patch = client.patch("/api/v1/session/nodes/retarder", json={"params": {"retardance_deg": 60.0}})
        patch.raise_for_status()
        opened = client.post(f"/api/v1/projects/{project_id}/open")
        opened.raise_for_status()
        retarder = next(node for node in opened.json()["project"]["nodes"] if node["id"] == "retarder")
        assert retarder["kind"] == "quarter_wave_plate" and retarder["params"]["retardance_deg"] == 60.0
        micron = client.patch("/api/v1/session/nodes/source", json={"params": {"waist_radius_mm": 0.0024}})
        micron.raise_for_status()
        assert micron.json()["gaussian_result"]["samples"][0]["wx_mm"] == pytest.approx(0.0024)
        assert client.patch("/api/v1/session/nodes/source", json={"params": {"waist_radius_mm": 0.00001}}).status_code == 400

        tools = client.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()
        add = next(tool for tool in tools["result"]["tools"] if tool["name"] == "add_component")
        assert "collimator" in add["inputSchema"]["properties"]["kind"]["enum"]
        created = client.post("/api/v1/mcp", json={
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "add_component", "arguments": _node("collimator1", "collimator", 40, 100)},
        }).json()
        snapshot = json.loads(created["result"]["content"][0]["text"])
        collimator = next(node for node in snapshot["project"]["nodes"] if node["id"] == "collimator1")
        assert collimator["params"]["focal_length_mm"] == 18.0
