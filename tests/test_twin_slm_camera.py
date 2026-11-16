"""Tests for unified Tier-3 differentiable optical bench twin, WavefrontOperator DAG & SLM+Camera optimization."""

from __future__ import annotations

import math
from fastapi.testclient import TestClient
import torch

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
    make_slm,
    make_thin_lens,
)
from optilab.core.se3 import Pose6D
from optilab.devices.slm import make_phase_layer
from optilab.sim.camera_sim import simulate_camera_capture
from optilab.sim.diffraction import (
    CustomWavefrontOp,
    compute_autograd_jacobian,
    compute_intensity_metrics,
)
from optilab.twin.bench_twin import (
    compile_bench_wavefront,
    infer_alignment_errors_from_camera,
    optimize_slm_to_target,
)

client = TestClient(app)


def _make_slm_bench() -> OpticalBenchAssembly:
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True, wavelength_nm=632.8, waist_radius_mm=0.60))
    asm.add_node(make_slm("slm1", pose=Pose6D(50.0, 0.0, 100.0), pixel_pitch_um=25.0))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=200.0, pose=Pose6D(70.0, 0.0, 100.0)))
    asm.add_node(make_camera("cam1", pose=Pose6D(270.0, 0.0, 100.0)))
    for nid in ["slm1", "lens1", "cam1"]:
        asm.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))
    asm.add_constraint(CoaxialConstraint("laser1", "out", "slm1", "in"))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "slm1", "in", distance_mm=50.0))
    asm.add_constraint(CoaxialConstraint("slm1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("slm1", "out", "lens1", "in", distance_mm=20.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=200.0))
    asm.solve_constraints()
    return asm


def test_tier3_autograd_jacobian_and_folded_dag() -> None:
    # Build folded Laser -> Mirror -> SLM -> Lens -> Camera bench and compile to Tier-3 PyTorch DAG
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True, waist_radius_mm=0.60))
    asm.add_node(make_mirror("m1", pose=Pose6D(40.0, 0.0, 100.0, rz=-math.pi / 4.0)))
    asm.add_node(make_slm("slm1", pose=Pose6D(40.0, 30.0, 100.0, rz=math.pi / 2.0), pixel_pitch_um=25.0))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=200.0, pose=Pose6D(40.0, 50.0, 100.0, rz=math.pi / 2.0)))
    asm.add_node(make_camera("cam1", pose=Pose6D(40.0, 250.0, 100.0, rz=math.pi / 2.0)))
    asm.add_constraint(MirrorReflectionConstraint("laser1", "out", "m1", "normal", "slm1", "in", bend_angle_deg=90.0))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "m1", "normal", distance_mm=40.0))
    asm.add_constraint(AxialDistanceConstraint("m1", "normal", "slm1", "in", distance_mm=30.0))
    asm.add_constraint(CoaxialConstraint("slm1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("slm1", "out", "lens1", "in", distance_mm=20.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=200.0))
    asm.solve_constraints()

    compiled = compile_bench_wavefront(asm, nx=96, dx_um=25.0, device="auto")
    ideal_peak = float(torch.max(compiled.ideal_reference_intensity()).item())

    def metrics_fn(p: torch.Tensor) -> torch.Tensor:
        intensity = compiled.forward(
            perturbation_overrides={"lens1": {"dx_mm": p[0], "dy_mm": p[1], "dz_mm": p[2]}}
        )
        return compute_intensity_metrics(intensity, compiled.grid, ideal_peak=ideal_peak)

    jac = compute_autograd_jacobian(
        metrics_fn,
        torch.zeros(3, dtype=compiled.grid.dtype, device=compiled.grid.device),
        metric_names=["cx", "cy", "w", "strehl"],
    )
    assert jac["matrix"].shape == (4, 3)
    assert abs(jac["cx"][0]) > 0.5
    assert abs(jac["cy"][1]) > 0.5


def test_tier3_custom_wavefront_operator_and_vortex_diffraction() -> None:
    asm = _make_slm_bench()
    # Vortex charge=1 phase layer on SLM -> Tier-3 diffraction produces donut ring with dark center!
    asm.nodes["cam1"].params["nd_od"] = 5.0
    asm.nodes["slm1"].meta["phase_layers"] = [make_phase_layer("vortex", {"charge": 1, "center_x_mm": 0.0, "center_y_mm": 0.0})]
    res_vortex = simulate_camera_capture(
        asm,
        grid_size=64,
        view_mode="custom_fov",
        custom_fov_mm=0.8,
        physics_engine="diffraction",
    )
    assert res_vortex["physics_engine"] == "diffraction"
    img = res_vortex["image_adu"]
    mid = len(img) // 2
    center_val = img[mid][mid]
    ring_max = max(max(row) for row in img)
    assert ring_max > 300
    assert center_val < 0.25 * ring_max  # Dark vortex singularity at center!

    # Arbitrary abstract WavefrontOperator (frequency-domain low-pass + callable phase)
    compiled = compile_bench_wavefront(asm, nx=64, dx_um=30.0, device="auto")
    g = compiled.grid
    lp_filter = ((g.FX ** 2 + g.FY ** 2) <= 25.0).to(g.complex_dtype)
    custom_op = CustomWavefrontOp(freq_filter=lp_filter, name="fourier_lowpass")
    out_int = compiled.forward(custom_ops={"slm1": custom_op})
    assert out_int.shape == (64, 64)
    assert torch.isfinite(out_int).all()


def test_tier3_slm_compensation_calibration_and_session_endpoint() -> None:
    asm = _make_slm_bench()
    err_specs = {
        "lens1": {
            "dx_mm": 0.35,
            "dy_mm": -0.25,
            "dz_mm": 4.0,
            "zernike_oblique_astig_rad": 0.9,
            "zernike_defocus_rad": 1.2,
            "zernike_vertical_astig_rad": -0.6,
        }
    }
    compiled = compile_bench_wavefront(asm, error_specs=err_specs, nx=96, dx_um=25.0, device="auto")
    res = optimize_slm_to_target(compiled, slm_node_id="slm1", steps=70, lr=0.35)
    assert res.initial_strehl < 0.45
    assert res.final_strehl > 0.80
    assert res.target_pcc > 0.92

    # Phase diversity error inference on clean compiled bench
    clean = compile_bench_wavefront(asm, error_specs=None, nx=96, dx_um=25.0, device=compiled.grid.device)
    g = clean.grid
    probes = [
        torch.full((96, 96), math.pi, dtype=g.dtype, device=g.device),
        math.pi + 1.4 * ((g.X ** 2 + g.Y ** 2) / (1.0 ** 2)),
        math.pi - 1.4 * ((g.X ** 2 + g.Y ** 2) / (1.0 ** 2)),
        math.pi + 1.1 * ((g.X ** 2 - g.Y ** 2) / (1.0 ** 2)),
    ]
    true_dx, true_dy, true_dz = 0.25, -0.18, 2.0
    with torch.no_grad():
        meas = [
            clean.forward(
                slm_phase_overrides={"slm1": p},
                perturbation_overrides={"lens1": {"dx_mm": true_dx, "dy_mm": true_dy, "dz_mm": true_dz}},
            )
            for p in probes
        ]
    est = infer_alignment_errors_from_camera(clean, "lens1", probes, meas, steps=70, lr=0.03)
    assert abs(est["decenter_x_mm"] - true_dx) < 0.03
    assert abs(est["decenter_y_mm"] - true_dy) < 0.03

    # Session REST endpoint: optimize bench SLM and write back to session
    session.replace_project(make_default_project(), record_history=False, action_label="test_tier3_reset")
    # Rewire laser1 -> slm1 -> lens1 -> cam1 via PUT /api/v1/session/project
    put_resp = client.put(
        "/api/v1/session/project",
        json={
            "name": "Tier3 Bench Test",
            "nodes": [
                {"id": "laser1", "kind": "laser", "pose": {"x": 0.0, "y": 0.0, "z": 100.0}, "fixed": True, "params": {"wavelength_nm": 632.8, "waist_radius_mm": 0.6}},
                {"id": "slm1", "kind": "slm", "pose": {"x": 50.0, "y": 0.0, "z": 100.0}, "params": {"pixel_pitch_um": 25.0}},
                {"id": "lens1", "kind": "lens", "pose": {"x": 70.0, "y": 0.0, "z": 100.0}, "params": {"focal_length_mm": 200.0}, "error_spec": {"dx_mm": 0.3, "dy_mm": -0.2}},
                {"id": "cam1", "kind": "camera", "pose": {"x": 270.0, "y": 0.0, "z": 100.0}, "params": {"aperture_radius_mm": 5.0}},
            ],
            "constraints": [
                {"type": "table_plane", "node_id": "slm1", "height_mm": 100.0},
                {"type": "table_plane", "node_id": "lens1", "height_mm": 100.0},
                {"type": "table_plane", "node_id": "cam1", "height_mm": 100.0},
                {"type": "coaxial", "node_a": "laser1", "port_a": "out", "node_b": "slm1", "port_b": "in"},
                {"type": "axial_distance", "node_a": "laser1", "port_a": "out", "node_b": "slm1", "port_b": "in", "distance_mm": 50.0},
                {"type": "coaxial", "node_a": "slm1", "port_a": "out", "node_b": "lens1", "port_b": "in"},
                {"type": "axial_distance", "node_a": "slm1", "port_a": "out", "node_b": "lens1", "port_b": "in", "distance_mm": 20.0},
                {"type": "coaxial", "node_a": "lens1", "port_a": "out", "node_b": "cam1", "port_b": "in"},
                {"type": "axial_distance", "node_a": "lens1", "port_a": "out", "node_b": "cam1", "port_b": "in", "distance_mm": 200.0},
            ],
            "record_history": False,
        },
    )
    assert put_resp.status_code == 200
    cam_diff = client.get("/api/v1/session/camera-sim?physics_engine=diffraction&view_mode=custom_fov&custom_fov_mm=0.8&grid_size=64")
    assert cam_diff.status_code == 200
    assert cam_diff.json()["physics_engine"] == "diffraction"
    assert cam_diff.json()["measured"]["peak_adu"] > 0


def test_scaled_frft_high_na_beam_expander_and_wavefront_probe() -> None:
    from optilab.cad.constraints import make_aperture

    # Build a 10x-expander + focusing bench (10mm -> 100mm -> 100mm focus) that exceeds uniform BL-ASM Nyquist
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True, wavelength_nm=632.8, waist_radius_mm=0.60))
    asm.add_node(make_thin_lens("l1", focal_length_mm=10.0, aperture_radius_mm=12.7, pose=Pose6D(150.0, 0.0, 100.0)))
    asm.add_node(make_thin_lens("l2", focal_length_mm=100.0, aperture_radius_mm=28.0, pose=Pose6D(260.0, 0.0, 100.0)))
    asm.add_node(make_aperture("ap1", aperture_radius_mm=20.0, pose=Pose6D(330.0, 0.0, 100.0)))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=100.0, aperture_radius_mm=28.0, pose=Pose6D(400.0, 0.0, 100.0)))
    asm.add_node(make_camera("cam1", sensor_radius_mm=10.0, pixel_pitch_um=1.54, pose=Pose6D(500.0, 0.0, 100.0)))
    for nid in ["l1", "l2", "ap1", "lens1", "cam1"]:
        asm.add_constraint(TablePlaneConstraint(nid, height_mm=100.0))
    asm.add_constraint(CoaxialConstraint("laser1", "out", "l1", "in"))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "l1", "in", distance_mm=150.0))
    asm.add_constraint(CoaxialConstraint("l1", "out", "l2", "in"))
    asm.add_constraint(AxialDistanceConstraint("l1", "out", "l2", "in", distance_mm=110.0))
    asm.add_constraint(CoaxialConstraint("l2", "out", "ap1", "in"))
    asm.add_constraint(AxialDistanceConstraint("l2", "out", "ap1", "in", distance_mm=70.0))
    asm.add_constraint(CoaxialConstraint("ap1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("ap1", "out", "lens1", "in", distance_mm=70.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=100.0))
    asm.solve_constraints()

    compiled = compile_bench_wavefront(asm, nx=128, device="auto")
    assert compiled.propagation_mode == "scaled_frft"
    assert compiled.sampling_warnings == []

    # Full-sensor 20x20 mm Tier-3 diffraction preserves micron focus without vanishing
    res_full = simulate_camera_capture(asm, grid_size=96, view_mode="full_sensor", physics_engine="diffraction")
    assert res_full["physics_engine"] == "diffraction"
    assert res_full["warnings"] == []
    assert res_full["measured"]["peak_adu"] > 500

    # Intermediate wavefront probe on ap1 (where beam radius is ~6 mm)
    res_probe = simulate_camera_capture(
        asm, grid_size=64, view_mode="full_sensor", physics_engine="diffraction", target_node_id="ap1"
    )
    assert res_probe["target_node_id"] == "ap1"
    assert res_probe["is_camera"] is False
    assert res_probe["truth"]["wx_mm"] > 4.0


def test_beamsplitter_michelson_coherent_interference() -> None:
    from optilab.cad.constraints import make_beamsplitter

    # Construct Michelson interferometer: laser -> bs1 -> (m_t @ +x, m_r @ +y) -> cam1 @ -y
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True, wavelength_nm=632.8, waist_radius_mm=0.80))
    asm.add_node(make_beamsplitter("bs1", split_ratio=0.5, pose=Pose6D(60.0, 0.0, 100.0, rz=-math.pi / 4.0)))
    asm.add_node(make_mirror("m_t", pose=Pose6D(110.0, 0.0, 100.0, rz=math.pi)))  # normal faces -x
    asm.add_node(make_mirror("m_r", pose=Pose6D(60.0, 50.0, 100.0, rz=-math.pi / 2.0)))  # normal faces -y
    asm.add_node(make_camera("cam1", sensor_radius_mm=5.0, pose=Pose6D(60.0, -50.0, 100.0, rz=math.pi / 2.0)))  # in faces +y

    # Equal arms (50 mm + 50 mm): constructive interference
    res_const = simulate_camera_capture(
        asm, grid_size=64, view_mode="custom_fov", custom_fov_mm=3.0, physics_engine="diffraction"
    )
    # Shift m_t by lambda / 4 = 0.0001582 mm -> round-trip lambda / 2 -> destructive interference!
    res_dest = simulate_camera_capture(
        asm,
        error_specs={"m_t": {"dz_mm": 0.6328e-3 / 4.0}},
        grid_size=64,
        view_mode="custom_fov",
        custom_fov_mm=3.0,
        physics_engine="diffraction",
    )
    assert res_const["measured"]["peak_adu"] > 1000
    assert res_dest["measured"]["peak_adu"] < 0.08 * res_const["measured"]["peak_adu"]
