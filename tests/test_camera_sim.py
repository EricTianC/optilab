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


def test_full_sensor_and_custom_fov_modes() -> None:
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=100.0, pose=Pose6D(150.0, 0.0, 100.0)))
    cam = make_camera("cam1", pose=Pose6D(350.0, 0.0, 100.0))
    cam.params.update({"sensor_width_mm": 12.0, "sensor_height_mm": 6.0, "pixel_pitch_um": 3.45})
    asm.add_node(cam)
    asm.add_constraint(TablePlaneConstraint("lens1", height_mm=100.0))
    asm.add_constraint(TablePlaneConstraint("cam1", height_mm=100.0))
    asm.add_constraint(CoaxialConstraint("laser1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "lens1", "in", distance_mm=150.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=200.0))
    asm.solve_constraints()

    # Full-sensor mode spans 12 x 6 mm with 2:1 aspect grid (96 x 48) and preserves off-center tight spot peak
    res_full = simulate_camera_capture(
        asm,
        error_specs={"lens1": {"dx_mm": 1.2, "dy_mm": -0.6}},
        grid_size=96,
        view_mode="full_sensor",
    )
    assert res_full["view_mode"] == "full_sensor"
    assert res_full["sensor"]["sensor_width_mm"] == 12.0
    assert res_full["sensor"]["sensor_height_mm"] == 6.0
    assert res_full["sensor"]["grid_nx"] == 96
    assert res_full["sensor"]["grid_ny"] == 48
    assert len(res_full["image_adu"]) == 48
    assert len(res_full["image_adu"][0]) == 96
    assert res_full["measured"]["peak_adu"] > 500
    assert res_full["truth"]["off_sensor"] is False

    # Custom-FOV mode enforces exact requested FOV width
    res_fov = simulate_camera_capture(asm, grid_size=80, view_mode="custom_fov", custom_fov_mm=2.5)
    assert res_fov["view_mode"] == "custom_fov"
    assert abs(res_fov["sensor"]["fov_x_mm"] - 2.5) < 1e-3

    # Off-sensor tilt marks off_sensor=True and drops camera signal
    res_off = simulate_camera_capture(
        asm,
        error_specs={"lens1": {"dx_mm": 8.5}},
        grid_size=64,
        view_mode="full_sensor",
    )
    assert res_off["truth"]["off_sensor"] is True

    # REST endpoint supports view_mode & custom_fov_mm
    session.replace_project(make_default_project(), record_history=False, action_label="test_full_sensor")
    r_full = client.get("/api/v1/session/camera-sim?view_mode=full_sensor&grid_size=96")
    assert r_full.status_code == 200
    assert r_full.json()["view_mode"] == "full_sensor"
    assert r_full.json()["sensor"]["grid_nx"] == 96

    # pixel_1to1 mode enforces exact 1:1 native pixel pitch regardless of sensor size
    res_1to1 = simulate_camera_capture(asm, grid_size=64, view_mode="pixel_1to1")
    assert res_1to1["view_mode"] == "pixel_1to1"
    assert res_1to1["sensor"]["is_native_pixel_grid"] is True
    assert abs(res_1to1["sensor"]["cell_pitch_um"] - 3.45) < 1e-3
    assert abs(res_1to1["sensor"]["fov_x_mm"] - 64 * 0.00345) < 1e-4

    # Small sensor (0.5 mm / 10 um = 50 px) in full_sensor clamps to native 50x50 rather than expanding FOV
    cam.params.update({"sensor_width_mm": 0.5, "sensor_height_mm": 0.5, "pixel_pitch_um": 10.0})
    res_small = simulate_camera_capture(asm, grid_size=128, view_mode="full_sensor")
    assert res_small["sensor"]["grid_nx"] == 50
    assert res_small["sensor"]["grid_ny"] == 50
    assert res_small["sensor"]["is_native_pixel_grid"] is True
    assert abs(res_small["sensor"]["fov_x_mm"] - 0.5) < 1e-4


def test_woi_downsample_and_4608x3456_equal_pixel_binary_endpoints() -> None:
    import gzip
    import time
    import numpy as np

    session.replace_project(make_default_project(), record_history=False, action_label="test_woi_reset")
    # Configure MindVision-scale 16MP sensor (4608x3456, 1.34 um pitch -> 6.1747 x 4.6310 mm)
    resp_patch = client.patch(
        "/api/v1/session/nodes/cam1",
        json={
            "params": {
                "sensor_res_x": 4608.0,
                "sensor_res_y": 3456.0,
                "pixel_pitch_um": 1.34,
                "sensor_width_mm": 6.17472,
                "sensor_height_mm": 4.63104,
                "bit_depth": 8.0,
            }
        },
    )
    assert resp_patch.status_code == 200

    # Tier 1: Overview + downsampled WOI (stride=48 -> 96x72)
    r_ov = client.get("/api/v1/session/camera-sim?view_mode=woi&downsample=48&include_overview=true")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["has_beam"] is True
    assert ov["is_large_frame"] is False
    assert ov["sensor"]["grid_nx"] == 96
    assert ov["sensor"]["grid_ny"] == 72
    assert ov["overview_adu"] is not None
    assert len(ov["overview_adu"]) == 72
    assert len(ov["overview_adu"][0]) == 96
    assert ov["image_adu"] is not None

    # Tier 2A: Cropped 1:1 native pixel WOI (downsample=1, 64x64 around center)
    half_mm = 32 * 1.34e-3
    r_crop = client.get(
        f"/api/v1/session/camera-sim?view_mode=woi&downsample=1"
        f"&woi_x0_mm={-half_mm}&woi_y0_mm={-half_mm}&woi_x1_mm={half_mm}&woi_y1_mm={half_mm}"
    )
    assert r_crop.status_code == 200
    crop = r_crop.json()
    assert crop["sensor"]["is_native_pixel_grid"] is True
    assert crop["sensor"]["grid_nx"] == 64
    assert crop["sensor"]["grid_ny"] == 64
    assert crop["is_large_frame"] is False
    assert crop["image_adu"] is not None
    assert crop["raw_url"] is not None
    assert crop["png_url"] is not None

    # Tier 2B: Full 4608x3456 1:1 equal-pixel frame (15.9 MP) -> binary gzip + PNG
    t0 = time.perf_counter()
    r_full = client.get("/api/v1/session/camera-sim?view_mode=woi&downsample=1&include_overview=true")
    elapsed = time.perf_counter() - t0
    assert r_full.status_code == 200
    full = r_full.json()
    assert full["has_beam"] is True
    assert full["sensor"]["grid_nx"] == 4608
    assert full["sensor"]["grid_ny"] == 3456
    assert full["sensor"]["is_native_pixel_grid"] is True
    assert full["is_large_frame"] is True
    assert full["image_adu"] is None
    assert full["overview_adu"] is not None
    assert full["raw_url"] is not None
    assert full["png_url"] is not None
    assert elapsed < 4.0, f"16MP simulation took too long: {elapsed:.2f}s"

    # Fetch raw uint16 buffer (TestClient transparently decodes gzip if Accept-Encoding includes gzip,
    # so verify exact byte length = 4608 * 3456 * 2 and valid uint16 header)
    r_raw = client.get(full["raw_url"])
    assert r_raw.status_code == 200
    raw_bytes = r_raw.content
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    assert len(raw_bytes) == 4608 * 3456 * 2
    arr = np.frombuffer(raw_bytes, dtype="<u2").reshape(3456, 4608)
    assert int(arr.max()) > 0
    assert int(arr.max()) <= 255

    # Fetch 1:1 grayscale PNG
    r_png = client.get(full["png_url"])
    assert r_png.status_code == 200
    assert r_png.headers["content-type"].startswith("image/png")
    assert r_png.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Restore default project
    session.replace_project(make_default_project(), record_history=False, action_label="test_woi_cleanup")


def test_laser_power_mw_propagation_and_camera_scaling() -> None:
    session.replace_project(make_default_project(), record_history=False, action_label="test_power_reset")
    snap0 = client.get("/api/v1/session").json()
    laser0 = next(n for n in snap0["project"]["nodes"] if n["id"] == "laser1")
    assert laser0["params"]["power_mw"] == 10.0
    assert snap0["gaussian_result"]["source_power_mw"] == 10.0
    cam_rep0 = next(r for r in snap0["gaussian_result"]["component_reports"] if r["node_id"] == "cam1")
    assert abs(cam_rep0["after"]["power_mw"] - 10.0 * cam_rep0["after"]["power_transmission"]) < 1e-3

    # Reject non-positive power_mw
    r_zero = client.patch("/api/v1/session/nodes/laser1", json={"params": {"power_mw": 0.0}})
    assert r_zero.status_code == 400

    # Increase laser power to 50 mW -> camera saturates proportionally and reports 50 mW incident power
    r_high = client.patch("/api/v1/session/nodes/laser1", json={"params": {"power_mw": 50.0}})
    assert r_high.status_code == 200
    cam_high = r_high.json()["camera_preview"]
    assert cam_high["truth"]["incident_power_mw"] == 50.0
    assert cam_high["measured"]["is_saturated"] is True

    # Drop laser power to 2 mW -> unsaturated and lower peak ADU
    r_low = client.patch("/api/v1/session/nodes/laser1", json={"params": {"power_mw": 2.0}})
    assert r_low.status_code == 200
    cam_low = r_low.json()["camera_preview"]
    assert cam_low["truth"]["incident_power_mw"] == 2.0
    assert cam_low["measured"]["is_saturated"] is False
    assert cam_low["measured"]["peak_adu"] < snap0["camera_preview"]["measured"]["peak_adu"]

    session.replace_project(make_default_project(), record_history=False, action_label="test_power_cleanup")


def test_camera_radiometry_exposure_nd_qe_and_measured_power() -> None:
    asm = OpticalBenchAssembly()
    asm.add_node(make_laser_source("laser1", pose=Pose6D(0.0, 0.0, 100.0), fixed=True, power_mw=10.0))
    asm.add_node(make_thin_lens("lens1", focal_length_mm=100.0, pose=Pose6D(150.0, 0.0, 100.0)))
    cam = make_camera("cam1", pose=Pose6D(350.0, 0.0, 100.0))
    asm.add_node(cam)
    asm.add_constraint(TablePlaneConstraint("lens1", height_mm=100.0))
    asm.add_constraint(TablePlaneConstraint("cam1", height_mm=100.0))
    asm.add_constraint(CoaxialConstraint("laser1", "out", "lens1", "in"))
    asm.add_constraint(AxialDistanceConstraint("laser1", "out", "lens1", "in", distance_mm=150.0))
    asm.add_constraint(CoaxialConstraint("lens1", "out", "cam1", "in"))
    asm.add_constraint(AxialDistanceConstraint("lens1", "out", "cam1", "in", distance_mm=200.0))
    asm.solve_constraints()

    res_base = simulate_camera_capture(asm, grid_size=64, seed=42)
    assert abs(res_base["measured"]["measured_power_mw"] - 10.0) < 0.8

    # Halving exposure_ms halves peak ADU while calibrated measured_power_mw still recovers ~10 mW
    cam.params["exposure_ms"] = 0.06
    res_half = simulate_camera_capture(asm, grid_size=64, seed=42)
    assert abs(res_half["measured"]["peak_adu"] * 2.0 - res_base["measured"]["peak_adu"]) < 80
    assert abs(res_half["measured"]["measured_power_mw"] - 10.0) < 0.8

    # Increasing ND filter by +1.0 OD attenuates signal by 10x
    cam.params["exposure_ms"] = 0.12
    cam.params["nd_od"] = 5.0
    res_od5 = simulate_camera_capture(asm, grid_size=64, seed=42)
    assert abs(res_od5["measured"]["peak_adu"] * 10.0 - res_base["measured"]["peak_adu"]) < 150
    assert abs(res_od5["measured"]["measured_power_mw"] - 10.0) < 1.2
