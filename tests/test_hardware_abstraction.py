"""Tests for the cross-platform Device Abstraction Layer (SLM/Camera adapters, BMP, setup.npz, auto-expose, worker)."""

from __future__ import annotations

import base64
import math
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

import optilab.api.server as server
from optilab.api.session import SharedProjectSession
from optilab.devices import (
    CallableCameraAdapter,
    CallableSLMAdapter,
    CameraSLMCalibration,
    HardwareStreamWorker,
    InMemoryMockCameraAdapter,
    InMemoryMockSLMAdapter,
    SaturationError,
    SlmsuiteCameraAdapter,
    SlmsuiteSLMAdapter,
    decode_grayscale_bmp,
    encode_grayscale_bmp,
)


@pytest.fixture
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(server, "session", SharedProjectSession(storage_dir=tmp_path))
    monkeypatch.setattr(server, "ws_hub", server.WebSocketHub())
    with TestClient(server.app) as test_client:
        yield test_client


def test_bmp_codec_and_slm_base_correction_preservation(tmp_path: Path) -> None:
    # 1. Encode & decode an 8-bit grayscale BMP with non-multiple-of-4 width (e.g. 66x40)
    yy, xx = np.indices((40, 66), dtype=np.int32)
    pattern = ((xx * 3 + yy * 5) % 256).astype(np.uint8)
    bmp_bytes = encode_grayscale_bmp(pattern, bit_depth=8)
    bmp_file = tmp_path / "CAL_TEST_780nm.bmp"
    bmp_file.write_bytes(bmp_bytes)

    decoded = decode_grayscale_bmp(bmp_file)
    assert decoded.shape == (40, 66)
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, pattern)

    # 2. Load vendor correction BMP into InMemoryMockSLMAdapter with custom v_2pi=200
    slm = InMemoryMockSLMAdapter(resolution=(66, 40), pixel_pitch_um=(12.5, 12.5), v_2pi=200)
    slm.open()
    corr_rad = slm.load_vendor_correction_bmp(bmp_file, v_2pi=200)
    assert corr_rad.shape == (40, 66)
    assert slm.get_info().has_base_correction is True
    assert slm.get_info().base_correction_label == "CAL_TEST_780nm.bmp"

    # Zero user phase should output the quantized base correction
    state0 = slm.set_phase_rad(np.zeros((40, 66), dtype=np.float64), settle=False, slot=1, verify_readback=True)
    assert state0.readback_verified is True
    disp0 = slm.readback_display()
    assert disp0 is not None
    expected0 = np.clip(np.round(( np.mod(corr_rad, 2.0 * math.pi) / (2.0 * math.pi) ) * 200.0), 0, 255).astype(np.uint8)
    assert np.array_equal(disp0, expected0)

    # Adding pi user phase shifts the wrapped phase while preserving base correction
    state_pi = slm.set_phase_rad(np.full((40, 66), math.pi), settle=False, slot=2, verify_readback=True)
    assert state_pi.readback_verified is True
    disp_pi = slm.readback_display()
    assert disp_pi is not None and not np.array_equal(disp_pi, disp0)

    # Switching back to slot 1 restores disp0
    slm.select_slot(1, settle=False)
    assert np.array_equal(slm.readback_display(), disp0)
    slm.close()


def test_setup_npz_calibration_roundtrip_and_fourier_mapping(tmp_path: Path) -> None:
    M = np.array([[-68319.0, -204.3], [1491.5, -67697.4]], dtype=np.float64)
    b = np.array([2862.4, 1862.4], dtype=np.float64)
    corr = np.linspace(-6.0, 0.0, 64 * 80, dtype=np.float32).reshape(64, 80)

    cal = CameraSLMCalibration(
        slm_shape=(64, 80),
        camera_shape=(200, 300),
        slm_pitch_um=(12.5, 12.5),
        camera_pitch_um=(1.34, 1.34),
        wavelength_nm=780.0,
        focal_length_mm=100.0,
        beam_radius_mm=1.862,
        beam_center_mm=(3.387, -3.506),
        focus_coefficient=-12.0,
        fourier_M=M,
        fourier_b=b,
        mapping_residual_px=0.119,
        signal_roi_px=(20, 30, 120, 100),
        phase_correction_rad=corr,
        analog_gain=12.0,
        digital_gain=(100.0, 100.0, 100.0),
        gamma=100.0,
        exposure_ms=0.01733,
    )
    npz_path = tmp_path / "setup.npz"
    cal.save_npz(npz_path)

    loaded = CameraSLMCalibration.load_npz(npz_path)
    assert loaded.slm_shape == (64, 80)
    assert loaded.camera_shape == (200, 300)
    assert loaded.wavelength_nm == pytest.approx(780.0)
    assert loaded.focal_length_mm == pytest.approx(100.0)
    assert loaded.beam_radius_mm == pytest.approx(1.862)
    assert loaded.exposure_ms == pytest.approx(0.01733)
    assert loaded.signal_roi_px == (20, 30, 120, 100)
    assert loaded.phase_correction_rad is not None
    assert np.allclose(loaded.phase_correction_rad, corr)

    col_i, row_j = loaded.tilt_mrad_to_camera_ij(2.5, -1.2)
    tx_back, ty_back = loaded.camera_ij_to_tilt_mrad(col_i, row_j)
    assert tx_back == pytest.approx(2.5, rel=1e-5)
    assert ty_back == pytest.approx(-1.2, rel=1e-5)


def test_camera_roi_auto_expose_ignores_zero_order_and_guards_saturation_and_dark() -> None:
    # Camera has a huge 0th-order flux at (-40, -40) from center that saturates full frame,
    # and a moderate 1st-order signal at (+30, +20) inside signal_roi = (68, 56, 48, 48).
    cam = InMemoryMockCameraAdapter(
        sensor_resolution=(128, 128),
        bit_depth=8,
        exposure_ms=0.2,
        dark_pedestal_adu=6.0,
        read_noise_adu=0.5,
        signal_flux_adu_per_ms=600.0,
        zero_order_flux_adu_per_ms=50000.0,
        zero_order_offset_px=(-35.0, -35.0),
        signal_offset_px=(30.0, 20.0),
    )
    cam.open()

    # At initial 0.2 ms, full frame is saturated by 0th order, while signal ROI can be auto-exposed
    signal_roi = (68, 56, 48, 48)
    res = cam.auto_expose_roi(roi_px=signal_roi, initial_ms=0.2, min_ms=0.005, max_ms=5.0, frames=3)
    assert res["converged"] is True
    assert 0.10 <= res["fill_fraction"] <= 0.65

    # Verify full-frame 0th order is still saturated at this exposure, proving ROI isolation worked!
    full_batch = cam.capture(frames=2, roi_px=None)
    assert full_batch.is_saturated is True
    roi_batch = cam.capture(frames=4, roi_px=signal_roi)
    assert roi_batch.is_saturated is False
    assert roi_batch.temporal_std_adu is not None
    assert roi_batch.temporal_std_adu.shape == (48, 48)

    # Dark frame capture and exposure-mismatch guard
    cam.shutter_open = False
    dark = cam.capture_dark_frame(frames=4)
    assert dark.shape == (128, 128)
    assert float(np.mean(dark)) == pytest.approx(6.0, abs=1.0)
    cam.shutter_open = True

    sub_batch = cam.capture(frames=3, roi_px=signal_roi, subtract_dark=True)
    assert sub_batch.dark_subtracted is True

    # Changing exposure invalidates dark subtraction safety check
    cam.configure(exposure_ms=cam.get_info().exposure_ms * 1.5)
    with pytest.raises(RuntimeError, match="Dark frame exposure/gain"):
        cam.capture(frames=2, roi_px=signal_roi, subtract_dark=True)

    # If signal ROI itself is way too bright even at min_ms, SaturationError is raised
    cam.signal_flux_adu_per_ms = 500000.0
    with pytest.raises(SaturationError, match="Add physical ND attenuation"):
        cam.auto_expose_roi(roi_px=signal_roi, initial_ms=0.05, min_ms=0.005, max_ms=1.0)
    cam.close()


def test_slmsuite_and_callable_adapters() -> None:
    # 1. Test SlmsuiteSLMAdapter and SlmsuiteCameraAdapter with duck-typed slmsuite objects
    class DummySlmsuiteSLM:
        shape = (64, 80)
        pitch_um = (12.5, 12.5)
        bitdepth = 8
        wav_um = 0.78
        serial_number = "LSH-DUMMY"

        def __init__(self) -> None:
            self.display = np.zeros(self.shape, dtype=np.uint8)
            self.slot = 0
            self.closed = False

        def _set_phase_hw(self, levels: np.ndarray, slot_number: int = 0) -> None:
            self.display = np.array(levels, dtype=np.uint8, copy=True)
            self.slot = int(slot_number)

        def get_display(self) -> np.ndarray:
            return self.display.copy()

        def set_slot_number(self, slot_number: int) -> None:
            self.slot = int(slot_number)

        def get_temperature(self) -> tuple[float, float]:
            return (25.25, 29.75)

        def get_mode(self) -> int:
            return 0

        def close(self) -> None:
            self.closed = True

    class DummySlmsuiteCam:
        shape = (96, 128)
        pitch_um = (1.34, 1.34)
        bitdepth = 8
        name = "MV-DUMMY"

        def __init__(self) -> None:
            self._exp_s = 0.002
            self.flushed = 0

        def set_exposure(self, exp_s: float) -> None:
            self._exp_s = float(exp_s)

        def get_exposure(self) -> float:
            return self._exp_s

        def flush(self) -> None:
            self.flushed += 1

        def get_image(self) -> np.ndarray:
            return np.full(self.shape, 100, dtype=np.uint8)

        def close(self) -> None:
            pass

    slm_ad = SlmsuiteSLMAdapter(DummySlmsuiteSLM(), settle_time_ms=0.0)
    assert slm_ad.resolution == (80, 64)
    assert slm_ad.shape == (64, 80)
    assert slm_ad.get_info().temperature_c == (25.25, 29.75)
    assert slm_ad.get_info().extra.get("mode") == "DVI"
    st = slm_ad.set_gray_levels(np.full((64, 80), 77, dtype=np.uint8), settle=False, slot=3, verify_readback=True)
    assert st.readback_verified is True
    assert slm_ad.get_info().active_slot == 3
    slm_ad.close()

    cam_ad = SlmsuiteCameraAdapter(DummySlmsuiteCam())
    assert cam_ad.get_info().exposure_ms == pytest.approx(2.0)
    cam_ad.configure(exposure_ms=0.5)
    assert cam_ad.get_info().exposure_ms == pytest.approx(0.5)
    b = cam_ad.capture(frames=2)
    assert b.raw_peak_adu == 100
    cam_ad.close()

    # 2. Test CallableSLMAdapter and CallableCameraAdapter
    written: list[tuple[np.ndarray, int]] = []
    c_slm = CallableSLMAdapter(
        write_gray_fn=lambda arr, s: written.append((arr.copy(), s)),
        readback_gray_fn=lambda: written[-1][0] if written else None,
        resolution=(32, 24),
        settle_time_ms=0.0,
    )
    c_slm.set_phase_rad(np.full((24, 32), math.pi), settle=False, slot=2)
    assert len(written) == 1 and written[0][0].shape == (24, 32) and written[0][1] == 2

    c_cam = CallableCameraAdapter(
        grab_frame_fn=lambda: np.full((30, 40), 42, dtype=np.uint8),
        sensor_resolution=(40, 30),
    )
    cb = c_cam.capture(frames=2)
    assert cb.adu_u16.shape == (30, 40) and cb.raw_peak_adu == 42


def test_rest_and_mcp_local_driver_and_worker_synchronization(
    isolated_client: TestClient, tmp_path: Path
) -> None:
    client = isolated_client

    # Add an SLM to the default laser-lens-camera bench
    r_add = client.post(
        "/api/v1/session/nodes",
        json={"kind": "slm", "id": "slm1", "pose": {"x": -120.0, "y": 0.0, "z": 100.0}},
    )
    assert r_add.status_code == 200
    client.post(
        "/api/v1/session/constraints",
        json={"type": "coaxial", "node_a": "laser1", "port_a": "out", "node_b": "slm1", "port_b": "in"},
    )

    # 1. Switch to local_driver mode (attaches coupled mock SLM + Camera drivers)
    r_cfg = client.post(
        "/api/v1/hardware/config",
        json={"mode": "local_driver", "slm_driver_spec": "mock", "camera_driver_spec": "mock"},
    )
    assert r_cfg.status_code == 200
    hw_status = r_cfg.json()["hardware_status"]
    assert hw_status["mode"] == "local_driver"
    assert "slm1" in hw_status["local_drivers"]["slms"]
    assert "cam1" in hw_status["local_drivers"]["cameras"]

    # 2. Load a vendor BMP correction and export 1:1 BMP via REST
    corr_bmp = encode_grayscale_bmp(np.full((64, 64), 64, dtype=np.uint8))
    r_corr = client.post(
        "/api/v1/hardware/slm/slm1/correction",
        json={"bmp_b64": base64.b64encode(corr_bmp).decode("ascii"), "v_2pi": 255, "label": "CAL_780.bmp"},
    )
    assert r_corr.status_code == 200
    assert r_corr.json()["hardware_status"]["slm_corrections"]["slm1"]["label"] == "CAL_780.bmp"

    r_bmp = client.get("/api/v1/session/slm/slm1/export.bmp?width=64&height=64")
    assert r_bmp.status_code == 200
    assert r_bmp.headers["content-type"] == "image/bmp"
    dec_bmp = decode_grayscale_bmp(r_bmp.content)
    assert dec_bmp.shape == (64, 64)

    # 3. Auto-expose, dark-frame, and capture on local_driver
    r_ae = client.post(
        "/api/v1/hardware/camera/auto-expose",
        json={"roi_px": [220, 220, 90, 90], "initial_ms": 0.05, "min_ms": 0.001, "max_ms": 10.0},
    )
    assert r_ae.status_code == 200
    assert r_ae.json()["converged"] is True

    r_cap = client.get("/api/v1/hardware/capture")
    assert r_cap.status_code == 200
    assert r_cap.json()["source_mode"] == "local_driver"
    assert r_cap.json()["has_beam"] is True

    # 4. Run 5-frame probe calibration in local_driver mode
    r_cal = client.post("/api/v1/session/calibrate-probes", json={"commit": False})
    assert r_cal.status_code == 200
    assert "empirical_jacobian_mm_per_mrad" in r_cal.json()

    # 5. Test HardwareStreamWorker in external_stream mode
    client.post("/api/v1/hardware/config", json={"mode": "external_stream"})
    ext_slm = InMemoryMockSLMAdapter(resolution=(512, 512), settle_time_ms=0.0)
    ext_cam = InMemoryMockCameraAdapter(
        sensor_resolution=(128, 128),
        coupled_slm=ext_slm,
        zero_order_flux_adu_per_ms=0.0,
    )
    with HardwareStreamWorker(
        slm=ext_slm,
        camera=ext_cam,
        slm_node_id="slm1",
        camera_node_id="cam1",
        frames_to_average=2,
        verify_readback=True,
        http_client=client,
    ) as worker:
        receipt = worker.step_once(force_slm=True)
        assert receipt["slm_updated"] is True
        assert receipt["slm_state"]["readback_verified"] is True

        st_now = client.get("/api/v1/hardware/status").json()
        cam_st = st_now["external_cameras"]["cam1"]
        assert cam_st["is_synced_to_slm"] is True
        assert cam_st["frames_averaged"] == 2
