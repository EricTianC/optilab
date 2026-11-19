"""Hardware stream & driver bridge manager: twin_sim, virtual_rig, local_driver, and external_stream."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Literal
import numpy as np

from optilab.cad.constraints import OpticalBenchAssembly
from optilab.devices.adapters import (
    InMemoryMockCameraAdapter,
    InMemoryMockSLMAdapter,
    create_camera_adapter,
    create_slm_adapter,
)
from optilab.devices.contracts import (
    CameraHardwareAdapter,
    CameraSLMCalibration,
    CapturedFrameBatch,
    SLMHardwareAdapter,
    decode_grayscale_bmp,
)
from optilab.devices.slm import synthesize_slm_pattern
from optilab.sim.camera_sim import (
    INLINE_IMAGE_PIXEL_LIMIT,
    CameraViewMode,
    _compute_moments_1d,
    simulate_camera_capture,
)
from optilab.sim.tolerance import normalize_error_spec

HardwareMode = Literal["twin_sim", "virtual_rig", "local_driver", "external_stream"]


class HardwareBridgeManager:
    """Bridges OptiLab session between digital twin simulation, a hidden-truth virtual rig,
    in-process local hardware drivers (``local_driver``), and external HTTP camera/SLM streams (``external_stream``).
    """

    def __init__(self) -> None:
        self._mode: HardwareMode = "twin_sim"
        self._rig_seed: int = 2026
        self._rig_truth_offsets: dict[str, dict[str, float]] = {}
        self._slm_phase_revision: int = 1
        self._external_frames: dict[str, dict[str, Any]] = {}

        # Per-SLM base phase correction (phase_correction in radians) & v_2pi LUT calibration
        self._slm_base_corrections: dict[str, tuple[np.ndarray, str]] = {}
        self._slm_v_2pi: dict[str, int] = {}

        # In-process hardware driver adapters (for local_driver mode)
        self._slm_adapters: dict[str, SLMHardwareAdapter] = {}
        self._camera_adapters: dict[str, CameraHardwareAdapter] = {}
        self._last_capture_batches: dict[str, CapturedFrameBatch] = {}

        # Coupled SLM-Camera Fourier & coordinate calibration (setup.npz interop)
        self._calibration: CameraSLMCalibration | None = None

    @property
    def mode(self) -> HardwareMode:
        return self._mode

    @property
    def slm_phase_revision(self) -> int:
        return self._slm_phase_revision

    @property
    def calibration(self) -> CameraSLMCalibration | None:
        return self._calibration

    def bump_slm_revision(self) -> int:
        self._slm_phase_revision += 1
        return self._slm_phase_revision

    def close_drivers(self) -> None:
        """Close all attached in-process camera and SLM hardware handles safely."""
        for cam in list(self._camera_adapters.values()):
            try:
                cam.close()
            except Exception:
                pass
        for slm in list(self._slm_adapters.values()):
            try:
                slm.close()
            except Exception:
                pass
        self._camera_adapters.clear()
        self._slm_adapters.clear()

    def attach_slm_adapter(self, node_id: str, adapter: SLMHardwareAdapter) -> SLMDeviceInfo_dict:
        adapter.open()
        if node_id in self._slm_base_corrections:
            corr, label = self._slm_base_corrections[node_id]
            adapter.set_base_correction(corr, label=label)
        elif adapter.get_base_correction() is not None:
            corr = adapter.get_base_correction()
            assert corr is not None
            self._slm_base_corrections[node_id] = (corr, adapter.get_info().base_correction_label or "driver_correction")
        self._slm_adapters[node_id] = adapter
        return adapter.get_info().to_dict()

    def attach_camera_adapter(self, node_id: str, adapter: CameraHardwareAdapter) -> dict[str, Any]:
        adapter.open()
        self._camera_adapters[node_id] = adapter
        return adapter.get_info().to_dict()

    def get_slm_adapter(self, node_id: str | None = None) -> SLMHardwareAdapter | None:
        if node_id and node_id in self._slm_adapters:
            return self._slm_adapters[node_id]
        return next(iter(self._slm_adapters.values()), None)

    def get_camera_adapter(self, node_id: str | None = None) -> CameraHardwareAdapter | None:
        if node_id and node_id in self._camera_adapters:
            return self._camera_adapters[node_id]
        return next(iter(self._camera_adapters.values()), None)

    def set_slm_base_correction(
        self,
        node_id: str,
        correction_rad: np.ndarray | None,
        *,
        label: str = "custom_correction",
        v_2pi: int | None = None,
    ) -> dict[str, Any]:
        """Set or clear the static base phase correction (radians) and optional v_2pi for an SLM node."""
        if v_2pi is not None:
            if v_2pi <= 0:
                self._slm_v_2pi.pop(node_id, None)
            else:
                self._slm_v_2pi[node_id] = int(v_2pi)

        if correction_rad is None:
            self._slm_base_corrections.pop(node_id, None)
            adapter = self._slm_adapters.get(node_id)
            if adapter is not None:
                adapter.set_base_correction(None)
        else:
            arr = np.asarray(correction_rad, dtype=np.float64)
            if arr.ndim != 2 or arr.size == 0 or not np.all(np.isfinite(arr)):
                raise ValueError("SLM base phase correction must be a finite, non-empty 2D array in radians.")
            self._slm_base_corrections[node_id] = (arr.copy(), str(label))
            adapter = self._slm_adapters.get(node_id)
            if adapter is not None:
                adapter.set_base_correction(arr, label=label)

        self.bump_slm_revision()
        return self.get_status()

    def load_slm_vendor_correction_bmp(
        self,
        node_id: str,
        source: bytes | str | Path,
        *,
        v_2pi: int = 255,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Load an 8-bit grayscale vendor correction BMP (e.g. CAL_SLM_780nm.bmp) as base correction."""
        u8 = decode_grayscale_bmp(source)
        denom = float(v_2pi + 1 if v_2pi == 255 else max(v_2pi, 1))
        corr_rad = (u8.astype(np.float64) / denom) * (2.0 * math.pi)
        lbl = label or (Path(source).name if isinstance(source, (str, Path)) else "vendor_bmp")
        return self.set_slm_base_correction(node_id, corr_rad, label=lbl, v_2pi=v_2pi)

    def get_slm_base_correction(self, node_id: str) -> np.ndarray | None:
        item = self._slm_base_corrections.get(node_id)
        return None if item is None else item[0]

    def get_slm_v_2pi(self, node_id: str) -> int | None:
        return self._slm_v_2pi.get(node_id)

    def set_calibration(
        self,
        calibration: CameraSLMCalibration | None,
        *,
        slm_node_id: str | None = None,
    ) -> dict[str, Any]:
        self._calibration = calibration
        if calibration is not None and calibration.phase_correction_rad is not None:
            target_slm = slm_node_id or next(iter(self._slm_adapters.keys()), "slm1")
            self.set_slm_base_correction(
                target_slm,
                calibration.phase_correction_rad,
                label="setup_npz_phase_correction",
            )
        return self.get_status()

    def load_calibration_npz(
        self,
        path: str | Path,
        *,
        slm_node_id: str | None = None,
    ) -> CameraSLMCalibration:
        cal = CameraSLMCalibration.load_npz(path)
        self.set_calibration(cal, slm_node_id=slm_node_id)
        return cal

    def get_status(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "rig_seed": self._rig_seed,
            "rig_configured": bool(self._rig_truth_offsets),
            "slm_phase_revision": self._slm_phase_revision,
            "slm_corrections": {
                nid: {
                    "label": lbl,
                    "shape": [int(arr.shape[0]), int(arr.shape[1])],
                    "v_2pi": self._slm_v_2pi.get(nid),
                }
                for nid, (arr, lbl) in self._slm_base_corrections.items()
            },
            "local_drivers": {
                "slms": {nid: ad.get_info().to_dict() for nid, ad in self._slm_adapters.items()},
                "cameras": {nid: ad.get_info().to_dict() for nid, ad in self._camera_adapters.items()},
            },
            "calibration": self._calibration.to_summary_dict() if self._calibration is not None else None,
            "external_cameras": {
                cid: {
                    "width": int(info["adu_u16"].shape[1]),
                    "height": int(info["adu_u16"].shape[0]),
                    "bit_depth": int(info["bit_depth"]),
                    "frame_seq": int(info["frame_seq"]),
                    "slm_phase_revision": int(info["slm_phase_revision"]),
                    "applied_slm_revision": info.get("applied_slm_revision"),
                    "is_synced_to_slm": bool(
                        info.get("applied_slm_revision") is not None
                        and int(info["applied_slm_revision"]) == self._slm_phase_revision
                    ),
                    "exposure_ms": info.get("exposure_ms"),
                    "analog_gain": info.get("analog_gain"),
                    "frames_averaged": int(info.get("frames_averaged", 1)),
                    "raw_peak_adu": info.get("raw_peak_adu"),
                    "temporal_noise_std": info.get("temporal_noise_std"),
                    "roi_px": info.get("roi_px"),
                    "dark_subtracted": bool(info.get("dark_subtracted", False)),
                    "updated_at": info["updated_at"],
                }
                for cid, info in self._external_frames.items()
            },
        }

    def configure(
        self,
        mode: HardwareMode,
        *,
        rig_seed: int = 2026,
        rig_truth_offsets: dict[str, dict[str, float]] | None = None,
        assembly: OpticalBenchAssembly | None = None,
        slm_driver_spec: str | None = None,
        camera_driver_spec: str | None = None,
        slm_driver_kwargs: dict[str, Any] | None = None,
        camera_driver_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if mode not in ("twin_sim", "virtual_rig", "local_driver", "external_stream"):
            raise ValueError(f"Unsupported hardware mode '{mode}'.")
        self._mode = mode
        self._rig_seed = int(rig_seed)

        if mode == "virtual_rig":
            if rig_truth_offsets is not None:
                self._rig_truth_offsets = {
                    nid: normalize_error_spec(spec)
                    for nid, spec in rig_truth_offsets.items()
                }
            elif assembly is not None:
                rng = np.random.default_rng(self._rig_seed)
                generated: dict[str, dict[str, float]] = {}
                for nid in sorted(assembly.nodes.keys()):
                    node = assembly.nodes[nid]
                    if node.kind == "laser" or node.fixed:
                        generated[nid] = normalize_error_spec(None)
                    else:
                        generated[nid] = normalize_error_spec(
                            {
                                "dx_mm": float(rng.uniform(-0.22, 0.22)),
                                "dy_mm": float(rng.uniform(-0.22, 0.22)),
                                "dz_mm": float(rng.uniform(-1.8, 1.8)),
                                "tilt_x_mrad": float(rng.uniform(-0.35, 0.35)),
                                "tilt_y_mrad": float(rng.uniform(-0.35, 0.35)),
                            }
                        )
                self._rig_truth_offsets = generated

        elif mode == "local_driver":
            slm_id = "slm1"
            cam_id = "cam1"
            wavelength_nm = 780.0
            slm_res = (1272, 1024)
            slm_pitch = (12.5, 12.5)
            cam_res = (512, 512)
            cam_pitch = (3.45, 3.45)
            if assembly is not None:
                laser = next((n for n in assembly.nodes.values() if n.kind == "laser"), None)
                if laser is not None:
                    wavelength_nm = float(laser.params.get("wavelength_nm", 780.0))
                slm_node = next((n for n in assembly.nodes.values() if n.kind == "slm"), None)
                if slm_node is not None:
                    slm_id = slm_node.id
                    slm_res = (
                        int(round(float(slm_node.params.get("res_x", 512.0)))),
                        int(round(float(slm_node.params.get("res_y", 512.0)))),
                    )
                    sp = float(slm_node.params.get("pixel_pitch_um", 8.0))
                    slm_pitch = (sp, sp)
                cam_node = next((n for n in assembly.nodes.values() if n.kind == "camera"), None)
                if cam_node is not None:
                    cam_id = cam_node.id
                    cp = max(float(cam_node.params.get("pixel_pitch_um", 3.45)), 0.5)
                    sw = float(cam_node.params.get("sensor_width_mm", 10.0))
                    sh = float(cam_node.params.get("sensor_height_mm", 10.0))
                    cam_res = (
                        max(32, int(round((sw * 1000.0) / cp))),
                        max(32, int(round((sh * 1000.0) / cp))),
                    )
                    cam_pitch = (cp, cp)

            if slm_driver_spec is not None or not self._slm_adapters:
                spec = slm_driver_spec or "mock"
                kw = dict(slm_driver_kwargs or {})
                if spec.strip().lower() == "mock":
                    kw.setdefault("resolution", slm_res)
                    kw.setdefault("pixel_pitch_um", slm_pitch)
                    kw.setdefault("wavelength_nm", wavelength_nm)
                slm_ad = create_slm_adapter(spec, **kw)
                self.attach_slm_adapter(slm_id, slm_ad)

            if camera_driver_spec is not None or not self._camera_adapters:
                spec = camera_driver_spec or "mock"
                kw = dict(camera_driver_kwargs or {})
                if spec.strip().lower() == "mock":
                    kw.setdefault("sensor_resolution", min(cam_res[0], 512), min(cam_res[1], 512)) if False else None
                    if "sensor_resolution" not in kw:
                        kw["sensor_resolution"] = (min(cam_res[0], 512), min(cam_res[1], 512))
                    kw.setdefault("pixel_pitch_um", cam_pitch)
                    slm_ad_curr = self.get_slm_adapter(slm_id)
                    if isinstance(slm_ad_curr, InMemoryMockSLMAdapter):
                        kw.setdefault("coupled_slm", slm_ad_curr)
                cam_ad = create_camera_adapter(spec, **kw)
                self.attach_camera_adapter(cam_id, cam_ad)

        return self.get_status()

    def push_external_frame(
        self,
        camera_node_id: str,
        adu_u16: np.ndarray,
        *,
        bit_depth: int = 8,
        exposure_ms: float | None = None,
        applied_slm_revision: int | None = None,
        frames_averaged: int = 1,
        raw_peak_adu: int | None = None,
        temporal_noise_std: float | None = None,
        analog_gain: float | None = None,
        roi_px: tuple[int, int, int, int] | list[int] | None = None,
        dark_subtracted: bool = False,
    ) -> dict[str, Any]:
        arr = np.asarray(adu_u16)
        if arr.ndim != 2:
            raise ValueError("External camera frame must be a 2D array.")
        h, w = arr.shape
        if not (8 <= h <= 8192 and 8 <= w <= 8192):
            raise ValueError(f"External frame dimensions ({w}x{h}) must be within [8, 8192].")
        arr_u16 = arr.astype(np.uint16, copy=False)
        bit_d = max(6, min(16, int(bit_depth)))
        prev_seq = int(self._external_frames.get(camera_node_id, {}).get("frame_seq", 0))
        norm_roi = [int(v) for v in roi_px] if roi_px is not None and len(roi_px) == 4 else None
        self._external_frames[camera_node_id] = {
            "adu_u16": np.array(arr_u16, dtype=np.uint16, copy=True),
            "bit_depth": bit_d,
            "frame_seq": prev_seq + 1,
            "slm_phase_revision": self._slm_phase_revision,
            "applied_slm_revision": int(applied_slm_revision) if applied_slm_revision is not None else None,
            "exposure_ms": float(exposure_ms) if exposure_ms is not None else None,
            "analog_gain": float(analog_gain) if analog_gain is not None else None,
            "frames_averaged": max(1, int(frames_averaged)),
            "raw_peak_adu": int(raw_peak_adu) if raw_peak_adu is not None else int(np.max(arr_u16)),
            "temporal_noise_std": float(temporal_noise_std) if temporal_noise_std is not None else None,
            "roi_px": norm_roi,
            "dark_subtracted": bool(dark_subtracted),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        return self.get_status()["external_cameras"][camera_node_id]

    def _resolve_camera_id(
        self, assembly: OpticalBenchAssembly, target_node_id: str | None
    ) -> str:
        if target_node_id and target_node_id in assembly.nodes:
            return target_node_id
        has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
        if has_laser:
            segs = assembly.trace_optical_axis()
            cam_seg = next(
                (s for s in segs if assembly.nodes[s.to_node_id].kind == "camera"),
                None,
            )
            if cam_seg is not None:
                return cam_seg.to_node_id
            if segs:
                return segs[-1].to_node_id
        cam = next((n.id for n in assembly.nodes.values() if n.kind == "camera"), None)
        if cam is not None:
            return cam
        raise RuntimeError("No camera node found in assembly.")

    def _format_raw_adu_frame(
        self,
        assembly: OpticalBenchAssembly,
        cid: str,
        raw_full: np.ndarray,
        bit_depth: int,
        *,
        source_mode: str,
        frame_seq: int,
        view_mode: CameraViewMode = "auto_roi",
        grid_size: int = 80,
        custom_fov_mm: float | None = None,
        roi_center_mm: tuple[float, float] = (0.0, 0.0),
        woi_rect_mm: tuple[float, float, float, float] | None = None,
        downsample: int = 1,
        include_overview: bool = False,
        return_raw_array: bool = False,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sensor_res_y, sensor_res_x = raw_full.shape
        bit_d = max(6, min(16, int(bit_depth)))
        max_adu = (1 << bit_d) - 1

        cam_node = assembly.nodes.get(cid)
        p = cam_node.params if cam_node is not None else {}
        base_pitch_um = max(float(p.get("pixel_pitch_um", 3.45)), 0.5)
        binning = max(1, int(round(float(p.get("binning", 1.0)))))
        eff_pitch_um = base_pitch_um * binning
        eff_pitch_mm = eff_pitch_um * 1e-3
        sensor_w_mm = sensor_res_x * eff_pitch_mm
        sensor_h_mm = sensor_res_y * eff_pitch_mm
        half_w_mm = 0.5 * sensor_w_mm
        half_h_mm = 0.5 * sensor_h_mm
        ap_r_mm = max(float(p.get("aperture_radius_mm", 0.5 * min(sensor_w_mm, sensor_h_mm))), 0.1)

        max_n = max(32, min(512, int(grid_size)))
        ds_req = max(1, min(256, int(downsample)))

        if view_mode == "woi":
            if woi_rect_mm is not None:
                x0_r, y0_r, x1_r, y1_r = woi_rect_mm
                x_lo = max(-half_w_mm, min(half_w_mm, min(float(x0_r), float(x1_r))))
                x_hi = max(-half_w_mm, min(half_w_mm, max(float(x0_r), float(x1_r))))
                y_lo = max(-half_h_mm, min(half_h_mm, min(float(y0_r), float(y1_r))))
                y_hi = max(-half_h_mm, min(half_h_mm, max(float(y0_r), float(y1_r))))
                px0 = max(0, min(sensor_res_x - 1, int(math.floor((x_lo + half_w_mm) / eff_pitch_mm))))
                px1 = max(px0 + 1, min(sensor_res_x, int(math.ceil((x_hi + half_w_mm) / eff_pitch_mm))))
                py0 = max(0, min(sensor_res_y - 1, int(math.floor((y_lo + half_h_mm) / eff_pitch_mm))))
                py1 = max(py0 + 1, min(sensor_res_y, int(math.ceil((y_hi + half_h_mm) / eff_pitch_mm))))
            else:
                px0, py0, px1, py1 = 0, 0, sensor_res_x, sensor_res_y
            ds = ds_req
        elif view_mode == "pixel_1to1":
            peak_yx = np.unravel_index(int(np.argmax(raw_full)), raw_full.shape)
            py_c, px_c = int(peak_yx[0]), int(peak_yx[1])
            half_nx = min(max_n // 2, sensor_res_x // 2)
            half_ny = min(max_n // 2, sensor_res_y // 2)
            px0 = max(0, min(sensor_res_x - max(1, min(max_n, sensor_res_x)), px_c - half_nx))
            px1 = min(sensor_res_x, px0 + max(1, min(max_n, sensor_res_x)))
            py0 = max(0, min(sensor_res_y - max(1, min(max_n, sensor_res_y)), py_c - half_ny))
            py1 = min(sensor_res_y, py0 + max(1, min(max_n, sensor_res_y)))
            ds = 1
        elif view_mode == "custom_fov" and custom_fov_mm is not None and custom_fov_mm > 0.0:
            half_fov = 0.5 * float(custom_fov_mm)
            rcx, rcy = float(roi_center_mm[0]), float(roi_center_mm[1])
            px0 = max(0, min(sensor_res_x - 1, int(math.floor((rcx - half_fov + half_w_mm) / eff_pitch_mm))))
            px1 = max(px0 + 1, min(sensor_res_x, int(math.ceil((rcx + half_fov + half_w_mm) / eff_pitch_mm))))
            py0 = max(0, min(sensor_res_y - 1, int(math.floor((rcy - half_fov + half_h_mm) / eff_pitch_mm))))
            py1 = max(py0 + 1, min(sensor_res_y, int(math.ceil((rcy + half_fov + half_h_mm) / eff_pitch_mm))))
            ds = max(1, int(math.ceil(max(px1 - px0, py1 - py0) / max_n)))
        else:
            px0, py0, px1, py1 = 0, 0, sensor_res_x, sensor_res_y
            ds = max(1, int(math.ceil(max(sensor_res_x, sensor_res_y) / max_n)))

        adu_img = raw_full[py0:py1:ds, px0:px1:ds]
        ny, nx = adu_img.shape
        step_x_mm = step_y_mm = ds * eff_pitch_mm
        coords_x = (-0.5 * (sensor_res_x - 1) + px0 + np.arange(nx, dtype=np.float64) * ds) * eff_pitch_mm
        coords_y = (-0.5 * (sensor_res_y - 1) + py0 + np.arange(ny, dtype=np.float64) * ds) * eff_pitch_mm
        fov_x_mm = nx * step_x_mm
        fov_y_mm = ny * step_y_mm

        b_rows = min(3, raw_full.shape[0])
        b_cols = min(3, raw_full.shape[1])
        border_vals = np.concatenate(
            [
                raw_full[:b_rows, :].ravel(),
                raw_full[-b_rows:, :].ravel(),
                raw_full[:, :b_cols].ravel(),
                raw_full[:, -b_cols:].ravel(),
            ]
        ).astype(np.float64)
        bg_med = float(np.median(border_vals))
        bg_std = max(float(np.std(border_vals)), 1e-6)
        thresh = bg_med + 3.0 * bg_std
        sub_full = np.maximum(raw_full.astype(np.float64) - thresh, 0.0)
        if float(sub_full.sum()) <= 0.0:
            sub_full = np.maximum(raw_full.astype(np.float64) - bg_med, 0.0)

        full_cx = (-0.5 * (sensor_res_x - 1) + np.arange(sensor_res_x, dtype=np.float64)) * eff_pitch_mm
        full_cy = (-0.5 * (sensor_res_y - 1) + np.arange(sensor_res_y, dtype=np.float64)) * eff_pitch_mm
        meas_cx, meas_cy, meas_wx, meas_wy, _, _, _ = _compute_moments_1d(
            sub_full, full_cx, full_cy, max_adu
        )
        raw_peak_meta = (extra_meta or {}).get("raw_peak_adu")
        peak_adu = int(raw_peak_meta) if raw_peak_meta is not None else int(np.max(adu_img))
        saturated_pixels = int(np.sum(adu_img >= max_adu))
        noise_denom = float((extra_meta or {}).get("temporal_noise_std") or bg_std)
        snr_db = 20.0 * math.log10(max(peak_adu, 1) / max(noise_denom, 1e-6))

        overview_adu: list[list[int]] | None = None
        if include_overview or view_mode == "woi":
            ov_ds = max(1, int(math.ceil(max(sensor_res_x, sensor_res_y) / 96)))
            overview_adu = raw_full[::ov_ds, ::ov_ds].tolist()

        cy_idx = int(np.argmin(np.abs(coords_y - meas_cy)))
        slice_row_adu = adu_img[cy_idx, :]
        if nx > 512:
            s_stride = int(math.ceil(nx / 512))
            s_coords = coords_x[::s_stride]
            slice_x_adu = [
                int(np.max(slice_row_adu[i : min(nx, i + s_stride)]))
                for i in range(0, nx, s_stride)
            ]
        else:
            s_coords = coords_x
            slice_x_adu = slice_row_adu.tolist()

        is_large = (nx * ny) > INLINE_IMAGE_PIXEL_LIMIT
        wx_safe = max(meas_wx, eff_pitch_mm)
        wy_safe = max(meas_wy, eff_pitch_mm)

        payload: dict[str, Any] = {
            "has_beam": True,
            "source_mode": source_mode,
            "external_frame_seq": int(frame_seq),
            "target_node_id": cid,
            "is_camera": cam_node is not None and cam_node.kind == "camera",
            "view_mode": view_mode,
            "physics_engine": "external",
            "warnings": [],
            "is_large_frame": is_large,
            "woi": {
                "x0_mm": round(float(coords_x[0] - 0.5 * step_x_mm), 4),
                "y0_mm": round(float(coords_y[0] - 0.5 * step_y_mm), 4),
                "x1_mm": round(float(coords_x[-1] + 0.5 * step_x_mm), 4),
                "y1_mm": round(float(coords_y[-1] + 0.5 * step_y_mm), 4),
                "px0": px0,
                "py0": py0,
                "px1": px1,
                "py1": py1,
                "downsample": ds,
            },
            "sensor": {
                "aperture_radius_mm": round(ap_r_mm, 3),
                "sensor_width_mm": round(sensor_w_mm, 3),
                "sensor_height_mm": round(sensor_h_mm, 3),
                "sensor_res_x": sensor_res_x,
                "sensor_res_y": sensor_res_y,
                "pixel_pitch_um": round(base_pitch_um, 2),
                "effective_pitch_um": round(eff_pitch_um, 2),
                "binning": binning,
                "bit_depth": bit_d,
                "max_adu": max_adu,
                "exposure_gain": float(p.get("exposure_gain", 1.0)),
                "read_noise_e": float(p.get("read_noise_e", 3.0)),
                "full_well_ke": float(p.get("full_well_ke", 10.0)),
                "fov_mm": round(max(fov_x_mm, fov_y_mm), 4),
                "fov_x_mm": round(fov_x_mm, 4),
                "fov_y_mm": round(fov_y_mm, 4),
                "grid_size": nx,
                "grid_nx": nx,
                "grid_ny": ny,
                "cell_pitch_um": round(step_x_mm * 1000.0, 3),
                "cell_pitch_y_um": round(step_y_mm * 1000.0, 3),
                "pixels_per_cell": round(step_x_mm / eff_pitch_mm, 2),
                "is_native_pixel_grid": bool(ds == 1),
                "pixel_stride": ds,
            },
            "truth": {
                "cx_mm": round(meas_cx, 5),
                "cy_mm": round(meas_cy, 5),
                "wx_mm": round(wx_safe, 5),
                "wy_mm": round(wy_safe, 5),
                "spot_diameter_px": round((2.0 * min(wx_safe, wy_safe) * 1000.0) / eff_pitch_um, 2),
                "off_sensor": bool(abs(meas_cx) > half_w_mm or abs(meas_cy) > half_h_mm),
            },
            "measured": {
                "cx_mm": round(meas_cx, 5),
                "cy_mm": round(meas_cy, 5),
                "centroid_err_mm": 0.0,
                "wx_mm": round(meas_wx, 5),
                "wy_mm": round(meas_wy, 5),
                "peak_adu": peak_adu,
                "saturated_pixels": saturated_pixels,
                "is_saturated": saturated_pixels > 0 or peak_adu >= max_adu,
                "under_sampled": bool((2.0 * min(wx_safe, wy_safe) * 1000.0) / eff_pitch_um < 3.0),
                "snr_db": round(snr_db, 2),
            },
            "image_adu": None if is_large else adu_img.tolist(),
            "overview_adu": overview_adu,
            "slice_x": {
                "coords_mm": np.round(s_coords, 4).tolist(),
                "coords_y_mm": np.round(coords_y, 4).tolist()
                if ny <= 512
                else np.round(coords_y[:: int(math.ceil(ny / 512))], 4).tolist(),
                "adu": slice_x_adu,
                "ideal_unclipped_adu": [float(v) for v in slice_x_adu],
            },
        }
        if extra_meta:
            payload["hardware_meta"] = dict(extra_meta)
        if return_raw_array:
            payload["_raw_adu"] = adu_img
        return payload

    def _capture_external_frame(
        self,
        assembly: OpticalBenchAssembly,
        *,
        grid_size: int = 80,
        view_mode: CameraViewMode = "auto_roi",
        custom_fov_mm: float | None = None,
        roi_center_mm: tuple[float, float] = (0.0, 0.0),
        target_node_id: str | None = None,
        woi_rect_mm: tuple[float, float, float, float] | None = None,
        downsample: int = 1,
        include_overview: bool = False,
        return_raw_array: bool = False,
    ) -> dict[str, Any]:
        cid = self._resolve_camera_id(assembly, target_node_id)
        if cid not in self._external_frames:
            raise RuntimeError(
                f"External camera '{cid}' has no pushed frame yet; "
                f"POST to /api/v1/hardware/camera/{cid}/push-frame or switch hardware mode."
            )
        info = self._external_frames[cid]
        return self._format_raw_adu_frame(
            assembly,
            cid,
            info["adu_u16"],
            int(info["bit_depth"]),
            source_mode="external_stream",
            frame_seq=int(info["frame_seq"]),
            view_mode=view_mode,
            grid_size=grid_size,
            custom_fov_mm=custom_fov_mm,
            roi_center_mm=roi_center_mm,
            woi_rect_mm=woi_rect_mm,
            downsample=downsample,
            include_overview=include_overview,
            return_raw_array=return_raw_array,
            extra_meta={
                "applied_slm_revision": info.get("applied_slm_revision"),
                "frames_averaged": info.get("frames_averaged", 1),
                "raw_peak_adu": info.get("raw_peak_adu"),
                "temporal_noise_std": info.get("temporal_noise_std"),
                "dark_subtracted": info.get("dark_subtracted", False),
            },
        )

    def _sync_local_slm_to_assembly(self, assembly: OpticalBenchAssembly) -> int | None:
        """Synthesize active SLM node layers from ``assembly`` and upload to attached ``SLMHardwareAdapter``."""
        if not self._slm_adapters:
            return None
        laser = next((n for n in assembly.nodes.values() if n.kind == "laser"), None)
        wavelength_nm = float(laser.params.get("wavelength_nm", 780.0)) if laser is not None else 780.0
        last_rev: int | None = None

        for sid, adapter in self._slm_adapters.items():
            slm_node = assembly.nodes.get(sid) or next(
                (n for n in assembly.nodes.values() if n.kind == "slm"), None
            )
            if slm_node is None:
                continue
            nx, ny = adapter.resolution
            p = slm_node.params
            layers = slm_node.meta.get("phase_layers", [])
            synth = synthesize_slm_pattern(
                layers,
                nx=nx,
                ny=ny,
                pixel_pitch_um=float(p.get("pixel_pitch_um", adapter.get_info().pixel_pitch_um[0])),
                wavelength_nm=wavelength_nm,
                bit_depth=adapter.get_info().bit_depth,
                max_phase_rad=float(p.get("max_phase_rad", 2.0 * math.pi)),
                v_2pi=self.get_slm_v_2pi(slm_node.id) or adapter.get_info().v_2pi,
                base_correction_rad=self.get_slm_base_correction(slm_node.id),
                modulation_mode=str(slm_node.meta.get("modulation_mode", "phase")),  # type: ignore[arg-type]
                geometry_mode=str(slm_node.meta.get("geometry_mode", "transmissive")),  # type: ignore[arg-type]
                include_arrays=False,
                return_numpy=True,
            )
            state = adapter.set_gray_levels(synth["_quantized_levels"], settle=True)
            last_rev = state.revision
        return last_rev

    def _capture_local_driver_frame(
        self,
        assembly: OpticalBenchAssembly,
        *,
        grid_size: int = 80,
        view_mode: CameraViewMode = "auto_roi",
        custom_fov_mm: float | None = None,
        roi_center_mm: tuple[float, float] = (0.0, 0.0),
        target_node_id: str | None = None,
        woi_rect_mm: tuple[float, float, float, float] | None = None,
        downsample: int = 1,
        include_overview: bool = False,
        return_raw_array: bool = False,
    ) -> dict[str, Any]:
        cid = self._resolve_camera_id(assembly, target_node_id)
        cam_adapter = self.get_camera_adapter(cid)
        if cam_adapter is None:
            raise RuntimeError(
                f"No local camera driver attached for '{cid}'; configure local_driver or attach an adapter."
            )
        applied_rev = self._sync_local_slm_to_assembly(assembly)
        batch = cam_adapter.capture(
            flush_first=True,
            subtract_dark=cam_adapter.get_info().has_dark_frame,
            applied_slm_revision=applied_rev or self._slm_phase_revision,
        )
        self._last_capture_batches[cid] = batch
        prev_seq = int(self._external_frames.get(cid, {}).get("frame_seq", 0))
        self.push_external_frame(
            cid,
            batch.adu_u16,
            bit_depth=batch.bit_depth,
            exposure_ms=batch.exposure_ms,
            applied_slm_revision=batch.applied_slm_revision,
            frames_averaged=batch.frames_averaged,
            raw_peak_adu=batch.raw_peak_adu,
            temporal_noise_std=batch.temporal_noise_median,
            analog_gain=batch.analog_gain,
            roi_px=batch.roi_px,
            dark_subtracted=batch.dark_subtracted,
        )
        return self._format_raw_adu_frame(
            assembly,
            cid,
            batch.adu_u16,
            batch.bit_depth,
            source_mode="local_driver",
            frame_seq=prev_seq + 1,
            view_mode=view_mode,
            grid_size=grid_size,
            custom_fov_mm=custom_fov_mm,
            roi_center_mm=roi_center_mm,
            woi_rect_mm=woi_rect_mm,
            downsample=downsample,
            include_overview=include_overview,
            return_raw_array=return_raw_array,
            extra_meta=batch.to_summary_dict(),
        )

    def capture_frame(
        self,
        assembly: OpticalBenchAssembly,
        twin_error_specs: dict[str, dict[str, float]],
        *,
        grid_size: int = 80,
        seed: int = 42,
        view_mode: CameraViewMode = "auto_roi",
        custom_fov_mm: float | None = None,
        roi_center_mm: tuple[float, float] = (0.0, 0.0),
        physics_engine: Literal["gaussian", "diffraction"] = "gaussian",
        target_node_id: str | None = None,
        woi_rect_mm: tuple[float, float, float, float] | None = None,
        downsample: int = 1,
        include_overview: bool = False,
        return_raw_array: bool = False,
    ) -> dict[str, Any]:
        if self._mode == "external_stream":
            return self._capture_external_frame(
                assembly,
                grid_size=grid_size,
                view_mode=view_mode,
                custom_fov_mm=custom_fov_mm,
                roi_center_mm=roi_center_mm,
                target_node_id=target_node_id,
                woi_rect_mm=woi_rect_mm,
                downsample=downsample,
                include_overview=include_overview,
                return_raw_array=return_raw_array,
            )

        if self._mode == "local_driver":
            return self._capture_local_driver_frame(
                assembly,
                grid_size=grid_size,
                view_mode=view_mode,
                custom_fov_mm=custom_fov_mm,
                roi_center_mm=roi_center_mm,
                target_node_id=target_node_id,
                woi_rect_mm=woi_rect_mm,
                downsample=downsample,
                include_overview=include_overview,
                return_raw_array=return_raw_array,
            )

        if self._mode == "virtual_rig":
            if not self._rig_truth_offsets:
                self.configure(
                    mode="virtual_rig",
                    rig_seed=self._rig_seed,
                    assembly=assembly,
                )
            used_specs = {
                nid: normalize_error_spec(self._rig_truth_offsets.get(nid))
                for nid in assembly.nodes
            }
        else:
            used_specs = twin_error_specs

        res = simulate_camera_capture(
            assembly,
            used_specs,
            grid_size=grid_size,
            seed=seed,
            view_mode=view_mode,
            custom_fov_mm=custom_fov_mm,
            roi_center_mm=roi_center_mm,
            physics_engine=physics_engine,
            target_node_id=target_node_id,
            woi_rect_mm=woi_rect_mm,
            downsample=downsample,
            include_overview=include_overview,
            return_raw_array=return_raw_array,
        )
        res["source_mode"] = self._mode
        return res


SLMDeviceInfo_dict = dict[str, Any]
