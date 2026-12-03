"""Executable hardware contract verifier for SLM and Camera adapters.

Replaces brittle natural-language driver warnings with deterministic checks covering:
- (nx, ny) resolution vs (ny, nx) array shape conformance
- SLM phase quantization, v_2pi bounds, base correction preservation, and readback
- Camera auto-exposure lock, full-sensor & ROI capture shape, finite ADU bounds,
  and dark-frame exposure-match enforcement
- Optional coupled SLM-to-Camera grating tilt smoke test (verifying settle + flush sync)
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from optilab.devices.adapters import (
    InMemoryMockCameraAdapter,
    InMemoryMockSLMAdapter,
    create_camera_adapter,
    create_slm_adapter,
)
from optilab.devices.contracts import CameraHardwareAdapter, SLMHardwareAdapter


def _check_entry(
    name: str,
    category: str,
    passed: bool,
    detail: str,
    *,
    severity: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sev = severity or ("info" if passed else "error")
    return {
        "name": name,
        "category": category,
        "passed": bool(passed),
        "severity": sev,
        "detail": detail,
        "metrics": metrics or {},
    }


def _compute_centroid_px(frame: np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(frame, dtype=np.float64)
    arr = np.maximum(arr - float(np.median(arr)), 0.0)
    total = float(np.sum(arr))
    if total <= 1e-9 or arr.size == 0:
        h, w = arr.shape
        return (0.5 * (w - 1), 0.5 * (h - 1), 0.0)
    yy, xx = np.indices(arr.shape, dtype=np.float64)
    cx = float(np.sum(arr * xx) / total)
    cy = float(np.sum(arr * yy) / total)
    return (cx, cy, total)


def _make_blazed_tilt_phase(
    slm: SLMHardwareAdapter, tilt_x_mrad: float, tilt_y_mrad: float = 0.0
) -> np.ndarray:
    info = slm.get_info()
    ny, nx = info.shape
    px_mm = max(float(info.pixel_pitch_um[0]), 0.1) * 1e-3
    py_mm = max(float(info.pixel_pitch_um[1]), 0.1) * 1e-3
    wl_mm = max(float(info.wavelength_nm), 100.0) * 1e-6
    xs = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * px_mm
    ys = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * py_mm
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    k = (2.0 * math.pi) / wl_mm
    return k * ((tilt_x_mrad * 1e-3) * xx + (tilt_y_mrad * 1e-3) * yy)


def run_hardware_selftest(
    *,
    slm: SLMHardwareAdapter | None = None,
    camera: CameraHardwareAdapter | None = None,
    live_smoke: bool = False,
    smoke_tilt_mrad: float = 2.0,
    smoke_roi_px: tuple[int, int, int, int] | None = None,
    min_shift_px: float = 0.5,
) -> dict[str, Any]:
    """Run deterministic contract checks against attached or newly instantiated hardware adapters.

    Restores modified base corrections, exposure, ROI, dark-frame state, and flat SLM phase
    before returning.
    """
    if slm is None and camera is None:
        raise ValueError("Provide at least one of 'slm' or 'camera' adapter for selftest.")

    checks: list[dict[str, Any]] = []
    slm_info_dict: dict[str, Any] | None = None
    cam_info_dict: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # 1. SLM Hardware Contract Checks
    # ------------------------------------------------------------------
    if slm is not None:
        orig_corr = slm.get_base_correction()
        orig_corr_label = slm.get_info().base_correction_label
        try:
            info = slm.open()
            slm_info_dict = info.to_dict()
            nx, ny = info.resolution
            meta_ok = (
                nx > 0
                and ny > 0
                and info.shape == (ny, nx)
                and info.pixel_pitch_um[0] > 0
                and info.pixel_pitch_um[1] > 0
                and 2 <= info.bit_depth <= 16
                and 1 <= info.effective_v_2pi <= info.max_level
            )
            checks.append(
                _check_entry(
                    "slm_open_and_metadata",
                    "slm",
                    meta_ok,
                    (
                        f"SLM '{info.driver_name}' opened: resolution=({nx},{ny}), shape=({ny},{nx}), "
                        f"bit_depth={info.bit_depth}, v_2pi={info.effective_v_2pi}."
                        if meta_ok
                        else f"Invalid SLM metadata: {slm_info_dict}"
                    ),
                    metrics={"resolution": [nx, ny], "shape": [ny, nx], "v_2pi": info.effective_v_2pi},
                )
            )
        except Exception as exc:
            checks.append(
                _check_entry("slm_open_and_metadata", "slm", False, f"Failed to open SLM: {exc}")
            )
        else:
            try:
                ny, nx = slm.shape
                ramp = np.broadcast_to(
                    np.linspace(0.0, 2.0 * math.pi, nx, endpoint=False)[None, :], (ny, nx)
                ).copy()
                q_ramp = slm.phase_rad_to_gray(ramp, include_correction=False)
                expected_dtype = np.uint8 if info.bit_depth <= 8 else np.uint16
                shape_ok = (
                    q_ramp.shape == (ny, nx)
                    and q_ramp.dtype == expected_dtype
                    and int(np.min(q_ramp)) >= 0
                    and int(np.max(q_ramp)) <= info.effective_v_2pi
                    and len(np.unique(q_ramp)) >= 2
                )
                checks.append(
                    _check_entry(
                        "slm_shape_and_quantization",
                        "slm",
                        shape_ok,
                        (
                            f"Quantized shape={q_ramp.shape}, dtype={q_ramp.dtype}, "
                            f"range=[{int(np.min(q_ramp))}, {int(np.max(q_ramp))}] <= v_2pi={info.effective_v_2pi}."
                        ),
                        metrics={
                            "shape": list(q_ramp.shape),
                            "dtype": str(q_ramp.dtype),
                            "min_level": int(np.min(q_ramp)),
                            "max_level": int(np.max(q_ramp)),
                        },
                    )
                )
            except Exception as exc:
                checks.append(
                    _check_entry("slm_shape_and_quantization", "slm", False, f"Quantization check failed: {exc}")
                )

            try:
                ny, nx = slm.shape
                zeros = np.zeros((ny, nx), dtype=np.float64)
                probe_corr = np.full((ny, nx), 0.5 * math.pi, dtype=np.float64)
                slm.set_base_correction(probe_corr, label="_selftest_corr")
                q_with = slm.phase_rad_to_gray(zeros, include_correction=True)
                q_without = slm.phase_rad_to_gray(zeros, include_correction=False)
                expected_delta = round(0.25 * info.effective_v_2pi)
                actual_delta = int(round(float(np.median(q_with.astype(np.int64) - q_without.astype(np.int64)))))
                corr_ok = abs(actual_delta - expected_delta) <= 2 and slm.get_info().has_base_correction
                checks.append(
                    _check_entry(
                        "slm_base_correction_preservation",
                        "slm",
                        corr_ok,
                        (
                            f"Base correction offset verified: expected ~{expected_delta}, measured {actual_delta} gray levels."
                            if corr_ok
                            else f"Base correction mismatch: expected ~{expected_delta}, measured {actual_delta}."
                        ),
                        metrics={"expected_delta": expected_delta, "actual_delta": actual_delta},
                    )
                )
            except Exception as exc:
                checks.append(
                    _check_entry(
                        "slm_base_correction_preservation", "slm", False, f"Base correction check failed: {exc}"
                    )
                )
            finally:
                try:
                    slm.set_base_correction(orig_corr, label=orig_corr_label or "restored_correction")
                except Exception:
                    pass

            try:
                ny, nx = slm.shape
                rev_before = slm.revision
                receipt = slm.set_phase_rad(
                    np.zeros((ny, nx), dtype=np.float64),
                    settle=True,
                    verify_readback=True,
                )
                rb_ok = (receipt.readback_verified is True) if info.supports_readback else True
                write_ok = receipt.shape == (ny, nx) and receipt.revision > rev_before and rb_ok
                checks.append(
                    _check_entry(
                        "slm_write_and_readback",
                        "slm",
                        write_ok,
                        (
                            f"Uploaded shape={receipt.shape}, rev={receipt.revision}, "
                            f"settled={receipt.settled}, readback_verified={receipt.readback_verified}."
                        ),
                        metrics=receipt.to_dict(),
                    )
                )
            except Exception as exc:
                checks.append(
                    _check_entry("slm_write_and_readback", "slm", False, f"SLM write/readback failed: {exc}")
                )

    # ------------------------------------------------------------------
    # 2. Camera Hardware Contract Checks
    # ------------------------------------------------------------------
    if camera is not None:
        orig_exp: float | None = None
        orig_roi: tuple[int, int, int, int] | None = None
        orig_dark_present = False
        try:
            cinfo = camera.open()
            cam_info_dict = cinfo.to_dict()
            orig_exp = float(cinfo.exposure_ms)
            orig_roi = cinfo.roi_px
            orig_dark_present = bool(cinfo.has_dark_frame)
            sw, sh = cinfo.sensor_resolution
            cmeta_ok = (
                sw > 0
                and sh > 0
                and cinfo.sensor_shape == (sh, sw)
                and cinfo.pixel_pitch_um[0] > 0
                and cinfo.pixel_pitch_um[1] > 0
                and 6 <= cinfo.bit_depth <= 16
                and cinfo.max_adu == (1 << cinfo.bit_depth) - 1
            )
            checks.append(
                _check_entry(
                    "camera_open_and_metadata",
                    "camera",
                    cmeta_ok,
                    (
                        f"Camera '{cinfo.driver_name}' opened: resolution=({sw},{sh}), "
                        f"sensor_shape=({sh},{sw}), bit_depth={cinfo.bit_depth}, max_adu={cinfo.max_adu}."
                        if cmeta_ok
                        else f"Invalid camera metadata: {cam_info_dict}"
                    ),
                    metrics={"sensor_resolution": [sw, sh], "bit_depth": cinfo.bit_depth},
                )
            )
        except Exception as exc:
            checks.append(
                _check_entry("camera_open_and_metadata", "camera", False, f"Failed to open camera: {exc}")
            )
        else:
            try:
                cfg_info = camera.configure(auto_exposure=False, clear_roi=True)
                ae_ok = (
                    cfg_info.auto_exposure is False
                    and math.isfinite(cfg_info.exposure_ms)
                    and cfg_info.exposure_ms > 0.0
                )
                checks.append(
                    _check_entry(
                        "camera_auto_exposure_locked",
                        "camera",
                        ae_ok,
                        (
                            f"auto_exposure=False locked, exposure_ms={cfg_info.exposure_ms:g}."
                            if ae_ok
                            else f"Camera failed to lock auto_exposure=False (auto_exposure={cfg_info.auto_exposure}, exp={cfg_info.exposure_ms})."
                        ),
                        metrics={"auto_exposure": cfg_info.auto_exposure, "exposure_ms": cfg_info.exposure_ms},
                    )
                )
            except Exception as exc:
                checks.append(
                    _check_entry("camera_auto_exposure_locked", "camera", False, f"Configure failed: {exc}")
                )

            try:
                batch = camera.capture(frames=2, flush_first=True, roi_px=None, subtract_dark=False)
                expected_shape = camera.get_info().sensor_shape
                actual_shape = tuple(batch.adu_u16.shape)
                shape_matches = actual_shape == expected_shape
                vals_valid = (
                    bool(np.all(np.isfinite(batch.mean_adu)))
                    and 0 <= batch.raw_peak_adu <= batch.max_adu
                    and batch.temporal_noise_median >= 0.0
                )
                frame_ok = shape_matches and vals_valid
                detail = (
                    f"Captured full frame shape={actual_shape} == sensor_shape={expected_shape}, "
                    f"raw_peak_adu={batch.raw_peak_adu}/{batch.max_adu}, "
                    f"temporal_noise_median={batch.temporal_noise_median:.3f}."
                    if frame_ok
                    else (
                        f"Shape mismatch: driver returned {actual_shape} but sensor_shape (ny, nx) is {expected_shape} "
                        "(check row-major (height, width) orientation!)."
                        if not shape_matches
                        else f"Invalid ADU values: raw_peak={batch.raw_peak_adu}, max_adu={batch.max_adu}."
                    )
                )
                checks.append(
                    _check_entry(
                        "camera_frame_shape_dtype_finite",
                        "camera",
                        frame_ok,
                        detail,
                        metrics=batch.to_summary_dict(),
                    )
                )
            except Exception as exc:
                checks.append(
                    _check_entry(
                        "camera_frame_shape_dtype_finite", "camera", False, f"Frame capture failed: {exc}"
                    )
                )

            try:
                sw, sh = camera.get_info().sensor_resolution
                rw = max(4, min(64, sw // 2))
                rh = max(4, min(64, sh // 2))
                x0 = max(0, (sw - rw) // 2)
                y0 = max(0, (sh - rh) // 2)
                roi_batch = camera.capture(
                    frames=1, flush_first=True, roi_px=(x0, y0, rw, rh), subtract_dark=False
                )
                roi_ok = tuple(roi_batch.adu_u16.shape) == (rh, rw)
                checks.append(
                    _check_entry(
                        "camera_roi_crop_contract",
                        "camera",
                        roi_ok,
                        (
                            f"ROI ({x0},{y0},{rw},{rh}) returned exact shape {tuple(roi_batch.adu_u16.shape)}."
                            if roi_ok
                            else f"ROI ({x0},{y0},{rw},{rh}) returned shape {tuple(roi_batch.adu_u16.shape)}, expected {(rh, rw)}."
                        ),
                        metrics={"roi_px": [x0, y0, rw, rh], "actual_shape": list(roi_batch.adu_u16.shape)},
                    )
                )
            except Exception as exc:
                checks.append(
                    _check_entry("camera_roi_crop_contract", "camera", False, f"ROI capture failed: {exc}")
                )

            # Dark-frame exposure-match guard check
            saved_dark_frame = getattr(camera, "_dark_frame", None)
            saved_dark_meta = getattr(camera, "_dark_meta", None)
            saved_dark_copy = saved_dark_frame.copy() if saved_dark_frame is not None else None
            try:
                base_exp = float(camera.get_info().exposure_ms)
                camera.capture_dark_frame(frames=2)
                sub_ok = camera.capture(frames=1, flush_first=True, subtract_dark=True).dark_subtracted
                guard_triggered = False
                camera.configure(exposure_ms=base_exp * 2.0, auto_exposure=False)
                try:
                    camera.capture(frames=1, flush_first=True, subtract_dark=True)
                except RuntimeError:
                    guard_triggered = True
                dark_ok = bool(sub_ok and guard_triggered)
                checks.append(
                    _check_entry(
                        "camera_dark_frame_lock_guard",
                        "camera",
                        dark_ok,
                        (
                            "Dark frame subtraction succeeded at matching exposure and rejected mismatched exposure."
                            if dark_ok
                            else f"Dark frame guard check failed (sub_ok={sub_ok}, guard_triggered={guard_triggered})."
                        ),
                        metrics={"subtract_at_match": bool(sub_ok), "mismatch_rejected": bool(guard_triggered)},
                    )
                )
            except Exception as exc:
                checks.append(
                    _check_entry("camera_dark_frame_lock_guard", "camera", False, f"Dark frame check failed: {exc}")
                )
            finally:
                try:
                    if orig_exp is not None:
                        camera.configure(
                            exposure_ms=orig_exp,
                            auto_exposure=False,
                            roi_px=orig_roi,
                            clear_roi=(orig_roi is None),
                        )
                    if saved_dark_copy is not None and orig_dark_present:
                        camera._dark_frame = saved_dark_copy  # type: ignore[attr-defined]
                        camera._dark_meta = saved_dark_meta  # type: ignore[attr-defined]
                        camera.get_info()
                    else:
                        camera.clear_dark_frame()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # 3. Coupled SLM -> Camera Sync Smoke Check (optional live_smoke=True)
    # ------------------------------------------------------------------
    if live_smoke and slm is not None and camera is not None:
        ny, nx = slm.shape
        zeros = np.zeros((ny, nx), dtype=np.float64)
        try:
            slm.set_phase_rad(zeros, settle=True)
            b0 = camera.capture(
                frames=2,
                flush_first=True,
                roi_px=smoke_roi_px,
                subtract_dark=False,
                applied_slm_revision=slm.revision,
            )
            tilt_phase = _make_blazed_tilt_phase(slm, smoke_tilt_mrad, 0.0)
            slm.set_phase_rad(tilt_phase, settle=True)
            b1 = camera.capture(
                frames=2,
                flush_first=True,
                roi_px=smoke_roi_px,
                subtract_dark=False,
                applied_slm_revision=slm.revision,
            )
            cx0, cy0, tot0 = _compute_centroid_px(b0.mean_adu)
            cx1, cy1, tot1 = _compute_centroid_px(b1.mean_adu)
            shift_px = math.hypot(cx1 - cx0, cy1 - cy0)
            max_abs_diff = float(np.max(np.abs(b1.mean_adu - b0.mean_adu)))
            noise_floor = max(3.0 * max(b0.temporal_noise_median, b1.temporal_noise_median), 1.0)
            roi_saturated = bool(smoke_roi_px is not None and (b0.is_saturated or b1.is_saturated))
            responded = shift_px >= min_shift_px or max_abs_diff > noise_floor
            smoke_ok = responded and not roi_saturated

            if roi_saturated:
                detail = (
                    f"Signal ROI saturated during live smoke (peaks={b0.raw_peak_adu},{b1.raw_peak_adu}/{b0.max_adu}); "
                    "add ND attenuation or lower exposure before closed-loop calibration."
                )
                sev = "error"
            elif responded:
                sat_note = (
                    " (note: full-sensor peak hit saturation — likely 0th order; pass signal --roi for strict check)"
                    if (smoke_roi_px is None and (b0.is_saturated or b1.is_saturated))
                    else ""
                )
                detail = (
                    f"SLM {smoke_tilt_mrad:g} mrad grating produced centroid shift={shift_px:.2f} px "
                    f"(max_diff={max_abs_diff:.1f} ADU){sat_note}."
                )
                sev = "warning" if (smoke_roi_px is None and (b0.is_saturated or b1.is_saturated)) else "info"
            else:
                detail = (
                    f"Camera image did not respond to {smoke_tilt_mrad:g} mrad SLM grating "
                    f"(shift={shift_px:.3f} px, max_diff={max_abs_diff:.2f} ADU <= noise={noise_floor:.2f}). "
                    "Verify laser illuminates SLM, settle_time_ms is adequate, and camera.flush() discards stale frames."
                )
                sev = "error"

            checks.append(
                _check_entry(
                    "coupled_slm_camera_sync",
                    "coupled",
                    smoke_ok,
                    detail,
                    severity=sev,
                    metrics={
                        "tilt_mrad": float(smoke_tilt_mrad),
                        "centroid_base_px": [round(cx0, 3), round(cy0, 3)],
                        "centroid_tilted_px": [round(cx1, 3), round(cy1, 3)],
                        "centroid_shift_px": round(shift_px, 4),
                        "max_abs_diff_adu": round(max_abs_diff, 3),
                        "raw_peak_base_adu": int(b0.raw_peak_adu),
                        "raw_peak_tilted_adu": int(b1.raw_peak_adu),
                        "signal_mass_base": round(tot0, 2),
                        "signal_mass_tilted": round(tot1, 2),
                        "roi_px": list(smoke_roi_px) if smoke_roi_px is not None else None,
                    },
                )
            )
        except Exception as exc:
            checks.append(
                _check_entry("coupled_slm_camera_sync", "coupled", False, f"Coupled smoke test failed: {exc}")
            )
        finally:
            try:
                slm.set_phase_rad(zeros, settle=True)
            except Exception:
                pass

    passed = sum(1 for c in checks if c["passed"])
    failed = sum(1 for c in checks if not c["passed"])
    warnings = sum(1 for c in checks if c["passed"] and c["severity"] == "warning")
    ok = failed == 0
    return {
        "ok": ok,
        "passed": passed,
        "failed": failed,
        "warnings": warnings,
        "slm_info": slm_info_dict,
        "camera_info": cam_info_dict,
        "checks": checks,
        "summary": (
            f"PASS ({passed}/{len(checks)} checks passed, {warnings} warnings)"
            if ok
            else f"FAIL ({failed} failed, {passed} passed)"
        ),
    }


def selftest_from_specs(
    *,
    slm_spec: str | None = None,
    camera_spec: str | None = None,
    slm_kwargs: dict[str, Any] | None = None,
    camera_kwargs: dict[str, Any] | None = None,
    live_smoke: bool = False,
    smoke_tilt_mrad: float = 2.0,
    smoke_roi_px: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Instantiate SLM/Camera adapters from driver specs and execute :func:`run_hardware_selftest`."""
    slm_ad: SLMHardwareAdapter | None = None
    cam_ad: CameraHardwareAdapter | None = None
    try:
        if slm_spec:
            slm_ad = create_slm_adapter(slm_spec, **(slm_kwargs or {}))
        if camera_spec:
            ckw = dict(camera_kwargs or {})
            if (
                camera_spec.strip().lower() == "mock"
                and isinstance(slm_ad, InMemoryMockSLMAdapter)
                and "coupled_slm" not in ckw
            ):
                ckw["coupled_slm"] = slm_ad
            cam_ad = create_camera_adapter(camera_spec, **ckw)
        return run_hardware_selftest(
            slm=slm_ad,
            camera=cam_ad,
            live_smoke=live_smoke,
            smoke_tilt_mrad=smoke_tilt_mrad,
            smoke_roi_px=smoke_roi_px,
        )
    finally:
        if cam_ad is not None:
            try:
                cam_ad.close()
            except Exception:
                pass
        if slm_ad is not None:
            try:
                slm_ad.close()
            except Exception:
                pass
