"""Camera sensor physical imaging simulation: pixel sampling, photon shot/readout noise, ADC saturation & measurement bias."""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from optilab.cad.constraints import OpticalBenchAssembly
from optilab.sim.tolerance import _trace_perturbed_trial, normalize_error_spec


def simulate_camera_capture(
    assembly: OpticalBenchAssembly,
    error_specs: dict[str, dict[str, float]] | None = None,
    grid_size: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate realistic 2D camera sensor ADU image and apparent beam measurement biases."""
    segments = assembly.trace_optical_axis()
    if not segments:
        return {"has_beam": False, "reason": "No optical beam segments."}

    target_id = segments[-1].to_node_id
    target_node = assembly.nodes[target_id]
    if target_node.kind != "camera":
        # Still allow evaluating end plane using fallback sensor defaults if end node is not a camera
        cam_params = {
            "aperture_radius_mm": float(target_node.params.get("aperture_radius_mm", 5.0)),
            "pixel_pitch_um": 3.45,
            "bit_depth": 12.0,
            "exposure_gain": 1.0,
            "read_noise_e": 3.0,
            "full_well_ke": 10.0,
            "binning": 1.0,
        }
    else:
        p = target_node.params
        cam_params = {
            "aperture_radius_mm": float(p.get("aperture_radius_mm", 5.0)),
            "pixel_pitch_um": float(p.get("pixel_pitch_um", 3.45)),
            "bit_depth": float(p.get("bit_depth", 12.0)),
            "exposure_gain": float(p.get("exposure_gain", 1.0)),
            "read_noise_e": float(p.get("read_noise_e", 3.0)),
            "full_well_ke": float(p.get("full_well_ke", 10.0)),
            "binning": float(p.get("binning", 1.0)),
        }

    clean_specs = {
        nid: normalize_error_spec((error_specs or {}).get(nid))
        for nid in assembly.nodes
    }
    trace = _trace_perturbed_trial(assembly, clean_specs, sample_points_per_segment=4)
    cx = trace.target_cx_mm
    cy = trace.target_cy_mm
    wx = max(trace.target_wx_mm, 1e-4)
    wy = max(trace.target_wy_mm, 1e-4)

    ap_r_mm = max(cam_params["aperture_radius_mm"], 0.1)
    base_pitch_um = max(cam_params["pixel_pitch_um"], 0.5)
    binning = max(1, int(round(cam_params["binning"])))
    eff_pitch_um = base_pitch_um * binning
    eff_pitch_mm = eff_pitch_um * 1e-3

    bit_depth = max(6, min(16, int(round(cam_params["bit_depth"]))))
    max_adu = (1 << bit_depth) - 1
    full_well_e = max(500.0, cam_params["full_well_ke"] * 1000.0)
    read_noise_e = max(0.0, cam_params["read_noise_e"])
    exposure_gain = max(0.01, cam_params["exposure_gain"])

    # Determine physical ROI window on sensor: cover spot (+/- 3.5*w) + bias, quantized to integer sensor pixels
    n_px = max(32, min(128, int(grid_size)))
    desired_half_fov_mm = min(
        ap_r_mm,
        max(0.25, 3.6 * max(wx, wy) + max(abs(cx), abs(cy))),
    )
    px_per_pixel_step = max(1, int(math.ceil((2.0 * desired_half_fov_mm) / (n_px * eff_pitch_mm))))
    sample_pitch_mm = eff_pitch_mm * px_per_pixel_step
    half_fov_mm = 0.5 * n_px * sample_pitch_mm

    coords = (np.arange(n_px, dtype=np.float64) - 0.5 * (n_px - 1)) * sample_pitch_mm
    X, Y = np.meshgrid(coords, coords, indexing="xy")

    # Pixel footprint integration approx (2x2 sub-pixel quadrature per pixel)
    sub_offsets = (-0.25 * eff_pitch_mm, 0.25 * eff_pitch_mm)
    I_rel = np.zeros((n_px, n_px), dtype=np.float64)
    for ox in sub_offsets:
        for oy in sub_offsets:
            Xs = X + ox
            Ys = Y + oy
            I_sub = np.exp(-2.0 * (((Xs - cx) / wx) ** 2 + ((Ys - cy) / wy) ** 2))
            I_rel += 0.25 * I_sub

    # Aperture boundary mask
    in_ap = (np.abs(X) <= ap_r_mm) & (np.abs(Y) <= ap_r_mm)
    I_rel = I_rel * in_ap.astype(np.float64)

    # Physical intensity scale: reference collimated 0.5mm beam at gain=1 fills ~75% of full well.
    # Tighter focusing (smaller wx*wy) increases energy density ~ 1/(wx*wy), naturally inducing saturation if gain isn't lowered;
    # capped gently in signal scaling so default views remain well-scaled while preserving physical trend.
    ref_area = 0.5 * 0.5
    spot_area = max(wx * wy, 1e-4)
    density_boost = min(8.0, max(0.15, math.sqrt(ref_area / spot_area)))
    electrons_clean = exposure_gain * (0.65 * full_well_e) * density_boost * I_rel

    rng = np.random.default_rng(seed)
    electrons_shot = rng.poisson(np.clip(electrons_clean, 0.0, 1e9)).astype(np.float64)
    electrons_noisy = electrons_shot + rng.normal(0.0, read_noise_e, size=electrons_shot.shape)
    electrons_clipped = np.clip(electrons_noisy, 0.0, full_well_e)

    adu_img = np.clip(
        np.round((electrons_clipped / full_well_e) * max_adu),
        0,
        max_adu,
    ).astype(np.int32)

    # Measurements from quantized/noisy/saturated ADU frame
    saturated_mask = adu_img >= max_adu
    saturated_pixels = int(np.sum(saturated_mask))
    total_adu = float(np.sum(adu_img))
    if total_adu > 0.0:
        meas_cx = float(np.sum(adu_img * X) / total_adu)
        meas_cy = float(np.sum(adu_img * Y) / total_adu)
        var_x = float(np.sum(adu_img * ((X - meas_cx) ** 2)) / total_adu)
        var_y = float(np.sum(adu_img * ((Y - meas_cy) ** 2)) / total_adu)
        # D4sigma-equivalent 1/e^2 radius: w = 2 * sigma
        meas_wx = 2.0 * math.sqrt(max(var_x, 0.0))
        meas_wy = 2.0 * math.sqrt(max(var_y, 0.0))
    else:
        meas_cx, meas_cy, meas_wx, meas_wy = 0.0, 0.0, 0.0, 0.0

    # Background noise estimation from outer 3-pixel border
    border_vals = np.concatenate([
        adu_img[:3, :].ravel(),
        adu_img[-3:, :].ravel(),
        adu_img[:, :3].ravel(),
        adu_img[:, -3:].ravel(),
    ]).astype(np.float64)
    bg_std = max(float(np.std(border_vals)), 1e-6)
    peak_adu = int(np.max(adu_img))
    snr_db = 20.0 * math.log10(max(peak_adu, 1) / bg_std)

    # Center horizontal 1D slice through beam center
    cy_idx = int(np.argmin(np.abs(coords - cy)))
    slice_x_adu = adu_img[cy_idx, :].tolist()
    slice_x_ideal = (electrons_clean[cy_idx, :] / full_well_e * max_adu).tolist()

    spot_diameter_px = (2.0 * min(wx, wy) * 1000.0) / eff_pitch_um
    under_sampled = spot_diameter_px < 3.0

    return {
        "has_beam": True,
        "target_node_id": target_id,
        "is_camera": target_node.kind == "camera",
        "sensor": {
            "aperture_radius_mm": round(ap_r_mm, 3),
            "pixel_pitch_um": round(base_pitch_um, 2),
            "effective_pitch_um": round(eff_pitch_um, 2),
            "binning": binning,
            "bit_depth": bit_depth,
            "max_adu": max_adu,
            "exposure_gain": round(exposure_gain, 3),
            "read_noise_e": round(read_noise_e, 2),
            "full_well_ke": round(full_well_e / 1000.0, 2),
            "fov_mm": round(2.0 * half_fov_mm, 4),
            "grid_size": n_px,
            "pixel_stride": px_per_pixel_step,
        },
        "truth": {
            "cx_mm": round(cx, 5),
            "cy_mm": round(cy, 5),
            "wx_mm": round(wx, 5),
            "wy_mm": round(wy, 5),
            "spot_diameter_px": round(spot_diameter_px, 2),
        },
        "measured": {
            "cx_mm": round(meas_cx, 5),
            "cy_mm": round(meas_cy, 5),
            "centroid_err_mm": round(math.hypot(meas_cx - cx, meas_cy - cy), 5),
            "wx_mm": round(meas_wx, 5),
            "wy_mm": round(meas_wy, 5),
            "peak_adu": peak_adu,
            "saturated_pixels": saturated_pixels,
            "is_saturated": saturated_pixels > 0,
            "under_sampled": under_sampled,
            "snr_db": round(snr_db, 2),
        },
        "image_adu": adu_img.tolist(),
        "slice_x": {
            "coords_mm": np.round(coords, 4).tolist(),
            "adu": slice_x_adu,
            "ideal_unclipped_adu": [round(float(v), 2) for v in slice_x_ideal],
        },
    }
