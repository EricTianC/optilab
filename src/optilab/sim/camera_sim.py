"""Camera sensor physical imaging simulation: WOI, equal-pixel full-sensor, overview, noise, and saturation."""

from __future__ import annotations

import math
from typing import Any, Literal
import numpy as np
from scipy.special import erf

from optilab.cad.constraints import OpticalBenchAssembly
from optilab.sim.tolerance import _trace_perturbed_trial, normalize_error_spec


CameraViewMode = Literal["auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi"]
PLANCK_H_C_J_MM = 6.62607015e-34 * 2.99792458e8 * 1e3  # h*c in J*mm
INLINE_IMAGE_PIXEL_LIMIT = 262_144  # 512 x 512 JSON threshold


def _eval_sensor_grid(
    coords_x: np.ndarray,
    coords_y: np.ndarray,
    step_x_mm: float,
    step_y_mm: float,
    eff_pitch_mm: float,
    cx: float,
    cy: float,
    wx: float,
    wy: float,
    half_w_mm: float,
    half_h_mm: float,
    exposure_gain: float,
    full_well_e: float,
    read_noise_e: float,
    max_adu: int,
    seed: int,
    preserve_subpixel_peak: bool = True,
    total_incident_electrons: float = 2.0e8,
    dark_e: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D sensor ADU image (uint16) and ideal unclipped ADU slice at cy from physical photoelectrons."""
    half_p = 0.5 * eff_pitch_mm
    sqrt2 = math.sqrt(2.0)

    if preserve_subpixel_peak and step_x_mm > eff_pitch_mm:
        hx = max(0.0, 0.5 * step_x_mm - half_p)
        x_eval = np.clip(cx, coords_x - hx, coords_x + hx)
    else:
        x_eval = coords_x

    if preserve_subpixel_peak and step_y_mm > eff_pitch_mm:
        hy = max(0.0, 0.5 * step_y_mm - half_p)
        y_eval = np.clip(cy, coords_y - hy, coords_y + hy)
    else:
        y_eval = coords_y

    in_x = (np.abs(coords_x) <= half_w_mm + 1e-12).astype(np.float64)
    in_y = (np.abs(coords_y) <= half_h_mm + 1e-12).astype(np.float64)

    fx_1d = 0.5 * (
        erf(sqrt2 * (x_eval + half_p - cx) / wx) - erf(sqrt2 * (x_eval - half_p - cx) / wx)
    ) * in_x
    fy_1d = 0.5 * (
        erf(sqrt2 * (y_eval + half_p - cy) / wy) - erf(sqrt2 * (y_eval - half_p - cy) / wy)
    ) * in_y

    cy_idx = int(np.argmin(np.abs(coords_y - cy)))
    slice_clean_e = total_incident_electrons * float(fy_1d[cy_idx]) * fx_1d + dark_e
    slice_ideal_adu = (slice_clean_e * exposure_gain / full_well_e) * max_adu

    rng = np.random.default_rng(seed)
    n_total = len(coords_x) * len(coords_y)
    if n_total > INLINE_IMAGE_PIXEL_LIMIT:
        buf = np.outer(fy_1d.astype(np.float32), fx_1d.astype(np.float32))
        buf *= np.float32(total_incident_electrons)
        if dark_e > 0.0:
            buf += np.float32(dark_e)
        noise = rng.standard_normal(size=buf.shape, dtype=np.float32)
        noise *= np.sqrt(np.maximum(buf, np.float32(0.0)) + np.float32(read_noise_e ** 2))
        buf += noise
        eff_sat_e = min(float(full_well_e), float(full_well_e) / max(exposure_gain, 1e-6))
        np.clip(buf, 0.0, eff_sat_e, out=buf)
        buf *= np.float32((exposure_gain * max_adu) / full_well_e)
        np.rint(buf, out=buf)
        adu_img = buf.astype(np.uint16)
        return adu_img, slice_ideal_adu

    f_rel = np.outer(fy_1d, fx_1d)
    electrons_clean = total_incident_electrons * f_rel + dark_e
    electrons_shot = rng.poisson(np.clip(electrons_clean, 0.0, 1e12)).astype(np.float64)
    electrons_noisy = electrons_shot + rng.normal(0.0, read_noise_e, size=electrons_shot.shape)
    electrons_fw = np.clip(electrons_noisy, 0.0, full_well_e)
    adu_img = np.clip(
        np.round((electrons_fw * exposure_gain / full_well_e) * max_adu),
        0,
        max_adu,
    ).astype(np.uint16)
    return adu_img, slice_ideal_adu


def _eval_diffraction_grid(
    compiled: Any,
    intensity: Any,
    coords_x: np.ndarray,
    coords_y: np.ndarray,
    step_x_mm: float,
    step_y_mm: float,
    eff_pitch_mm: float,
    cy_nom: float,
    half_w_mm: float,
    half_h_mm: float,
    exposure_gain: float,
    full_well_e: float,
    read_noise_e: float,
    max_adu: int,
    seed: int,
    total_source_electrons: float = 2.0e8,
    dark_e: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Tier-3 PyTorch BL-ASM / Scaled-FrFT irradiance onto (coords_y, coords_x) and apply physical sensor radiometry."""
    nx = len(coords_x)
    ny = len(coords_y)
    pixel_area_mm2 = eff_pitch_mm * eff_pitch_mm

    in_x = (np.abs(coords_x) <= half_w_mm + 1e-12).astype(np.float32)
    in_y = (np.abs(coords_y) <= half_h_mm + 1e-12).astype(np.float32)

    if nx * ny > INLINE_IMAGE_PIXEL_LIMIT:
        buf = np.empty((ny, nx), dtype=np.float32)
        chunk = 256
        for y0 in range(0, ny, chunk):
            y1 = min(ny, y0 + chunk)
            sub = compiled.sample_intensity_on_coords(
                coords_x,
                coords_y[y0:y1],
                intensity=intensity,
                step_x_mm=step_x_mm,
                step_y_mm=step_y_mm,
                preserve_subpixel_peak=True,
            ).astype(np.float32)
            sub *= np.float32(pixel_area_mm2)
            np.minimum(sub, np.float32(1.0), out=sub)
            sub *= in_x[None, :]
            sub *= in_y[y0:y1, None]
            sub *= np.float32(total_source_electrons)
            if dark_e > 0.0:
                sub += np.float32(dark_e)
            buf[y0:y1, :] = sub
        cy_idx = int(np.argmin(np.abs(coords_y - cy_nom)))
        slice_ideal_adu = (buf[cy_idx, :].astype(np.float64) * exposure_gain / full_well_e) * max_adu
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(size=buf.shape, dtype=np.float32)
        noise *= np.sqrt(np.maximum(buf, np.float32(0.0)) + np.float32(read_noise_e ** 2))
        buf += noise
        eff_sat_e = min(float(full_well_e), float(full_well_e) / max(exposure_gain, 1e-6))
        np.clip(buf, 0.0, eff_sat_e, out=buf)
        buf *= np.float32((exposure_gain * max_adu) / full_well_e)
        np.rint(buf, out=buf)
        return buf.astype(np.uint16), slice_ideal_adu

    sampled = compiled.sample_intensity_on_coords(
        coords_x,
        coords_y,
        intensity=intensity,
        step_x_mm=step_x_mm,
        step_y_mm=step_y_mm,
        preserve_subpixel_peak=True,
    )
    frac_grid = np.minimum(1.0, sampled * pixel_area_mm2) * np.outer(in_y.astype(np.float64), in_x.astype(np.float64))
    electrons_clean = total_source_electrons * frac_grid + dark_e
    cy_idx = int(np.argmin(np.abs(coords_y - cy_nom)))
    slice_ideal_adu = (electrons_clean[cy_idx, :] * exposure_gain / full_well_e) * max_adu

    rng = np.random.default_rng(seed)
    electrons_shot = rng.poisson(np.clip(electrons_clean, 0.0, 1e12)).astype(np.float64)
    electrons_noisy = electrons_shot + rng.normal(0.0, read_noise_e, size=electrons_shot.shape)
    electrons_fw = np.clip(electrons_noisy, 0.0, full_well_e)
    adu_img = np.clip(np.round((electrons_fw * exposure_gain / full_well_e) * max_adu), 0, max_adu).astype(np.uint16)
    return adu_img, slice_ideal_adu


def _compute_moments_1d(
    m_adu: np.ndarray, coords_x: np.ndarray, coords_y: np.ndarray, max_adu: int
) -> tuple[float, float, float, float, int, int, float]:
    """Compute exact centroid, D4sigma width, peak, saturated count, and SNR without meshgrid allocation."""
    row_sum = m_adu.sum(axis=1, dtype=np.float64)
    col_sum = m_adu.sum(axis=0, dtype=np.float64)
    total_adu = float(col_sum.sum())
    if total_adu > 0.0:
        meas_cx = float(np.dot(col_sum, coords_x) / total_adu)
        meas_cy = float(np.dot(row_sum, coords_y) / total_adu)
        var_x = float(np.dot(col_sum, (coords_x - meas_cx) ** 2) / total_adu)
        var_y = float(np.dot(row_sum, (coords_y - meas_cy) ** 2) / total_adu)
        meas_wx = 2.0 * math.sqrt(max(var_x, 0.0))
        meas_wy = 2.0 * math.sqrt(max(var_y, 0.0))
    else:
        meas_cx, meas_cy, meas_wx, meas_wy = 0.0, 0.0, 0.0, 0.0

    b_rows = min(3, m_adu.shape[0])
    b_cols = min(3, m_adu.shape[1])
    border_vals = np.concatenate([
        m_adu[:b_rows, :].ravel(),
        m_adu[-b_rows:, :].ravel(),
        m_adu[:, :b_cols].ravel(),
        m_adu[:, -b_cols:].ravel(),
    ]).astype(np.float64)
    bg_std = max(float(np.std(border_vals)), 1e-6)
    peak_adu = int(np.max(m_adu))
    saturated_pixels = int(np.sum(m_adu >= max_adu))
    snr_db = 20.0 * math.log10(max(peak_adu, 1) / bg_std)
    return meas_cx, meas_cy, meas_wx, meas_wy, peak_adu, saturated_pixels, snr_db


def simulate_camera_capture(
    assembly: OpticalBenchAssembly,
    error_specs: dict[str, dict[str, float]] | None = None,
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
    """Simulate 2D camera sensor ADU image in WOI, full-sensor, 1:1, or ROI modes."""
    has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
    segments = assembly.trace_optical_axis() if has_laser else []
    if not segments:
        return {"has_beam": False, "reason": "No laser source or optical beam segments."}

    reached_ids = {s.to_node_id for s in segments}
    if target_node_id is not None and target_node_id in reached_ids:
        target_id = target_node_id
    else:
        cam_seg = next((s for s in segments if assembly.nodes[s.to_node_id].kind == "camera"), None)
        target_id = cam_seg.to_node_id if cam_seg is not None else segments[-1].to_node_id
    target_node = assembly.nodes[target_id]

    if target_node.kind != "camera":
        ap_def = float(target_node.params.get("aperture_radius_mm", 5.0))
        cam_params = {
            "aperture_radius_mm": ap_def,
            "sensor_width_mm": 2.0 * ap_def,
            "sensor_height_mm": 2.0 * ap_def,
            "pixel_pitch_um": 3.45,
            "bit_depth": 12.0,
            "exposure_gain": 1.0,
            "exposure_ms": 0.12,
            "quantum_efficiency": 0.55,
            "nd_od": 4.0,
            "dark_current_e_per_s": 2.0,
            "read_noise_e": 3.0,
            "full_well_ke": 10.0,
            "binning": 1.0,
        }
    else:
        p = target_node.params
        ap_def = float(p.get("aperture_radius_mm", 5.0))
        cam_params = {
            "aperture_radius_mm": ap_def,
            "sensor_width_mm": float(p.get("sensor_width_mm", 2.0 * ap_def)),
            "sensor_height_mm": float(p.get("sensor_height_mm", 2.0 * ap_def)),
            "pixel_pitch_um": float(p.get("pixel_pitch_um", 3.45)),
            "bit_depth": float(p.get("bit_depth", 12.0)),
            "exposure_gain": float(p.get("exposure_gain", 1.0)),
            "exposure_ms": float(p.get("exposure_ms", 0.12)),
            "quantum_efficiency": float(p.get("quantum_efficiency", 0.55)),
            "nd_od": float(p.get("nd_od", 4.0)),
            "dark_current_e_per_s": float(p.get("dark_current_e_per_s", 2.0)),
            "read_noise_e": float(p.get("read_noise_e", 3.0)),
            "full_well_ke": float(p.get("full_well_ke", 10.0)),
            "binning": float(p.get("binning", 1.0)),
        }

    clean_specs = {
        nid: normalize_error_spec((error_specs or {}).get(nid))
        for nid in assembly.nodes
    }
    trace = _trace_perturbed_trial(assembly, clean_specs, sample_points_per_segment=4, target_node_id=target_id)
    cx = trace.target_cx_mm
    cy = trace.target_cy_mm
    wx = max(trace.target_wx_mm, 1e-4)
    wy = max(trace.target_wy_mm, 1e-4)
    laser_node = assembly.nodes[trace.chain_segments[0].from_node_id]
    wavelength_mm = float(laser_node.params.get("wavelength_nm", 632.8)) * 1e-6
    source_power_mw = max(float(laser_node.params.get("power_mw", 10.0)), 1e-6)
    branch_power = float(trace.chain_segments[-1].branch_power)
    incident_power_mw = source_power_mw * branch_power
    peak_irradiance_mw_per_mm2 = (2.0 * incident_power_mw) / (math.pi * max(wx * wy, 1e-8))
    sensor_w_mm = max(0.5, cam_params["sensor_width_mm"])
    sensor_h_mm = max(0.5, cam_params["sensor_height_mm"])
    half_w_mm = 0.5 * sensor_w_mm
    half_h_mm = 0.5 * sensor_h_mm
    ap_r_mm = max(cam_params["aperture_radius_mm"], 0.1)

    base_pitch_um = max(cam_params["pixel_pitch_um"], 0.5)
    binning = max(1, int(round(cam_params["binning"])))
    eff_pitch_um = base_pitch_um * binning
    eff_pitch_mm = eff_pitch_um * 1e-3

    sensor_res_x = max(1, int(round((sensor_w_mm * 1000.0) / eff_pitch_um)))
    sensor_res_y = max(1, int(round((sensor_h_mm * 1000.0) / eff_pitch_um)))

    bit_depth = max(6, min(16, int(round(cam_params["bit_depth"]))))
    max_adu = (1 << bit_depth) - 1
    full_well_e = max(500.0, cam_params["full_well_ke"] * 1000.0)
    read_noise_e = max(0.0, cam_params["read_noise_e"])
    exposure_gain = max(0.01, cam_params["exposure_gain"])
    exposure_ms = max(0.001, cam_params["exposure_ms"])
    quantum_efficiency = max(0.01, min(1.0, cam_params["quantum_efficiency"]))
    nd_od = max(0.0, cam_params["nd_od"])
    dark_current_e_per_s = max(0.0, cam_params["dark_current_e_per_s"])
    attenuation = 10.0 ** (-nd_od)
    exposure_s = exposure_ms * 1e-3
    photon_energy_j = PLANCK_H_C_J_MM / max(wavelength_mm, 1e-6)
    dark_e = dark_current_e_per_s * exposure_s
    total_source_electrons = ((source_power_mw * 1e-3) * attenuation * exposure_s / photon_energy_j) * quantum_efficiency
    total_incident_electrons = total_source_electrons * branch_power

    max_n = max(32, min(512, int(grid_size)))
    ds = max(1, min(256, int(downsample)))
    woi_px_bounds = [0, 0, sensor_res_x, sensor_res_y]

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
        woi_px_bounds = [px0, py0, px1, py1]
        nx = max(1, math.ceil((px1 - px0) / ds))
        ny = max(1, math.ceil((py1 - py0) / ds))
        if nx * ny > 25_000_000:
            raise ValueError(f"Requested WOI grid {nx}x{ny} ({nx * ny} px) exceeds 25 MP limit.")
        step_x_mm = step_y_mm = ds * eff_pitch_mm
        x_start = (-0.5 * (sensor_res_x - 1) + px0 + 0.5 * (ds - 1)) * eff_pitch_mm
        y_start = (-0.5 * (sensor_res_y - 1) + py0 + 0.5 * (ds - 1)) * eff_pitch_mm
        coords_x = x_start + np.arange(nx, dtype=np.float64) * step_x_mm
        coords_y = y_start + np.arange(ny, dtype=np.float64) * step_y_mm
        fov_x_mm = nx * step_x_mm
        fov_y_mm = ny * step_y_mm
        rcx = float(0.5 * (coords_x[0] + coords_x[-1]))
        rcy = float(0.5 * (coords_y[0] + coords_y[-1]))
    elif view_mode == "full_sensor":
        if sensor_w_mm >= sensor_h_mm:
            nx = min(max_n, sensor_res_x)
            ny = min(sensor_res_y, max(1, int(round(nx * (sensor_h_mm / sensor_w_mm)))))
        else:
            ny = min(max_n, sensor_res_y)
            nx = min(sensor_res_x, max(1, int(round(ny * (sensor_w_mm / sensor_h_mm)))))
        step_x_mm = eff_pitch_mm if nx == sensor_res_x else (sensor_w_mm / nx)
        step_y_mm = eff_pitch_mm if ny == sensor_res_y else (sensor_h_mm / ny)
        fov_x_mm = nx * step_x_mm
        fov_y_mm = ny * step_y_mm
        rcx, rcy = 0.0, 0.0
        coords_x = rcx + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step_x_mm
        coords_y = rcy + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step_y_mm
    elif view_mode == "pixel_1to1":
        nx = min(max_n, sensor_res_x)
        ny = min(max_n, sensor_res_y)
        step_x_mm = step_y_mm = eff_pitch_mm
        fov_x_mm = nx * eff_pitch_mm
        fov_y_mm = ny * eff_pitch_mm
        if abs(cx) <= half_w_mm and abs(cy) <= half_h_mm:
            rcx = round(cx / eff_pitch_mm) * eff_pitch_mm
            rcy = round(cy / eff_pitch_mm) * eff_pitch_mm
        else:
            rcx, rcy = 0.0, 0.0
        coords_x = rcx + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step_x_mm
        coords_y = rcy + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step_y_mm
    elif view_mode == "custom_fov" and custom_fov_mm is not None and custom_fov_mm > 0.0:
        nx = ny = max_n
        target_fov = min(max(sensor_w_mm, sensor_h_mm) * 1.5, max(12.0 * eff_pitch_mm, float(custom_fov_mm)))
        step_x_mm = step_y_mm = max(eff_pitch_mm, target_fov / nx)
        fov_x_mm = fov_y_mm = nx * step_x_mm
        rcx, rcy = float(roi_center_mm[0]), float(roi_center_mm[1])
        coords_x = rcx + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step_x_mm
        coords_y = rcy + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step_y_mm
    else:
        nx = ny = max_n
        desired_half_fov = min(
            max(half_w_mm, half_h_mm),
            max(12.0 * eff_pitch_mm, 4.0 * max(wx, wy) + max(abs(cx), abs(cy))),
        )
        stride = max(1, int(math.ceil((2.0 * desired_half_fov) / (nx * eff_pitch_mm))))
        step_x_mm = step_y_mm = eff_pitch_mm * stride
        fov_x_mm = fov_y_mm = nx * step_x_mm
        rcx, rcy = 0.0, 0.0
        coords_x = rcx + (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step_x_mm
        coords_y = rcy + (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step_y_mm

    compiled_wavefront = None
    stokes: dict[str, float] | None = None
    sim_warnings: list[str] = []
    if physics_engine == "diffraction":
        from torch import no_grad

        from optilab.twin.bench_twin import compile_bench_wavefront

        compiled_wavefront = compile_bench_wavefront(
            assembly,
            error_specs=clean_specs,
            nx=max(128, min(192, max_n)),
            device="auto",
            target_node_id=target_id,
        )
        sim_warnings.extend(compiled_wavefront.sampling_warnings)
        # Reuse the detector wavefield and its intensity even for tiled sensor readout.
        with no_grad():
            field = compiled_wavefront.forward_field()
            intensity = compiled_wavefront.detector_intensity(field)
            stokes = compiled_wavefront.detector_stokes(field)
        adu_img, slice_x_ideal = _eval_diffraction_grid(
            compiled=compiled_wavefront,
            intensity=intensity,
            coords_x=coords_x,
            coords_y=coords_y,
            step_x_mm=step_x_mm,
            step_y_mm=step_y_mm,
            eff_pitch_mm=eff_pitch_mm,
            cy_nom=cy,
            half_w_mm=half_w_mm,
            half_h_mm=half_h_mm,
            exposure_gain=exposure_gain,
            full_well_e=full_well_e,
            read_noise_e=read_noise_e,
            max_adu=max_adu,
            seed=seed,
            total_source_electrons=total_source_electrons,
            dark_e=dark_e,
        )
    else:
        adu_img, slice_x_ideal = _eval_sensor_grid(
            coords_x=coords_x,
            coords_y=coords_y,
            step_x_mm=step_x_mm,
            step_y_mm=step_y_mm,
            eff_pitch_mm=eff_pitch_mm,
            cx=cx,
            cy=cy,
            wx=wx,
            wy=wy,
            half_w_mm=half_w_mm,
            half_h_mm=half_h_mm,
            exposure_gain=exposure_gain,
            full_well_e=full_well_e,
            read_noise_e=read_noise_e,
            max_adu=max_adu,
            seed=seed,
            preserve_subpixel_peak=True,
            total_incident_electrons=total_incident_electrons,
            dark_e=dark_e,
        )

    # Always compute compact <= 96x96 full-sensor overview when requested (or in woi mode)
    overview_adu: list[list[int]] | None = None
    if include_overview or view_mode == "woi":
        ov_max = 96
        if sensor_w_mm >= sensor_h_mm:
            ov_nx = min(ov_max, sensor_res_x)
            ov_ny = min(sensor_res_y, max(16, int(round(ov_nx * (sensor_h_mm / sensor_w_mm)))))
        else:
            ov_ny = min(ov_max, sensor_res_y)
            ov_nx = min(sensor_res_x, max(16, int(round(ov_ny * (sensor_w_mm / sensor_h_mm)))))
        ov_step_x = sensor_w_mm / ov_nx
        ov_step_y = sensor_h_mm / ov_ny
        ov_cx = (np.arange(ov_nx, dtype=np.float64) - 0.5 * (ov_nx - 1)) * ov_step_x
        ov_cy = (np.arange(ov_ny, dtype=np.float64) - 0.5 * (ov_ny - 1)) * ov_step_y
        if compiled_wavefront is not None:
            ov_img, _ = _eval_diffraction_grid(
                compiled=compiled_wavefront,
                intensity=intensity,
                coords_x=ov_cx,
                coords_y=ov_cy,
                step_x_mm=ov_step_x,
                step_y_mm=ov_step_y,
                eff_pitch_mm=eff_pitch_mm,
                cy_nom=cy,
                half_w_mm=half_w_mm,
                half_h_mm=half_h_mm,
                exposure_gain=exposure_gain,
                full_well_e=full_well_e,
                read_noise_e=read_noise_e,
                max_adu=max_adu,
                seed=seed,
                total_source_electrons=total_source_electrons,
                dark_e=dark_e,
            )
        else:
            ov_img, _ = _eval_sensor_grid(
                coords_x=ov_cx,
                coords_y=ov_cy,
                step_x_mm=ov_step_x,
                step_y_mm=ov_step_y,
                eff_pitch_mm=eff_pitch_mm,
                cx=cx,
                cy=cy,
                wx=wx,
                wy=wy,
                half_w_mm=half_w_mm,
                half_h_mm=half_h_mm,
                exposure_gain=exposure_gain,
                full_well_e=full_well_e,
                read_noise_e=read_noise_e,
                max_adu=max_adu,
                seed=seed,
                preserve_subpixel_peak=True,
                total_incident_electrons=total_incident_electrons,
                dark_e=dark_e,
            )
        overview_adu = ov_img.tolist()

    # Physical moments: use 1:1 sub-patch around spot if current display grid is coarse AND covers spot
    if (step_x_mm > 1.2 * eff_pitch_mm or step_y_mm > 1.2 * eff_pitch_mm) and (
        coords_x[0] - 0.5 * step_x_mm <= cx <= coords_x[-1] + 0.5 * step_x_mm
        and coords_y[0] - 0.5 * step_y_mm <= cy <= coords_y[-1] + 0.5 * step_y_mm
    ):
        m_n = 64
        m_half = min(max(half_w_mm, half_h_mm), max(12.0 * eff_pitch_mm, 4.0 * max(wx, wy)))
        m_stride = max(1, int(math.ceil((2.0 * m_half) / (m_n * eff_pitch_mm))))
        m_step = eff_pitch_mm * m_stride
        mx = cx + (np.arange(m_n, dtype=np.float64) - 0.5 * (m_n - 1)) * m_step
        my = cy + (np.arange(m_n, dtype=np.float64) - 0.5 * (m_n - 1)) * m_step
        if compiled_wavefront is not None:
            m_adu, _ = _eval_diffraction_grid(
                compiled=compiled_wavefront,
                intensity=intensity,
                coords_x=mx,
                coords_y=my,
                step_x_mm=m_step,
                step_y_mm=m_step,
                eff_pitch_mm=eff_pitch_mm,
                cy_nom=cy,
                half_w_mm=half_w_mm,
                half_h_mm=half_h_mm,
                exposure_gain=exposure_gain,
                full_well_e=full_well_e,
                read_noise_e=read_noise_e,
                max_adu=max_adu,
                seed=seed,
                total_source_electrons=total_source_electrons,
                dark_e=dark_e,
            )
        else:
            m_adu, _ = _eval_sensor_grid(
                coords_x=mx,
                coords_y=my,
                step_x_mm=m_step,
                step_y_mm=m_step,
                eff_pitch_mm=eff_pitch_mm,
                cx=cx,
                cy=cy,
                wx=wx,
                wy=wy,
                half_w_mm=half_w_mm,
                half_h_mm=half_h_mm,
                exposure_gain=exposure_gain,
                full_well_e=full_well_e,
                read_noise_e=read_noise_e,
                max_adu=max_adu,
                seed=seed,
                preserve_subpixel_peak=(min(wx, wy) < 2.0 * m_step),
                total_incident_electrons=total_incident_electrons,
                dark_e=dark_e,
            )
        meas_cx, meas_cy, meas_wx, meas_wy, peak_adu, saturated_pixels, snr_db = _compute_moments_1d(
            m_adu, mx, my, max_adu
        )
        pow_patch = m_adu
        pow_area_ratio = (m_step * m_step) / (eff_pitch_mm * eff_pitch_mm)
    else:
        meas_cx, meas_cy, meas_wx, meas_wy, peak_adu, saturated_pixels, snr_db = _compute_moments_1d(
            adu_img, coords_x, coords_y, max_adu
        )
        pow_patch = adu_img
        pow_area_ratio = (step_x_mm * step_y_mm) / (eff_pitch_mm * eff_pitch_mm)

    b_r = min(3, pow_patch.shape[0])
    b_c = min(3, pow_patch.shape[1])
    border_bg = float(
        np.median(
            np.concatenate(
                [
                    pow_patch[:b_r, :].ravel(),
                    pow_patch[-b_r:, :].ravel(),
                    pow_patch[:, :b_c].ravel(),
                    pow_patch[:, -b_c:].ravel(),
                ]
            )
        )
    )
    if pow_patch.size > INLINE_IMAGE_PIXEL_LIMIT:
        sum_sig_adu = 0.0
        for y0 in range(0, pow_patch.shape[0], 256):
            blk = pow_patch[y0 : min(pow_patch.shape[0], y0 + 256), :].astype(np.float32)
            blk -= np.float32(border_bg)
            np.maximum(blk, np.float32(0.0), out=blk)
            sum_sig_adu += float(blk.sum(dtype=np.float64))
    else:
        sum_sig_adu = float(np.sum(np.maximum(pow_patch.astype(np.float64) - border_bg, 0.0)))
    sum_sig_e = (sum_sig_adu / max(max_adu, 1)) * (full_well_e / exposure_gain) * pow_area_ratio
    measured_power_mw = (sum_sig_e / max(quantum_efficiency * exposure_s * attenuation, 1e-30)) * photon_energy_j * 1e3
    peak_electrons = (peak_adu / max(max_adu, 1)) * (full_well_e / exposure_gain)
    measured_peak_irradiance_mw_per_mm2 = (
        (peak_electrons / max(quantum_efficiency * exposure_s * attenuation, 1e-30))
        * photon_energy_j
        * 1e3
        / max(eff_pitch_mm * eff_pitch_mm, 1e-12)
    )

    cy_idx = int(np.argmin(np.abs(coords_y - cy)))
    slice_row_adu = adu_img[cy_idx, :]
    if nx > 512:
        # Peak-preserving decimation to <= 512 points for lightweight SVG 1D profile
        s_stride = int(math.ceil(nx / 512))
        s_coords = coords_x[::s_stride]
        slice_x_adu = [
            int(np.max(slice_row_adu[i : min(nx, i + s_stride)]))
            for i in range(0, nx, s_stride)
        ]
        slice_x_ideal_out = [
            round(float(np.max(slice_x_ideal[i : min(nx, i + s_stride)])), 2)
            for i in range(0, nx, s_stride)
        ]
    else:
        s_coords = coords_x
        slice_x_adu = slice_row_adu.tolist()
        slice_x_ideal_out = [round(float(v), 2) for v in slice_x_ideal]

    spot_diameter_px = (2.0 * min(wx, wy) * 1000.0) / eff_pitch_um
    under_sampled = spot_diameter_px < 3.0
    off_sensor = abs(cx) > half_w_mm or abs(cy) > half_h_mm
    is_large = (nx * ny) > INLINE_IMAGE_PIXEL_LIMIT

    payload: dict[str, Any] = {
        "has_beam": True,
        "target_node_id": target_id,
        "is_camera": target_node.kind == "camera",
        "view_mode": view_mode,
        "physics_engine": physics_engine,
        "warnings": sim_warnings,
        **({"stokes": stokes} if stokes is not None else {}),
        "is_large_frame": is_large,
        "woi": {
            "x0_mm": round(float(coords_x[0] - 0.5 * step_x_mm), 4),
            "y0_mm": round(float(coords_y[0] - 0.5 * step_y_mm), 4),
            "x1_mm": round(float(coords_x[-1] + 0.5 * step_x_mm), 4),
            "y1_mm": round(float(coords_y[-1] + 0.5 * step_y_mm), 4),
            "px0": woi_px_bounds[0],
            "py0": woi_px_bounds[1],
            "px1": woi_px_bounds[2],
            "py1": woi_px_bounds[3],
            "downsample": ds if view_mode == "woi" else max(1, int(round(step_x_mm / eff_pitch_mm))),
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
            "bit_depth": bit_depth,
            "max_adu": max_adu,
            "exposure_gain": round(exposure_gain, 3),
            "exposure_ms": round(exposure_ms, 4),
            "quantum_efficiency": round(quantum_efficiency, 3),
            "nd_od": round(nd_od, 2),
            "dark_current_e_per_s": round(dark_current_e_per_s, 2),
            "read_noise_e": round(read_noise_e, 2),
            "full_well_ke": round(full_well_e / 1000.0, 2),
            "fov_mm": round(max(fov_x_mm, fov_y_mm), 4),
            "fov_x_mm": round(fov_x_mm, 4),
            "fov_y_mm": round(fov_y_mm, 4),
            "grid_size": nx,
            "grid_nx": nx,
            "grid_ny": ny,
            "cell_pitch_um": round(step_x_mm * 1000.0, 3),
            "cell_pitch_y_um": round(step_y_mm * 1000.0, 3),
            "pixels_per_cell": round(step_x_mm / eff_pitch_mm, 2),
            "is_native_pixel_grid": bool(abs(step_x_mm - eff_pitch_mm) < 1e-6 and abs(step_y_mm - eff_pitch_mm) < 1e-6),
            "pixel_stride": max(1, int(round(step_x_mm / eff_pitch_mm))),
        },
        "truth": {
            "cx_mm": round(cx, 5),
            "cy_mm": round(cy, 5),
            "wx_mm": round(wx, 5),
            "wy_mm": round(wy, 5),
            "spot_diameter_px": round(spot_diameter_px, 2),
            "off_sensor": off_sensor,
            "incident_power_mw": round(incident_power_mw, 5),
            "peak_irradiance_mw_per_mm2": round(peak_irradiance_mw_per_mm2, 4),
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
            "peak_electrons": round(peak_electrons, 1),
            "measured_power_mw": round(measured_power_mw, 4),
            "measured_peak_irradiance_mw_per_mm2": round(measured_peak_irradiance_mw_per_mm2, 4),
        },
        "image_adu": None if is_large else adu_img.tolist(),
        "overview_adu": overview_adu,
        "slice_x": {
            "coords_mm": np.round(s_coords, 4).tolist(),
            "coords_y_mm": np.round(coords_y, 4).tolist() if ny <= 512 else np.round(coords_y[::int(math.ceil(ny / 512))], 4).tolist(),
            "adu": slice_x_adu,
            "ideal_unclipped_adu": slice_x_ideal_out,
        },
    }
    if return_raw_array:
        payload["_raw_adu"] = adu_img
    return payload
