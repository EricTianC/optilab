"""Phase A: Augmented ABCD misaligned Gaussian beam tolerance, sensitivity ranking, and Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np

from optilab.cad.constraints import LENS_FOCAL_DEFAULTS_MM, LENS_KINDS, OpticalBenchAssembly
from optilab.sim.gaussian import (
    abcd_propagate_q,
    complex_q_from_waist,
    spot_radius_mm,
)


DEFAULT_ERROR_SPEC: dict[str, float] = {
    "dx_mm": 0.0,
    "dy_mm": 0.0,
    "dz_mm": 0.0,
    "tilt_x_mrad": 0.0,
    "tilt_y_mrad": 0.0,
    "focal_rel": 0.0,
    "pos_std_mm": 0.02,
    "tilt_std_mrad": 0.2,
    "focal_rel_std": 0.005,
}


def normalize_error_spec(raw: dict[str, Any] | None) -> dict[str, float]:
    out = dict(DEFAULT_ERROR_SPEC)
    if not raw:
        return out
    for k in out:
        if k in raw and raw[k] is not None:
            val = float(raw[k])
            if not math.isfinite(val):
                raise ValueError(f"error_spec.{k} must be finite.")
            if k in ("pos_std_mm", "tilt_std_mrad") and val < 0.0:
                raise ValueError(f"error_spec.{k} must be >= 0.")
            if k == "focal_rel_std" and not (0.0 <= val < 0.5):
                raise ValueError("error_spec.focal_rel_std must be in [0, 0.5).")
            if k == "focal_rel" and not (-0.5 < val < 0.5):
                raise ValueError("error_spec.focal_rel must be in (-0.5, 0.5).")
            out[k] = val
    return out


@dataclass
class PerturbedTraceResult:
    """Single perturbed trace along the optical bench."""

    z_samples_mm: np.ndarray
    cx_samples_mm: np.ndarray
    cy_samples_mm: np.ndarray
    wx_samples_mm: np.ndarray
    wy_samples_mm: np.ndarray
    target_cx_mm: float
    target_cy_mm: float
    target_wx_mm: float
    target_wy_mm: float
    target_aperture_mm: float
    within_aperture: bool
    stage_cx_mm: list[float] = field(default_factory=list)
    stage_cy_mm: list[float] = field(default_factory=list)
    chain_segments: list[Any] = field(default_factory=list)
    stage_node_ids: list[str] = field(default_factory=list)
    stage_wx_mm: list[float] = field(default_factory=list)
    stage_wy_mm: list[float] = field(default_factory=list)
    stage_tx_rad: list[float] = field(default_factory=list)
    stage_ty_rad: list[float] = field(default_factory=list)
    final_qx: complex = 1j
    final_qy: complex = 1j


def _extract_branch_chain(segments: list[Any], target_node_id: str | None = None) -> list[Any]:
    """Extract the unique root-to-target segment chain from a possibly branched trace."""
    if not segments:
        return []
    end_idx: int | None = None
    if target_node_id is not None:
        for i, seg in enumerate(segments):
            if seg.to_node_id == target_node_id:
                end_idx = i
                break
    if end_idx is None:
        for i, seg in enumerate(segments):
            if seg.to_port == "in" and all(s.parent_segment_index != i for s in segments):
                end_idx = i
                break
    if end_idx is None:
        end_idx = len(segments) - 1

    chain = []
    curr: int | None = end_idx
    while curr is not None:
        chain.append(segments[curr])
        curr = segments[curr].parent_segment_index
    chain.reverse()
    return chain


def _trace_perturbed_trial(
    assembly: OpticalBenchAssembly,
    node_perts: dict[str, dict[str, float]],
    sample_points_per_segment: int = 12,
    source_id: str | None = None,
    target_node_id: str | None = None,
) -> PerturbedTraceResult:
    """Propagate misaligned chief-ray offsets and scalar Gaussian q along a CAD branch."""
    all_segments = assembly.trace_optical_axis(source_id=source_id)
    segments = _extract_branch_chain(all_segments, target_node_id=target_node_id)
    if not segments:
        raise ValueError("No optical propagation segments found.")

    laser_id = segments[0].from_node_id
    laser = assembly.nodes[laser_id]
    wavelength_nm = float(laser.params.get("wavelength_nm", 632.8))
    wavelength_mm = wavelength_nm * 1e-6
    w0 = float(laser.params.get("waist_radius_mm", 0.5))
    m2 = float(laser.params.get("m2", 1.0))
    z0_offset = float(laser.params.get("waist_offset_mm", 0.0))

    lp = node_perts.get(laser_id, {})
    cx = float(lp.get("dx_mm", 0.0))
    cy = float(lp.get("dy_mm", 0.0))
    tx = float(lp.get("tilt_x_mrad", 0.0)) * 1e-3  # rad
    ty = float(lp.get("tilt_y_mrad", 0.0)) * 1e-3  # rad
    dz_prev = float(lp.get("dz_mm", 0.0))

    q_init = complex_q_from_waist(w0, z0_offset - dz_prev, wavelength_mm, m2=m2)
    qx, qy = q_init, q_init

    z_cum = 0.0
    z_list: list[float] = []
    cx_list: list[float] = []
    cy_list: list[float] = []
    wx_list: list[float] = []
    wy_list: list[float] = []
    last_ap_r = 5.0
    stage_cx: list[float] = []
    stage_cy: list[float] = []
    stage_node_ids: list[str] = []
    stage_wx_mm: list[float] = []
    stage_wy_mm: list[float] = []
    stage_tx_rad: list[float] = []
    stage_ty_rad: list[float] = []
    for seg_idx, seg in enumerate(segments):
        to_node = assembly.nodes[seg.to_node_id]
        tp = node_perts.get(seg.to_node_id, {})
        dz_curr = float(tp.get("dz_mm", 0.0))
        L_eff = max(1e-3, seg.length_mm + dz_curr - dz_prev)

        n_pts = max(2, sample_points_per_segment)
        s_vals = np.linspace(0.0, L_eff, n_pts)
        for i, s in enumerate(s_vals):
            if i == 0 and z_list:
                continue
            sf = float(s)
            qx_s = abcd_propagate_q(qx, 1.0, sf, 0.0, 1.0)
            qy_s = abcd_propagate_q(qy, 1.0, sf, 0.0, 1.0)
            z_list.append(z_cum + sf)
            cx_list.append(cx + sf * tx)
            cy_list.append(cy + sf * ty)
            wx_list.append(spot_radius_mm(qx_s, wavelength_mm, m2))
            wy_list.append(spot_radius_mm(qy_s, wavelength_mm, m2))

        # Advance chief ray & q to end of segment
        cx = cx + L_eff * tx
        cy = cy + L_eff * ty
        qx = abcd_propagate_q(qx, 1.0, L_eff, 0.0, 1.0)
        qy = abcd_propagate_q(qy, 1.0, L_eff, 0.0, 1.0)
        z_cum += L_eff
        dz_prev = dz_curr
        stage_cx.append(float(cx))
        stage_cy.append(float(cy))
        stage_node_ids.append(seg.to_node_id)
        stage_wx_mm.append(float(spot_radius_mm(qx, wavelength_mm, m2)))
        stage_wy_mm.append(float(spot_radius_mm(qy, wavelength_mm, m2)))
        stage_tx_rad.append(float(tx))
        stage_ty_rad.append(float(ty))
        # Element interaction
        dx_elem = float(tp.get("dx_mm", 0.0))
        dy_elem = float(tp.get("dy_mm", 0.0))
        tilt_x_elem = float(tp.get("tilt_x_mrad", 0.0)) * 1e-3
        tilt_y_elem = float(tp.get("tilt_y_mrad", 0.0)) * 1e-3
        df_rel = float(tp.get("focal_rel", 0.0))
        last_ap_r = float(to_node.params.get("aperture_radius_mm", 12.7))

        if to_node.kind in LENS_KINDS:
            f_nom = float(to_node.params.get("focal_length_mm", LENS_FOCAL_DEFAULTS_MM[to_node.kind]))
            f_act = f_nom * (1.0 + df_rel)
            if abs(f_act) < 1e-6:
                f_act = 1e-6 if f_act >= 0 else -1e-6
            cos_theta = max(0.1, abs(math.cos(seg.incidence_angle_rad)))
            ft = f_act * cos_theta
            fs = f_act / cos_theta
            # Ray slope kick: theta' = theta - (r - dr) / f
            tx = tx - (cx - dx_elem) / ft
            ty = ty - (cy - dy_elem) / fs
            qx = abcd_propagate_q(qx, 1.0, 0.0, -1.0 / ft, 1.0)
            qy = abcd_propagate_q(qy, 1.0, 0.0, -1.0 / fs, 1.0)
        elif to_node.kind == "mirror":
            tx = tx + 2.0 * tilt_x_elem
            ty = ty + 2.0 * tilt_y_elem
            roc = float(to_node.params.get("roc_mm", float("inf")))
            if math.isfinite(roc) and abs(roc) > 1e-9:
                f_act = 0.5 * roc * (1.0 + df_rel)
                cos_theta = max(0.1, abs(math.cos(seg.incidence_angle_rad)))
                ft = f_act * cos_theta
                fs = f_act / cos_theta
                qx = abcd_propagate_q(qx, 1.0, 0.0, -1.0 / ft, 1.0)
                qy = abcd_propagate_q(qy, 1.0, 0.0, -1.0 / fs, 1.0)
        elif to_node.kind == "beamsplitter":
            if seg_idx + 1 < len(segments):
                nxt_b = segments[seg_idx + 1].branch_id
                if nxt_b == "R" or nxt_b.endswith(".R"):
                    tx = tx + 2.0 * tilt_x_elem
                    ty = ty + 2.0 * tilt_y_elem
        elif to_node.kind == "slm":
            layers = to_node.meta.get("phase_layers", [])
            slm_tx_mrad = 0.0
            slm_ty_mrad = 0.0
            slm_diopter = 0.0
            for layer in layers:
                if not layer.get("enabled", True):
                    continue
                lk = layer.get("kind")
                lp_dict = layer.get("params", {})
                if lk == "grating":
                    slm_tx_mrad += float(lp_dict.get("tx_mrad", 0.0))
                    slm_ty_mrad += float(lp_dict.get("ty_mrad", 0.0))
                elif lk == "lens":
                    f_slm = float(lp_dict.get("focal_length_mm", 500.0))
                    if abs(f_slm) >= 1e-3:
                        slm_diopter += 1.0 / f_slm
            if to_node.meta.get("geometry_mode") == "reflective":
                tx = tx + 2.0 * tilt_x_elem + slm_tx_mrad * 1e-3
                ty = ty + 2.0 * tilt_y_elem + slm_ty_mrad * 1e-3
            else:
                tx = tx + tilt_x_elem + slm_tx_mrad * 1e-3
                ty = ty + tilt_y_elem + slm_ty_mrad * 1e-3
            if abs(slm_diopter) > 1e-9:
                cos_theta = max(0.2, abs(math.cos(seg.incidence_angle_rad))) if to_node.meta.get("geometry_mode") == "reflective" else 1.0
                tx = tx - (cx - dx_elem) * (slm_diopter / cos_theta)
                ty = ty - (cy - dy_elem) * (slm_diopter * cos_theta)
                qx = abcd_propagate_q(qx, 1.0, 0.0, -slm_diopter / cos_theta, 1.0)
                qy = abcd_propagate_q(qy, 1.0, 0.0, -slm_diopter * cos_theta, 1.0)
        elif to_node.kind == "aperture" and seg_idx < len(segments) - 1:
            tx = tx + tilt_x_elem
            ty = ty + tilt_y_elem
    target_wx = wx_list[-1]
    target_wy = wy_list[-1]
    radial_offset = math.hypot(cx, cy)
    within_ap = (radial_offset + max(target_wx, target_wy)) <= last_ap_r

    return PerturbedTraceResult(
        z_samples_mm=np.asarray(z_list, dtype=np.float64),
        cx_samples_mm=np.asarray(cx_list, dtype=np.float64),
        cy_samples_mm=np.asarray(cy_list, dtype=np.float64),
        wx_samples_mm=np.asarray(wx_list, dtype=np.float64),
        wy_samples_mm=np.asarray(wy_list, dtype=np.float64),
        target_cx_mm=float(cx),
        target_cy_mm=float(cy),
        target_wx_mm=float(target_wx),
        target_wy_mm=float(target_wy),
        target_aperture_mm=float(last_ap_r),
        within_aperture=bool(within_ap),
        stage_cx_mm=stage_cx,
        stage_cy_mm=stage_cy,
        chain_segments=segments,
        stage_node_ids=stage_node_ids,
        stage_wx_mm=stage_wx_mm,
        stage_wy_mm=stage_wy_mm,
        stage_tx_rad=stage_tx_rad,
        stage_ty_rad=stage_ty_rad,
        final_qx=complex(qx),
        final_qy=complex(qy),
    )

def analyze_workbench_tolerance(
    assembly: OpticalBenchAssembly,
    error_specs: dict[str, dict[str, float]],
    num_trials: int = 200,
    seed: int = 42,
    sample_points_per_segment: int = 12,
) -> dict[str, Any]:
    """Run deterministic bias, 1-sigma Tornado sensitivity ranking, and Monte Carlo spot diagram."""
    has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
    segments = assembly.trace_optical_axis() if has_laser else []
    if not segments:
        return {
            "has_beam": False,
            "target_node_id": None,
            "target_aperture_mm": 0.0,
            "deterministic_bias": None,
            "tornado_ranking": [],
            "monte_carlo": None,
            "envelope_3sigma": [],
        }

    chain = _extract_branch_chain(segments)
    target_node_id = chain[-1].to_node_id
    clean_specs = {nid: normalize_error_spec(error_specs.get(nid)) for nid in assembly.nodes}

    nom_res = _trace_perturbed_trial(assembly, {}, sample_points_per_segment=sample_points_per_segment, target_node_id=target_node_id)
    det_res = _trace_perturbed_trial(assembly, clean_specs, sample_points_per_segment=sample_points_per_segment, target_node_id=target_node_id)

    active_ids = list(dict.fromkeys([chain[0].from_node_id] + [s.to_node_id for s in chain]))
    tornado: list[dict[str, Any]] = []
    for nid in active_ids:
        node = assembly.nodes[nid]
        spec = clean_specs[nid]
        pos_s = spec["pos_std_mm"]
        tilt_s = spec["tilt_std_mrad"]
        foc_s = spec["focal_rel_std"]

        def _delta_for(key: str, val: float) -> tuple[float, float]:
            if val <= 0.0:
                return 0.0, 0.0
            perts = {k: dict(v) for k, v in clean_specs.items()}
            perts[nid][key] = perts[nid].get(key, 0.0) + val
            r = _trace_perturbed_trial(assembly, perts, sample_points_per_segment=2, target_node_id=target_node_id)
            dr = math.hypot(r.target_cx_mm - det_res.target_cx_mm, r.target_cy_mm - det_res.target_cy_mm)
            dw = abs(0.5 * (r.target_wx_mm + r.target_wy_mm) - 0.5 * (det_res.target_wx_mm + det_res.target_wy_mm))
            return dr, dw

        dr_pos, dw_pos = _delta_for("dx_mm", pos_s)
        dr_dz, dw_dz = _delta_for("dz_mm", pos_s)
        dr_tilt, dw_tilt = _delta_for("tilt_x_mrad", tilt_s)
        is_lens = node.kind in LENS_KINDS
        dr_foc, dw_foc = _delta_for("focal_rel", foc_s) if is_lens else (0.0, 0.0)

        total_rss = math.sqrt(dr_pos**2 + dr_dz**2 + dr_tilt**2 + dr_foc**2 + dw_pos**2 + dw_dz**2 + dw_tilt**2 + dw_foc**2)
        if total_rss > 0.0 or is_lens or node.kind in ("laser", "mirror"):
            tornado.append(
                {
                    "node_id": nid,
                    "kind": node.kind,
                    "pos_std_mm": pos_s,
                    "tilt_std_mrad": tilt_s,
                    "focal_rel_std": foc_s if is_lens else 0.0,
                    "centroid_shift_rss_mm": round(math.sqrt(dr_pos**2 + dr_tilt**2), 5),
                    "spot_size_change_rss_mm": round(math.sqrt(dw_dz**2 + dw_foc**2), 5),
                    "total_sensitivity_mm": round(total_rss, 5),
                }
            )

    tornado.sort(key=lambda item: item["total_sensitivity_mm"], reverse=True)
    max_sens = max([item["total_sensitivity_mm"] for item in tornado] + [1e-12])
    for item in tornado:
        item["relative_score"] = round(item["total_sensitivity_mm"] / max_sens, 4)

    # 3. Monte Carlo simulation
    rng = np.random.default_rng(seed)
    n_trials = max(20, min(1000, int(num_trials)))
    spots_x: list[float] = []
    spots_y: list[float] = []
    spots_w: list[float] = []
    within_count = 0

    cx_matrix = np.zeros((n_trials, len(nom_res.z_samples_mm)), dtype=np.float64)
    cy_matrix = np.zeros((n_trials, len(nom_res.z_samples_mm)), dtype=np.float64)

    for t_idx in range(n_trials):
        trial_perts: dict[str, dict[str, float]] = {}
        for nid in active_ids:
            spec = clean_specs[nid]
            ps = spec["pos_std_mm"]
            ts = spec["tilt_std_mrad"]
            fs = spec["focal_rel_std"]
            trial_perts[nid] = {
                "dx_mm": spec["dx_mm"] + (float(rng.normal(0.0, ps)) if ps > 0 else 0.0),
                "dy_mm": spec["dy_mm"] + (float(rng.normal(0.0, ps)) if ps > 0 else 0.0),
                "dz_mm": spec["dz_mm"] + (float(rng.normal(0.0, ps)) if ps > 0 else 0.0),
                "tilt_x_mrad": spec["tilt_x_mrad"] + (float(rng.normal(0.0, ts)) if ts > 0 else 0.0),
                "tilt_y_mrad": spec["tilt_y_mrad"] + (float(rng.normal(0.0, ts)) if ts > 0 else 0.0),
                "focal_rel": float(rng.normal(0.0, fs)) if fs > 0 else 0.0,
            }
        res = _trace_perturbed_trial(assembly, trial_perts, sample_points_per_segment=sample_points_per_segment, target_node_id=target_node_id)
        spots_x.append(round(res.target_cx_mm, 5))
        spots_y.append(round(res.target_cy_mm, 5))
        spots_w.append(round(0.5 * (res.target_wx_mm + res.target_wy_mm), 5))
        if res.within_aperture:
            within_count += 1
        n_copy = min(len(res.cx_samples_mm), cx_matrix.shape[1])
        cx_matrix[t_idx, :n_copy] = res.cx_samples_mm[:n_copy]
        cy_matrix[t_idx, :n_copy] = res.cy_samples_mm[:n_copy]

    sx_arr = np.asarray(spots_x, dtype=np.float64)
    sy_arr = np.asarray(spots_y, dtype=np.float64)
    sw_arr = np.asarray(spots_w, dtype=np.float64)
    r_arr = np.sqrt(sx_arr**2 + sy_arr**2)

    centroid_rms = float(np.sqrt(np.mean(r_arr**2)))
    p95_offset = float(np.percentile(r_arr, 95.0))
    sigma_x_curve = np.std(cx_matrix, axis=0)
    sigma_y_curve = np.std(cy_matrix, axis=0)

    # Map z_samples back to world XY along nominal segments for 2D overlay
    envelope_3sigma: list[dict[str, Any]] = []
    # Build cumulative z -> world (x, y) lookup from nominal segments
    seg_starts: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    zc = 0.0
    for s in chain:
        seg_starts.append((zc, zc + s.length_mm, s.start_mm, s.direction))
        zc += s.length_mm

    for idx, z_val in enumerate(nom_res.z_samples_mm):
        zf = float(z_val)
        pos_w = chain[-1].end_mm
        dir_w = chain[-1].direction
        for z0, z1, p0, d0 in seg_starts:
            if zf <= z1 + 1e-6:
                pos_w = p0 + max(0.0, zf - z0) * d0
                dir_w = d0
                break
        envelope_3sigma.append(
            {
                "z_mm": round(zf, 3),
                "position_mm": [round(float(pos_w[0]), 3), round(float(pos_w[1]), 3), round(float(pos_w[2]), 3)],
                "direction": [round(float(dir_w[0]), 5), round(float(dir_w[1]), 5)],
                "nominal_wx_mm": round(float(nom_res.wx_samples_mm[idx]), 5),
                "band_3sigma_mm": round(float(3.0 * max(sigma_x_curve[idx], sigma_y_curve[idx])), 5),
            }
        )

    return {
        "has_beam": True,
        "target_node_id": target_node_id,
        "target_aperture_mm": float(nom_res.target_aperture_mm),
        "deterministic_bias": {
            "target_cx_mm": round(det_res.target_cx_mm, 5),
            "target_cy_mm": round(det_res.target_cy_mm, 5),
            "target_wx_mm": round(det_res.target_wx_mm, 5),
            "target_wy_mm": round(det_res.target_wy_mm, 5),
            "within_aperture": det_res.within_aperture,
        },
        "tornado_ranking": tornado,
        "monte_carlo": {
            "num_trials": n_trials,
            "centroid_rms_mm": round(centroid_rms, 5),
            "p95_offset_mm": round(p95_offset, 5),
            "spot_radius_mean_mm": round(float(np.mean(sw_arr)), 5),
            "spot_radius_std_mm": round(float(np.std(sw_arr)), 5),
            "within_aperture_rate": round(within_count / n_trials, 4),
            "spots": [
                {"x_mm": spots_x[i], "y_mm": spots_y[i], "w_mm": spots_w[i]}
                for i in range(n_trials)
            ],
        },
        "envelope_3sigma": envelope_3sigma,
    }
