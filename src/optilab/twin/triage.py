"""Alignment triage engine: partitions errors into human_must_adjust, slm_absorbable, twin_absorbable, and benign."""

from __future__ import annotations

import copy
import math
from typing import Any
import numpy as np
from scipy.special import erf

from optilab.cad.constraints import OpticalBenchAssembly
from optilab.sim.gaussian import rayleigh_range_mm, waist_offset_mm
from optilab.sim.tolerance import (
    _extract_branch_chain,
    _trace_perturbed_trial,
    normalize_error_spec,
)


def _surface_transmission(
    node: Any,
    incidence_angle_rad: float,
    rx_mm: float,
    ry_mm: float,
    wx_mm: float,
    wy_mm: float,
) -> float:
    wx = max(float(wx_mm), 1e-4)
    wy = max(float(wy_mm), 1e-4)
    sqrt2 = math.sqrt(2.0)

    kind = node.kind
    ap_shape = str(node.meta.get("aperture_shape", "circular"))
    is_rect = (
        kind == "camera"
        or kind == "slm"
        or (kind == "aperture" and ap_shape == "rectangular")
    )

    if is_rect:
        if kind == "camera":
            ap_def = float(node.params.get("aperture_radius_mm", 5.0))
            half_x = 0.5 * float(node.params.get("sensor_width_mm", 2.0 * ap_def))
            half_y = 0.5 * float(node.params.get("sensor_height_mm", 2.0 * ap_def))
        elif kind == "slm":
            ap_r = float(node.params.get("aperture_radius_mm", 8.0))
            res_x = float(node.params.get("res_x", 512.0))
            res_y = float(node.params.get("res_y", 512.0))
            pitch_mm = float(node.params.get("pixel_pitch_um", 8.0)) * 1e-3
            cos_inc = (
                max(0.2, abs(math.cos(incidence_angle_rad)))
                if node.meta.get("geometry_mode") == "reflective"
                else 1.0
            )
            half_x = min(ap_r, 0.5 * res_x * pitch_mm * cos_inc)
            half_y = min(ap_r, 0.5 * res_y * pitch_mm)
        else:
            half_x = 0.5 * float(node.params.get("width_mm", 10.0))
            half_y = 0.5 * float(node.params.get("height_mm", 10.0))

        tx = 0.5 * (
            erf(sqrt2 * (half_x - rx_mm) / wx) - erf(sqrt2 * (-half_x - rx_mm) / wx)
        )
        ty = 0.5 * (
            erf(sqrt2 * (half_y - ry_mm) / wy) - erf(sqrt2 * (-half_y - ry_mm) / wy)
        )
        return float(np.clip(tx * ty, 0.0, 1.0))

    radius = max(float(node.params.get("aperture_radius_mm", 12.7)), 1e-3)
    n_r = 32
    n_theta = 32
    dr = radius / n_r
    dtheta = (2.0 * math.pi) / n_theta
    r_mid = (np.arange(n_r, dtype=np.float64) + 0.5) * dr
    theta_mid = (np.arange(n_theta, dtype=np.float64) + 0.5) * dtheta
    rr, tt = np.meshgrid(r_mid, theta_mid, indexing="ij")
    xx = rr * np.cos(tt)
    yy = rr * np.sin(tt)
    intensity = (2.0 / (math.pi * wx * wy)) * np.exp(
        -2.0 * (((xx - rx_mm) / wx) ** 2 + ((yy - ry_mm) / wy) ** 2)
    )
    trans = float(np.sum(intensity * rr) * dr * dtheta)
    return float(np.clip(trans, 0.0, 1.0))


def _strip_triage_layers(assembly: OpticalBenchAssembly) -> OpticalBenchAssembly:
    clone = copy.deepcopy(assembly)
    for node in clone.nodes.values():
        if node.kind == "slm":
            layers = node.meta.get("phase_layers", [])
            node.meta["phase_layers"] = [
                l
                for l in layers
                if l.get("id") not in ("triage_align_grating", "triage_align_lens")
            ]
    return clone


def _find_best_upstream_knob(
    assembly: OpticalBenchAssembly,
    clean_specs: dict[str, dict[str, float]],
    upstream_ids: list[str],
    stage_idx: int,
    target_node_id: str,
    rx: float,
    ry: float,
) -> tuple[str, str, float] | None:
    off_norm = math.hypot(rx, ry)
    if off_norm < 1e-6 or not upstream_ids:
        return None

    knobs = (
        ("tilt_x_mrad", 0.5, 1.0, "mrad"),
        ("tilt_y_mrad", 0.5, 1.0, "mrad"),
        ("dx_mm", 0.1, 0.1, "mm"),
        ("dy_mm", 0.1, 0.1, "mm"),
    )
    stage_nid = target_node_id
    best: tuple[float, str, str, float] | None = None

    for up_id in upstream_ids:
        for knob_name, step, scale, unit in knobs:
            trial_specs = copy.deepcopy(clean_specs)
            trial_specs.setdefault(up_id, normalize_error_spec(None))
            trial_specs[up_id][knob_name] += step
            tr = _trace_perturbed_trial(
                assembly,
                trial_specs,
                sample_points_per_segment=4,
                target_node_id=target_node_id,
            )
            if stage_idx >= len(tr.stage_cx_mm):
                continue
            rx_p = tr.stage_cx_mm[stage_idx] - trial_specs[stage_nid]["dx_mm"]
            ry_p = tr.stage_cy_mm[stage_idx] - trial_specs[stage_nid]["dy_mm"]
            drx = (rx_p - rx) / step
            dry = (ry_p - ry) / step
            proj = (rx * drx + ry * dry) / off_norm
            if abs(proj) < 1e-6:
                continue
            score = abs(proj) * scale
            rec_delta = -off_norm / proj
            if best is None or score > best[0]:
                best = (score, f"{up_id}.{knob_name}", unit, rec_delta)

    if best is None:
        return None
    return best[1], best[2], best[3]


def analyze_alignment_triage(
    assembly: OpticalBenchAssembly,
    error_specs: dict[str, dict[str, float]],
    target_node_id: str | None = None,
) -> dict[str, Any]:
    """Partition static bench misalignments into physical triage categories and compute SLM compensation."""
    has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
    all_segments = assembly.trace_optical_axis() if has_laser else []
    if not all_segments:
        return {
            "has_beam": False,
            "target_node_id": None,
            "overall_status": "no_beam",
            "summary": {
                "human_must_count": 0,
                "slm_absorbable_count": 0,
                "twin_absorbable_count": 0,
                "benign_count": 0,
            },
            "slm_budget": None,
            "surface_clearances": [],
            "items": [],
        }

    reached_ids = {s.to_node_id for s in all_segments}
    if target_node_id is not None and target_node_id in reached_ids:
        resolved_target_id = target_node_id
    else:
        cam_seg = next(
            (s for s in all_segments if assembly.nodes[s.to_node_id].kind == "camera"),
            None,
        )
        resolved_target_id = (
            cam_seg.to_node_id if cam_seg is not None else all_segments[-1].to_node_id
        )

    clean_specs = {
        nid: normalize_error_spec((error_specs or {}).get(nid))
        for nid in assembly.nodes
    }

    nom_assembly = _strip_triage_layers(assembly)
    nom = _trace_perturbed_trial(
        nom_assembly,
        {},
        sample_points_per_segment=4,
        target_node_id=resolved_target_id,
    )
    det = _trace_perturbed_trial(
        assembly,
        clean_specs,
        sample_points_per_segment=4,
        target_node_id=resolved_target_id,
    )

    surface_clearances: list[dict[str, Any]] = []
    for idx, nid in enumerate(det.stage_node_ids):
        node = assembly.nodes[nid]
        seg = det.chain_segments[idx]
        rx = det.stage_cx_mm[idx] - clean_specs[nid]["dx_mm"]
        ry = det.stage_cy_mm[idx] - clean_specs[nid]["dy_mm"]
        wx = det.stage_wx_mm[idx]
        wy = det.stage_wy_mm[idx]
        trans = _surface_transmission(
            node, seg.incidence_angle_rad, rx, ry, wx, wy
        )
        clipping_loss = round(float(np.clip(1.0 - trans, 0.0, 1.0)), 5)
        surface_clearances.append(
            {
                "node_id": nid,
                "kind": node.kind,
                "rx_mm": round(float(rx), 4),
                "ry_mm": round(float(ry), 4),
                "wx_mm": round(float(wx), 4),
                "wy_mm": round(float(wy), 4),
                "transmission": round(float(trans), 5),
                "clipping_loss": clipping_loss,
            }
        )

    # SLM blaze budget & closed-form wavefront compensation
    slm_budget: dict[str, Any] | None = None
    slm_candidates = [
        (idx, nid)
        for idx, nid in enumerate(det.stage_node_ids)
        if nid != resolved_target_id and assembly.nodes[nid].kind == "slm"
    ]
    laser_id = det.chain_segments[0].from_node_id
    laser_node = assembly.nodes[laser_id]
    wavelength_mm = float(laser_node.params.get("wavelength_nm", 632.8)) * 1e-6

    if slm_candidates:
        slm_idx, slm_id = slm_candidates[-1]
        slm_node = assembly.nodes[slm_id]
        pitch_mm = max(float(slm_node.params.get("pixel_pitch_um", 8.0)), 0.5) * 1e-3
        theta_nyq_mrad = 1000.0 * wavelength_mm / (2.0 * pitch_mm)
        max_safe_blaze_mrad = 0.5 * theta_nyq_mrad

        orig_layers = copy.deepcopy(slm_node.meta.get("phase_layers", []))
        user_tx_mrad = 0.0
        user_ty_mrad = 0.0
        user_diopter = 0.0
        triage_tx_mrad = 0.0
        triage_ty_mrad = 0.0
        triage_diopter = 0.0
        for layer in orig_layers:
            if not layer.get("enabled", True):
                continue
            lid = layer.get("id")
            lk = layer.get("kind")
            lp = layer.get("params", {})
            if lk == "grating":
                tx_v = float(lp.get("tx_mrad", 0.0))
                ty_v = float(lp.get("ty_mrad", 0.0))
                if lid == "triage_align_grating":
                    triage_tx_mrad += tx_v
                    triage_ty_mrad += ty_v
                else:
                    user_tx_mrad += tx_v
                    user_ty_mrad += ty_v
            elif lk == "lens":
                f_v = float(lp.get("focal_length_mm", 500.0))
                if abs(f_v) >= 1e-3:
                    d_v = 1.0 / f_v
                    if lid == "triage_align_lens":
                        triage_diopter += d_v
                    else:
                        user_diopter += d_v

        d_theta = 0.5
        d_diopter = 1e-4
        try:
            slm_node.meta["phase_layers"] = orig_layers + [
                {
                    "id": "_triage_probe_tx",
                    "kind": "grating",
                    "enabled": True,
                    "params": {"tx_mrad": d_theta, "ty_mrad": 0.0},
                }
            ]
            tr_tx = _trace_perturbed_trial(
                assembly,
                clean_specs,
                sample_points_per_segment=4,
                target_node_id=resolved_target_id,
            )

            slm_node.meta["phase_layers"] = orig_layers + [
                {
                    "id": "_triage_probe_ty",
                    "kind": "grating",
                    "enabled": True,
                    "params": {"tx_mrad": 0.0, "ty_mrad": d_theta},
                }
            ]
            tr_ty = _trace_perturbed_trial(
                assembly,
                clean_specs,
                sample_points_per_segment=4,
                target_node_id=resolved_target_id,
            )

            slm_node.meta["phase_layers"] = orig_layers + [
                {
                    "id": "_triage_probe_f",
                    "kind": "lens",
                    "enabled": True,
                    "params": {"focal_length_mm": 1.0 / d_diopter},
                }
            ]
            tr_f = _trace_perturbed_trial(
                assembly,
                clean_specs,
                sample_points_per_segment=4,
                target_node_id=resolved_target_id,
            )
        finally:
            slm_node.meta["phase_layers"] = orig_layers

        M = np.array(
            [
                [
                    (tr_tx.target_cx_mm - det.target_cx_mm) / d_theta,
                    (tr_ty.target_cx_mm - det.target_cx_mm) / d_theta,
                ],
                [
                    (tr_tx.target_cy_mm - det.target_cy_mm) / d_theta,
                    (tr_ty.target_cy_mm - det.target_cy_mm) / d_theta,
                ],
            ],
            dtype=np.float64,
        )
        err_vec = np.array(
            [
                det.target_cx_mm - nom.target_cx_mm,
                det.target_cy_mm - nom.target_cy_mm,
            ],
            dtype=np.float64,
        )
        delta_theta = -np.linalg.pinv(M, rcond=1e-4) @ err_vec
        delta_tx = float(delta_theta[0])
        delta_ty = float(delta_theta[1])

        w_off_nom = waist_offset_mm(nom.final_qx)
        w_off_det = waist_offset_mm(det.final_qx)
        w_off_f = waist_offset_mm(tr_f.final_qx)
        dw_dd = (w_off_f - w_off_det) / d_diopter
        if abs(dw_dd) > 1e-6:
            delta_diopter = -(w_off_det - w_off_nom) / dw_dd
        else:
            delta_diopter = 0.0

        layer_tx_mrad = triage_tx_mrad + delta_tx
        layer_ty_mrad = triage_ty_mrad + delta_ty
        layer_diopter = triage_diopter + delta_diopter

        total_tx_mrad = user_tx_mrad + layer_tx_mrad
        total_ty_mrad = user_ty_mrad + layer_ty_mrad
        total_diopter = user_diopter + layer_diopter

        req_focal_mm = (
            round(1.0 / layer_diopter, 2) if abs(layer_diopter) >= 2e-5 else None
        )

        rx_slm = det.stage_cx_mm[slm_idx] - clean_specs[slm_id]["dx_mm"]
        ry_slm = det.stage_cy_mm[slm_idx] - clean_specs[slm_id]["dy_mm"]
        wx_slm = det.stage_wx_mm[slm_idx]
        wy_slm = det.stage_wy_mm[slm_idx]
        r_edge_mm = math.hypot(rx_slm, ry_slm) + 1.5 * max(wx_slm, wy_slm)
        edge_slope_mrad = math.hypot(total_tx_mrad, total_ty_mrad) + (
            1000.0 * abs(total_diopter) * r_edge_mm
        )
        budget_pct = round(
            100.0 * edge_slope_mrad / max(max_safe_blaze_mrad, 1e-6), 1
        )

        slm_budget = {
            "slm_node_id": slm_id,
            "theta_nyq_mrad": round(theta_nyq_mrad, 3),
            "max_safe_blaze_mrad": round(max_safe_blaze_mrad, 3),
            "edge_slope_mrad": round(edge_slope_mrad, 3),
            "budget_pct": budget_pct,
            "tx_mrad": round(layer_tx_mrad, 4),
            "ty_mrad": round(layer_ty_mrad, 4),
            "focal_length_mm": req_focal_mm,
        }

    # Build 4-tier triage items
    items: list[dict[str, Any]] = []
    flagged_nodes: set[str] = set()
    any_clipping = False

    for idx, sc in enumerate(surface_clearances):
        if sc["clipping_loss"] > 0.02:
            any_clipping = True
            nid = sc["node_id"]
            upstream_ids = [laser_id] + list(det.stage_node_ids[:idx])
            knob_info = _find_best_upstream_knob(
                assembly,
                clean_specs,
                upstream_ids,
                idx,
                resolved_target_id,
                sc["rx_mm"],
                sc["ry_mm"],
            )
            loss_pct = sc["clipping_loss"] * 100.0
            if knob_info is not None:
                knob_label, unit, rec_delta = knob_info
                msg = (
                    f"手动微调 {knob_label} 约 {rec_delta:+.2f} {unit}"
                    f"（当前在 {nid} 截光 {loss_pct:.1f}%，软件无法恢复丢失光子）"
                )
            else:
                knob_label = f"{nid}.dx_mm"
                unit = "mm"
                rec_delta = -sc["rx_mm"]
                msg = (
                    f"手动调整上游光路对准（当前在 {nid} 截光 {loss_pct:.1f}%，软件无法恢复丢失光子）"
                )
            flagged_nodes.add(nid)
            items.append(
                {
                    "node_id": nid,
                    "category": "human_must_adjust",
                    "severity": "critical",
                    "message": msg,
                    "clipping_loss": sc["clipping_loss"],
                    "recommended_knob": knob_label,
                    "recommended_delta": round(float(rec_delta), 3),
                    "unit": unit,
                }
            )

    target_node = assembly.nodes[resolved_target_id]
    target_pitch_mm = float(target_node.params.get("pixel_pitch_um", 3.45)) * 1e-3
    target_offset_mm = math.hypot(
        det.target_cx_mm - nom.target_cx_mm,
        det.target_cy_mm - nom.target_cy_mm,
    )
    waist_shift_mm = abs(
        waist_offset_mm(det.final_qx) - waist_offset_mm(nom.final_qx)
    )
    zr_nom_mm = max(rayleigh_range_mm(nom.final_qx), 0.1)

    if target_offset_mm > max(0.05, 3.0 * target_pitch_mm) and (
        slm_budget is None or slm_budget["budget_pct"] > 100.0
    ):
        target_idx = len(det.stage_node_ids) - 1
        upstream_ids = [laser_id] + list(det.stage_node_ids[:target_idx])
        knob_info = _find_best_upstream_knob(
            assembly,
            clean_specs,
            upstream_ids,
            target_idx,
            resolved_target_id,
            det.target_cx_mm - nom.target_cx_mm,
            det.target_cy_mm - nom.target_cy_mm,
        )
        if slm_budget is None:
            reason = "光路中无可用 SLM 进行波前偏折补偿"
        else:
            reason = f"所需偏折角超出 SLM 安全闪耀预算（{slm_budget['budget_pct']:.1f}% > 100%）"
        if knob_info is not None:
            knob_label, unit, rec_delta = knob_info
            msg = (
                f"手动微调 {knob_label} 约 {rec_delta:+.2f} {unit}"
                f"（末端脱靶 {target_offset_mm:.3f} mm，{reason}）"
            )
        else:
            knob_label = f"{resolved_target_id}.dx_mm"
            unit = "mm"
            rec_delta = -(det.target_cx_mm - nom.target_cx_mm)
            msg = f"手动粗调光路使光斑回到靶面中心（末端脱靶 {target_offset_mm:.3f} mm，{reason}）"
        flagged_nodes.add(resolved_target_id)
        items.append(
            {
                "node_id": resolved_target_id,
                "category": "human_must_adjust",
                "severity": "critical",
                "message": msg,
                "target_offset_mm": round(target_offset_mm, 4),
                "recommended_knob": knob_label,
                "recommended_delta": round(float(rec_delta), 3),
                "unit": unit,
            }
        )
    elif (
        not any_clipping
        and slm_budget is not None
        and slm_budget["budget_pct"] <= 100.0
        and (
            target_offset_mm > 2.0 * target_pitch_mm
            or waist_shift_mm > 0.25 * zr_nom_mm
        )
    ):
        sid = slm_budget["slm_node_id"]
        flagged_nodes.add(sid)
        items.append(
            {
                "node_id": sid,
                "category": "slm_absorbable",
                "severity": "warning",
                "message": (
                    f"无需拧动螺丝：可由 {sid} 加载光栅 "
                    f"({slm_budget['tx_mrad']:+.3f}, {slm_budget['ty_mrad']:+.3f}) mrad"
                    + (
                        f" + 透镜 f={slm_budget['focal_length_mm']} mm"
                        if slm_budget["focal_length_mm"] is not None
                        else ""
                    )
                    + f" 吸收（闪耀预算 {slm_budget['budget_pct']:.1f}%）"
                ),
                "compensation": {
                    "slm_node_id": sid,
                    "tx_mrad": slm_budget["tx_mrad"],
                    "ty_mrad": slm_budget["ty_mrad"],
                    "focal_length_mm": slm_budget["focal_length_mm"],
                    "budget_pct": slm_budget["budget_pct"],
                },
            }
        )

    active_chain_ids = [laser_id] + list(det.stage_node_ids)
    for nid in active_chain_ids:
        if nid in flagged_nodes:
            continue
        es = clean_specs[nid]
        has_bias = (
            math.hypot(es["dx_mm"], es["dy_mm"], es["dz_mm"]) > 1e-4
            or math.hypot(es["tilt_x_mrad"], es["tilt_y_mrad"]) > 1e-4
            or abs(es["focal_rel"]) > 1e-5
        )
        if has_bias:
            items.append(
                {
                    "node_id": nid,
                    "category": "twin_absorbable",
                    "severity": "info",
                    "message": f"{nid} 无需拧动螺丝：静态搭建偏置已由数字孪生位形直接吸收",
                }
            )
        else:
            items.append(
                {
                    "node_id": nid,
                    "category": "benign",
                    "severity": "ok",
                    "message": f"{nid} 对准与公差裕度充足",
                }
            )

    summary = {
        "human_must_count": sum(
            1 for it in items if it["category"] == "human_must_adjust"
        ),
        "slm_absorbable_count": sum(
            1 for it in items if it["category"] == "slm_absorbable"
        ),
        "twin_absorbable_count": sum(
            1 for it in items if it["category"] == "twin_absorbable"
        ),
        "benign_count": sum(1 for it in items if it["category"] == "benign"),
    }

    if summary["human_must_count"] > 0:
        overall_status = "action_required"
    elif summary["slm_absorbable_count"] > 0:
        overall_status = "compensable"
    else:
        overall_status = "ready"

    return {
        "has_beam": True,
        "target_node_id": resolved_target_id,
        "overall_status": overall_status,
        "summary": summary,
        "slm_budget": slm_budget,
        "surface_clearances": surface_clearances,
        "items": items,
    }
