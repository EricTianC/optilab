"""Harness-agnostic facility primitives: compact Digest, semantic Diff, and atomic Bench Transaction IR."""

from __future__ import annotations

import copy
import math
from typing import Any, Callable


class RevisionConflictError(RuntimeError):
    """Raised when an optimistic concurrency ``expected_revision`` check fails."""

    def __init__(
        self,
        *,
        expected_revision: int,
        current_revision: int,
        project_id: str,
        expected_project_id: str | None = None,
    ) -> None:
        if expected_project_id is not None and expected_project_id != project_id:
            msg = (
                f"Project mismatch: expected project_id='{expected_project_id}', "
                f"active project_id='{project_id}' (revision={current_revision})."
            )
        else:
            msg = (
                f"Revision conflict: expected_revision={expected_revision}, "
                f"current_revision={current_revision} on project '{project_id}'. "
                f"Run diff since {expected_revision} before retrying."
            )
        super().__init__(msg)
        self.expected_revision = int(expected_revision)
        self.current_revision = int(current_revision)
        self.project_id = str(project_id)
        self.expected_project_id = expected_project_id

    def to_detail(self) -> dict[str, Any]:
        return {
            "code": "revision_conflict",
            "message": str(self),
            "expected_revision": self.expected_revision,
            "current_revision": self.current_revision,
            "project_id": self.project_id,
            "expected_project_id": self.expected_project_id,
        }


class TransactionOpError(ValueError):
    """Structured error raised when an operation inside a Bench Transaction IR batch fails."""

    def __init__(self, *, op_index: int, op: str, code: str, detail: str) -> None:
        super().__init__(f"Transaction op[{op_index}] '{op}' failed ({code}): {detail}")
        self.op_index = int(op_index)
        self.op = str(op)
        self.code = str(code)
        self.detail = str(detail)

    def to_detail(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "op_index": self.op_index,
            "op": self.op,
            "message": self.detail,
        }


_KEY_PARAMS_BY_KIND: dict[str, tuple[str, ...]] = {
    "laser": ("wavelength_nm", "waist_radius_mm", "power_mw", "m2", "polarization_angle_deg", "polarization_phase_deg"),
    "lens": ("focal_length_mm", "aperture_radius_mm"),
    "collimator": ("focal_length_mm", "aperture_radius_mm"),
    "collector": ("focal_length_mm", "aperture_radius_mm"),
    "mirror": ("aperture_radius_mm", "reflectance_s", "reflectance_p"),
    "beamsplitter": ("split_ratio", "aperture_radius_mm"),
    "aperture": ("aperture_radius_mm", "width_mm", "height_mm"),
    "slm": (
        "pixel_pitch_um",
        "res_x",
        "res_y",
        "aperture_radius_mm",
        "polarization_selective",
        "modulation_axis_deg",
    ),
    "camera": (
        "sensor_width_mm",
        "sensor_height_mm",
        "pixel_pitch_um",
        "exposure_ms",
        "nd_od",
        "bit_depth",
        "binning",
    ),
    "polarizer": ("axis_angle_deg", "extinction_ratio", "aperture_radius_mm"),
    "half_wave_plate": ("axis_angle_deg", "retardance_deg", "aperture_radius_mm"),
    "quarter_wave_plate": ("axis_angle_deg", "retardance_deg", "aperture_radius_mm"),
}


def _round_num(val: Any, digits: int = 4) -> Any:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isfinite(f):
            return round(f, digits)
    return val


def _summarize_constraint(c: dict[str, Any]) -> str:
    ctype = str(c.get("type", ""))
    if ctype == "table_plane":
        snap = c.get("snap_grid_mm")
        snap_s = f", snap={snap}mm" if snap else ""
        return f"{c.get('node_id')} on z={_round_num(c.get('height_mm', 100.0), 2)}mm{snap_s}"
    if ctype == "position_pin":
        z_s = f", z={_round_num(c['z_mm'], 2)}" if c.get("z_mm") is not None else ""
        return f"{c.get('node_id')} pin ({_round_num(c.get('x_mm'), 2)}, {_round_num(c.get('y_mm'), 2)}{z_s})mm"
    if ctype == "coaxial":
        return f"{c.get('node_a')}.{c.get('port_a')} <-> {c.get('node_b')}.{c.get('port_b')}"
    if ctype == "axial_distance":
        return (
            f"{c.get('node_a')}.{c.get('port_a')} -> {c.get('node_b')}.{c.get('port_b')} "
            f"L={_round_num(c.get('distance_mm'), 3)}mm"
        )
    if ctype == "mirror_reflection":
        bend = c.get("bend_angle_deg")
        bend_s = f" bend={_round_num(bend, 2)}deg" if bend is not None else ""
        return (
            f"{c.get('in_node')}.{c.get('in_port')} -> {c.get('mirror_node')}.{c.get('mirror_port')} "
            f"-> {c.get('out_node')}.{c.get('out_port')}{bend_s}"
        )
    return ctype


def _nonzero_error_spec(err: dict[str, Any] | None) -> dict[str, float]:
    if not err:
        return {}
    out: dict[str, float] = {}
    for k, v in err.items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if abs(fv) > 1e-9:
            out[k] = round(fv, 5)
    return out


def build_session_digest(
    *,
    project_id: str,
    revision: int,
    last_action: str,
    storage_dir: str,
    project: dict[str, Any],
    solve_report: dict[str, Any] | None,
    segments: list[dict[str, Any]],
    escaped_rays: list[dict[str, Any]],
    gaussian_result: dict[str, Any] | None,
    triage_report: dict[str, Any] | None,
    hardware_status: dict[str, Any] | None,
    human_escalation: dict[str, Any] | None,
    target_node_id: str | None = None,
) -> dict[str, Any]:
    """Build a compact, stage-aware projection of the optical bench suitable for low-noise intelligence loops."""
    stage = str(project.get("workflow_stage", "design"))
    solve = solve_report or {}

    node_summaries: list[dict[str, Any]] = []
    for n in project.get("nodes", []):
        kind = str(n.get("kind", ""))
        pose = n.get("pose") or {}
        params = n.get("params") or {}
        key_names = _KEY_PARAMS_BY_KIND.get(kind, tuple(params.keys())[:4])
        params_summary = {k: _round_num(params[k], 4) for k in key_names if k in params}
        item: dict[str, Any] = {
            "id": n["id"],
            "kind": kind,
            "fixed": bool(n.get("fixed", False)),
            "pose": {
                "x": _round_num(pose.get("x", 0.0), 3),
                "y": _round_num(pose.get("y", 0.0), 3),
                "z": _round_num(pose.get("z", 100.0), 3),
                "rz_deg": _round_num(math.degrees(float(pose.get("rz", 0.0))), 2),
            },
            "params": params_summary,
        }
        rx_deg = round(math.degrees(float(pose.get("rx", 0.0))), 2)
        ry_deg = round(math.degrees(float(pose.get("ry", 0.0))), 2)
        if abs(rx_deg) > 1e-2 or abs(ry_deg) > 1e-2:
            item["pose"]["rx_deg"] = rx_deg
            item["pose"]["ry_deg"] = ry_deg
        nz_err = _nonzero_error_spec(n.get("error_spec"))
        if nz_err:
            item["error_spec"] = nz_err
        if kind == "slm":
            item["geometry_mode"] = n.get("geometry_mode", "transmissive")
            item["modulation_mode"] = n.get("modulation_mode", "phase")
            item["phase_layer_count"] = len(n.get("phase_layers") or [])
        node_summaries.append(item)

    constraint_summaries = [
        {
            "id": c.get("id"),
            "type": c.get("type"),
            "enabled": bool(c.get("enabled", True)),
            "summary": _summarize_constraint(c),
        }
        for c in project.get("constraints", [])
    ]

    seg_summaries = [
        {
            "from": s.get("from_node_id"),
            "to": s.get("to_node_id"),
            "length_mm": _round_num(s.get("length_mm", 0.0), 3),
            "branch_id": s.get("branch_id"),
        }
        for s in segments
    ]
    escaped_summaries = [
        {
            "from": r.get("from_node_id"),
            "port": r.get("from_port"),
            "branch_id": r.get("branch_id"),
        }
        for r in escaped_rays
    ]

    target_summary: dict[str, Any] | None = None
    if gaussian_result and gaussian_result.get("component_reports"):
        reports = gaussian_result["component_reports"]
        chosen = None
        if target_node_id:
            chosen = next((r for r in reports if r.get("node_id") == target_node_id), None)
        if chosen is None:
            chosen = next((r for r in reversed(reports) if r.get("kind") == "camera"), reports[-1])
        if chosen is not None:
            before = chosen.get("before") or {}
            after = chosen.get("after") or {}
            target_summary = {
                "node_id": chosen.get("node_id"),
                "kind": chosen.get("kind"),
                "wx_mm": _round_num(before.get("wx_mm"), 5),
                "wy_mm": _round_num(before.get("wy_mm"), 5),
                "power_mw": _round_num(after.get("power_mw", before.get("power_mw")), 5),
                "transmission": _round_num(
                    after.get("power_transmission", chosen.get("element_transmission")), 5
                ),
                "waist_offset_x_mm": _round_num(before.get("waist_offset_x_mm"), 4),
                "waist_offset_y_mm": _round_num(before.get("waist_offset_y_mm"), 4),
            }

    triage = triage_report or {}
    triage_items = [
        {
            "node_id": it.get("node_id"),
            "category": it.get("category"),
            "clipping_loss": it.get("clipping_loss"),
            "action": it.get("recommendation") or it.get("reason"),
        }
        for it in (triage.get("items") or [])
        if it.get("category") != "benign"
    ][:6]
    clearances = triage.get("surface_clearances") or []
    max_clip_surf = (
        max(clearances, key=lambda c: float(c.get("clipping_loss", 0.0)))
        if clearances
        else None
    )
    triage_compact = {
        "overall_status": triage.get("overall_status", "unknown"),
        "summary": triage.get("summary") or {},
        "max_clipping": (
            {
                "node_id": max_clip_surf.get("node_id"),
                "clipping_loss": max_clip_surf.get("clipping_loss"),
            }
            if max_clip_surf is not None and float(max_clip_surf.get("clipping_loss", 0.0)) > 1e-4
            else None
        ),
        "slm_budget": triage.get("slm_budget"),
        "action_items": triage_items,
    }

    hw = hardware_status or {}
    ext_cams = hw.get("external_cameras") or {}
    local_drivers = hw.get("local_drivers") or {}
    hw_compact = {
        "mode": hw.get("mode", "twin_sim"),
        "slm_phase_revision": hw.get("slm_phase_revision", 1),
        "has_calibration": hw.get("calibration") is not None,
        "slm_corrections": list((hw.get("slm_corrections") or {}).keys()),
        "local_slms": {
            nid: {
                "driver": info.get("driver_name"),
                "resolution": info.get("resolution"),
                "has_base_correction": info.get("has_base_correction"),
            }
            for nid, info in (local_drivers.get("slms") or {}).items()
        },
        "local_cameras": {
            nid: {
                "driver": info.get("driver_name"),
                "resolution": info.get("sensor_resolution"),
                "exposure_ms": info.get("exposure_ms"),
                "auto_exposure": info.get("auto_exposure"),
                "has_dark_frame": info.get("has_dark_frame"),
            }
            for nid, info in (local_drivers.get("cameras") or {}).items()
        },
        "external_cameras": {
            cid: {
                "frame_seq": info.get("frame_seq"),
                "is_synced_to_slm": info.get("is_synced_to_slm"),
                "raw_peak_adu": info.get("raw_peak_adu"),
            }
            for cid, info in ext_cams.items()
        },
    }

    solve_compact = {
        "converged": bool(solve.get("converged", True)),
        "geometry_frozen": bool(solve.get("geometry_frozen", stage != "design")),
        "max_residual": _round_num(solve.get("max_residual", 0.0), 8),
        "dof_remaining": int(solve.get("dof_remaining", 0)),
        "dof_total": int(solve.get("dof_total", 0)),
        "conflicting_constraints": list(solve.get("conflicting_constraints") or [])[:6],
        "unconstrained_modes": list(solve.get("unconstrained_modes") or [])[:6],
    }

    warnings: list[str] = []
    if not solve_compact["converged"]:
        warnings.append(f"solve_not_converged (max_residual={solve_compact['max_residual']})")
    if solve_compact["conflicting_constraints"]:
        warnings.append(f"conflicting_constraints: {len(solve_compact['conflicting_constraints'])}")
    if stage == "design" and solve_compact["dof_remaining"] > 0:
        warnings.append(f"underconstrained: dof_remaining={solve_compact['dof_remaining']}")
    if escaped_summaries:
        warnings.append(f"escaped_rays: {len(escaped_summaries)} outgoing ray(s) miss downstream optics")
    if max_clip_surf is not None and float(max_clip_surf.get("clipping_loss", 0.0)) > 0.02:
        warnings.append(
            f"aperture_clipping: {max_clip_surf['node_id']} loss={100.0 * float(max_clip_surf['clipping_loss']):.1f}%"
        )
    if int((triage_compact["summary"] or {}).get("human_must_count", 0)) > 0:
        warnings.append(
            f"triage_human_must_adjust: {triage_compact['summary']['human_must_count']} item(s)"
        )
    if hw_compact["mode"] == "external_stream":
        if not ext_cams:
            warnings.append("external_stream: no camera frame received yet")
        else:
            unsynced = [cid for cid, info in ext_cams.items() if not info.get("is_synced_to_slm")]
            if unsynced:
                warnings.append(f"external_stream_unsynced: {', '.join(unsynced)}")
    if human_escalation is not None:
        warnings.append(f"human_escalation_active: {human_escalation.get('title')}")

    return {
        "project_id": project_id,
        "name": project.get("name", project_id),
        "revision": revision,
        "workflow_stage": stage,
        "last_action": last_action,
        "storage_dir": storage_dir,
        "bench": copy.deepcopy(project.get("bench") or {}),
        "solve": solve_compact,
        "nodes": node_summaries,
        "constraints": constraint_summaries,
        "beam": {
            "has_beam": bool(seg_summaries),
            "segment_count": len(seg_summaries),
            "segments": seg_summaries,
            "escaped_ray_count": len(escaped_summaries),
            "escaped_rays": escaped_summaries,
            "target": target_summary,
        },
        "triage": triage_compact,
        "hardware": hw_compact,
        "human_escalation": copy.deepcopy(human_escalation),
        "warnings": warnings,
    }


def _diff_flat_dict(
    old: dict[str, Any], new: dict[str, Any], *, tol: float = 1e-6
) -> dict[str, dict[str, Any]]:
    changed: dict[str, dict[str, Any]] = {}
    keys = sorted(set(old.keys()) | set(new.keys()))
    for k in keys:
        ov = old.get(k)
        nv = new.get(k)
        if isinstance(ov, (int, float)) and isinstance(nv, (int, float)) and not isinstance(ov, bool) and not isinstance(nv, bool):
            if abs(float(ov) - float(nv)) <= tol:
                continue
            changed[k] = {"before": _round_num(ov, 5), "after": _round_num(nv, 5)}
        elif ov != nv:
            changed[k] = {"before": ov, "after": nv}
    return changed


def compute_project_diff(
    from_entry: dict[str, Any],
    to_entry: dict[str, Any],
    actions: list[dict[str, Any]],
    *,
    truncated: bool = False,
) -> dict[str, Any]:
    """Compute a compact semantic diff between two recorded session revisions."""
    old_proj = from_entry["project"]
    new_proj = to_entry["project"]

    old_nodes = {n["id"]: n for n in old_proj.get("nodes", [])}
    new_nodes = {n["id"]: n for n in new_proj.get("nodes", [])}
    added_nodes = [
        {"id": nid, "kind": new_nodes[nid].get("kind")}
        for nid in sorted(set(new_nodes) - set(old_nodes))
    ]
    removed_nodes = [
        {"id": nid, "kind": old_nodes[nid].get("kind")}
        for nid in sorted(set(old_nodes) - set(new_nodes))
    ]
    modified_nodes: list[dict[str, Any]] = []
    for nid in sorted(set(old_nodes) & set(new_nodes)):
        on = old_nodes[nid]
        nn = new_nodes[nid]
        delta: dict[str, Any] = {}
        pose_diff = _diff_flat_dict(on.get("pose") or {}, nn.get("pose") or {}, tol=1e-5)
        if pose_diff:
            delta["pose"] = pose_diff
        params_diff = _diff_flat_dict(on.get("params") or {}, nn.get("params") or {}, tol=1e-6)
        if params_diff:
            delta["params"] = params_diff
        err_diff = _diff_flat_dict(on.get("error_spec") or {}, nn.get("error_spec") or {}, tol=1e-6)
        if err_diff:
            delta["error_spec"] = err_diff
        if bool(on.get("fixed", False)) != bool(nn.get("fixed", False)):
            delta["fixed"] = {"before": bool(on.get("fixed", False)), "after": bool(nn.get("fixed", False))}
        for sk in ("geometry_mode", "modulation_mode"):
            if on.get(sk) != nn.get(sk):
                delta[sk] = {"before": on.get(sk), "after": nn.get(sk)}
        if (on.get("phase_layers") or []) != (nn.get("phase_layers") or []):
            old_layers = on.get("phase_layers") or []
            new_layers = nn.get("phase_layers") or []
            delta["phase_layers"] = {
                "before_count": len(old_layers),
                "after_count": len(new_layers),
                "before_ids": [str(l.get("id", "")) for l in old_layers],
                "after_ids": [str(l.get("id", "")) for l in new_layers],
            }
        if delta:
            modified_nodes.append({"id": nid, "kind": nn.get("kind"), "changes": delta})

    old_cs = {c["id"]: c for c in old_proj.get("constraints", [])}
    new_cs = {c["id"]: c for c in new_proj.get("constraints", [])}
    added_cs = [
        {"id": cid, "type": new_cs[cid].get("type"), "summary": _summarize_constraint(new_cs[cid])}
        for cid in sorted(set(new_cs) - set(old_cs))
    ]
    removed_cs = [
        {"id": cid, "type": old_cs[cid].get("type"), "summary": _summarize_constraint(old_cs[cid])}
        for cid in sorted(set(old_cs) - set(new_cs))
    ]
    modified_cs: list[dict[str, Any]] = []
    for cid in sorted(set(old_cs) & set(new_cs)):
        cdiff = _diff_flat_dict(old_cs[cid], new_cs[cid], tol=1e-6)
        if cdiff:
            modified_cs.append({"id": cid, "type": new_cs[cid].get("type"), "changes": cdiff})

    bench_diff = _diff_flat_dict(old_proj.get("bench") or {}, new_proj.get("bench") or {}, tol=1e-6)
    stage_change = (
        {"before": old_proj.get("workflow_stage"), "after": new_proj.get("workflow_stage")}
        if old_proj.get("workflow_stage") != new_proj.get("workflow_stage")
        else None
    )
    name_change = (
        {"before": old_proj.get("name"), "after": new_proj.get("name")}
        if old_proj.get("name") != new_proj.get("name")
        else None
    )
    escalation_changed = from_entry.get("human_escalation") != to_entry.get("human_escalation")

    has_changes = bool(
        from_entry["revision"] != to_entry["revision"]
        or added_nodes
        or removed_nodes
        or modified_nodes
        or added_cs
        or removed_cs
        or modified_cs
        or bench_diff
        or stage_change
        or name_change
        or escalation_changed
    )

    return {
        "from_revision": from_entry["revision"],
        "to_revision": to_entry["revision"],
        "project_id": to_entry["project_id"],
        "project_switched": from_entry["project_id"] != to_entry["project_id"],
        "truncated": truncated,
        "has_changes": has_changes,
        "actions": actions,
        "stage_change": stage_change,
        "name_change": name_change,
        "bench_changes": bench_diff,
        "nodes_added": added_nodes,
        "nodes_removed": removed_nodes,
        "nodes_modified": modified_nodes,
        "constraints_added": added_cs,
        "constraints_removed": removed_cs,
        "constraints_modified": modified_cs,
        "escalation_changed": escalation_changed,
        "human_escalation": copy.deepcopy(to_entry.get("human_escalation")),
    }


def apply_ir_ops_to_draft(
    draft: dict[str, Any],
    ops: list[dict[str, Any]],
    *,
    registry_by_kind: dict[str, dict[str, Any]],
    valid_workflow_stages: tuple[str, ...],
    frozen_stage_error: str,
    default_error_spec: dict[str, float],
    normalize_workflow_stage_fn: Callable[[str | None], str],
    validate_node_param_fn: Callable[[str, str, float], float],
    normalize_error_spec_fn: Callable[[dict[str, Any] | None], dict[str, float]],
    normalize_constraint_fn: Callable[[dict[str, Any]], dict[str, Any]],
    build_assembly_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any],
    plan_alignment_fn: Callable[..., dict[str, float]],
    analyze_triage_fn: Callable[..., dict[str, Any]],
    make_phase_layer_fn: Callable[..., dict[str, Any]],
) -> bool:
    """Execute a closed sequence of typed Bench IR operations on ``draft`` in-place.

    Returns ``True`` if any SLM geometry/modulation/phase layers were modified.
    Raises :class:`TransactionOpError` on the first invalid operation.
    """
    slm_touched = False

    def _next_node_id(kind: str) -> str:
        existing_ids = {n["id"] for n in draft["nodes"]}
        prefix = (
            "cam"
            if kind == "camera"
            else "m"
            if kind == "mirror"
            else "ap"
            if kind == "aperture"
            else "bs"
            if kind == "beamsplitter"
            else kind
        )
        idx = 1
        while f"{prefix}{idx}" in existing_ids:
            idx += 1
        return f"{prefix}{idx}"

    def _next_constraint_id() -> str:
        existing_ids = {c["id"] for c in draft["constraints"]}
        idx = 1
        while f"c_{idx}" in existing_ids:
            idx += 1
        return f"c_{idx}"

    def _prune_constraints_for_nodes(targets: set[str]) -> None:
        kept: list[dict[str, Any]] = []
        for c in draft["constraints"]:
            ctype = c["type"]
            if ctype in ("table_plane", "position_pin") and c.get("node_id") in targets:
                continue
            if ctype == "mirror_reflection" and any(
                c.get(k) in targets for k in ("in_node", "mirror_node", "out_node")
            ):
                continue
            if ctype in ("coaxial", "axial_distance") and any(
                c.get(k) in targets for k in ("node_a", "node_b")
            ):
                continue
            kept.append(c)
        draft["constraints"] = kept

    for idx, raw_op in enumerate(ops):
        if not isinstance(raw_op, dict):
            raise TransactionOpError(
                op_index=idx, op="<invalid>", code="invalid_op", detail="Each operation must be a JSON object."
            )
        op_name = str(raw_op.get("op") or "").strip()
        if not op_name:
            raise TransactionOpError(
                op_index=idx, op="<missing>", code="missing_op", detail="Operation object requires an 'op' field."
            )
        is_frozen = normalize_workflow_stage_fn(draft.get("workflow_stage", "design")) != "design"

        try:
            if op_name == "set_stage":
                stage = str(raw_op.get("stage", ""))
                if stage not in valid_workflow_stages:
                    raise ValueError(
                        f"Invalid workflow_stage '{stage}'. Must be one of {valid_workflow_stages}."
                    )
                draft["workflow_stage"] = stage

            elif op_name == "patch_bench":
                bench = dict(draft.get("bench") or {})
                if raw_op.get("widthMm") is not None:
                    val = float(raw_op["widthMm"])
                    if not math.isfinite(val) or not (300.0 <= val <= 6000.0):
                        raise ValueError("Bench widthMm must be between 300 and 6000 mm.")
                    bench["widthMm"] = val
                if raw_op.get("heightMm") is not None:
                    val = float(raw_op["heightMm"])
                    if not math.isfinite(val) or not (300.0 <= val <= 4000.0):
                        raise ValueError("Bench heightMm must be between 300 and 4000 mm.")
                    bench["heightMm"] = val
                if raw_op.get("gridPitchMm") is not None:
                    val = float(raw_op["gridPitchMm"])
                    if not math.isfinite(val) or not (5.0 <= val <= 100.0):
                        raise ValueError("Bench gridPitchMm must be between 5 and 100 mm.")
                    bench["gridPitchMm"] = val
                if raw_op.get("postHeightMm") is not None:
                    if is_frozen:
                        raise ValueError(frozen_stage_error)
                    val = float(raw_op["postHeightMm"])
                    if not math.isfinite(val) or not (10.0 <= val <= 500.0):
                        raise ValueError("Bench postHeightMm must be between 10 and 500 mm.")
                    bench["postHeightMm"] = val
                if raw_op.get("unitSystem") is not None:
                    us = str(raw_op["unitSystem"])
                    if us not in ("metric", "imperial"):
                        raise ValueError("Bench unitSystem must be 'metric' or 'imperial'.")
                    bench["unitSystem"] = us
                draft["bench"] = bench

            elif op_name == "add_node":
                if is_frozen:
                    raise ValueError(frozen_stage_error)
                kind = str(raw_op.get("kind", ""))
                if kind not in registry_by_kind:
                    raise ValueError(f"Unknown component kind '{kind}'.")
                existing_ids = {n["id"] for n in draft["nodes"]}
                req_id = raw_op.get("id")
                if req_id:
                    nid = str(req_id)
                    if nid in existing_ids:
                        raise ValueError(f"Duplicate node_id '{nid}'.")
                else:
                    nid = _next_node_id(kind)
                merged_params = dict(registry_by_kind[kind]["default_params"])
                for k, v in (raw_op.get("params") or {}).items():
                    merged_params[k] = validate_node_param_fn(kind, k, float(v))
                post_h = float(draft.get("bench", {}).get("postHeightMm", 100.0))
                node_pose = {"x": 0.0, "y": 0.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": 0.0}
                for k in node_pose:
                    pose_in = raw_op.get("pose") or {}
                    if k in pose_in and pose_in[k] is not None:
                        val = float(pose_in[k])
                        if not math.isfinite(val):
                            raise ValueError(f"Non-finite pose value for {nid}.{k}.")
                        node_pose[k] = val
                err_spec = (
                    normalize_error_spec_fn(raw_op.get("error_spec"))
                    if raw_op.get("error_spec") is not None
                    else dict(default_error_spec)
                )
                new_node: dict[str, Any] = {
                    "id": nid,
                    "kind": kind,
                    "pose": node_pose,
                    "fixed": bool(raw_op.get("fixed", False)),
                    "params": merged_params,
                    "error_spec": err_spec,
                }
                if kind == "slm":
                    gmode = str(raw_op.get("geometry_mode") or "transmissive")
                    mmode = str(raw_op.get("modulation_mode") or "phase")
                    if gmode not in ("transmissive", "reflective"):
                        raise ValueError(f"Invalid SLM geometry_mode '{gmode}'.")
                    if mmode not in ("phase", "amplitude"):
                        raise ValueError(f"Invalid SLM modulation_mode '{mmode}'.")
                    new_node["geometry_mode"] = gmode
                    new_node["modulation_mode"] = mmode
                    new_node["phase_layers"] = copy.deepcopy(raw_op.get("phase_layers") or [])
                    slm_touched = True
                draft["nodes"].append(new_node)
                if bool(raw_op.get("auto_table_plane", True)):
                    draft["constraints"].append(
                        {
                            "id": _next_constraint_id(),
                            "enabled": True,
                            "type": "table_plane",
                            "node_id": nid,
                            "height_mm": post_h,
                        }
                    )

            elif op_name == "patch_node":
                nid = str(raw_op.get("node_id") or raw_op.get("id") or "")
                node = next((n for n in draft["nodes"] if n["id"] == nid), None)
                if node is None:
                    raise KeyError(f"Unknown node_id '{nid}'.")
                if is_frozen and (raw_op.get("pose") is not None or raw_op.get("fixed") is not None):
                    raise ValueError(frozen_stage_error)
                if raw_op.get("fixed") is not None:
                    node["fixed"] = bool(raw_op["fixed"])
                if raw_op.get("pose"):
                    for axis in ("x", "y", "z", "rx", "ry", "rz"):
                        if axis in raw_op["pose"] and raw_op["pose"][axis] is not None:
                            val = float(raw_op["pose"][axis])
                            if not math.isfinite(val):
                                raise ValueError(f"Non-finite pose value for {nid}.{axis}.")
                            node["pose"][axis] = val
                if raw_op.get("params"):
                    node_params = node.setdefault("params", {})
                    for k, v in raw_op["params"].items():
                        node_params[k] = validate_node_param_fn(node["kind"], k, float(v))
                if raw_op.get("error_spec") is not None:
                    merged_err = dict(node.get("error_spec") or default_error_spec)
                    merged_err.update(raw_op["error_spec"])
                    node["error_spec"] = normalize_error_spec_fn(merged_err)
                if node["kind"] == "slm":
                    gmode = raw_op.get("geometry_mode")
                    mmode = raw_op.get("modulation_mode")
                    layers = raw_op.get("phase_layers")
                    if gmode is not None:
                        if gmode not in ("transmissive", "reflective"):
                            raise ValueError(f"Invalid SLM geometry_mode '{gmode}'.")
                        if node.get("geometry_mode", "transmissive") != gmode:
                            if is_frozen:
                                raise ValueError(frozen_stage_error)
                            node["geometry_mode"] = gmode
                            valid_ports = {"normal"} if gmode == "reflective" else {"in", "out"}
                            kept: list[dict[str, Any]] = []
                            for c in draft["constraints"]:
                                if c.get("node_a") == nid and c.get("port_a") not in valid_ports:
                                    continue
                                if c.get("node_b") == nid and c.get("port_b") not in valid_ports:
                                    continue
                                if c.get("mirror_node") == nid and c.get("mirror_port") not in valid_ports:
                                    continue
                                if c.get("in_node") == nid and c.get("in_port") not in valid_ports:
                                    continue
                                if c.get("out_node") == nid and c.get("out_port") not in valid_ports:
                                    continue
                                kept.append(c)
                            draft["constraints"] = kept
                    if mmode is not None:
                        if mmode not in ("phase", "amplitude"):
                            raise ValueError(f"Invalid SLM modulation_mode '{mmode}'.")
                        node["modulation_mode"] = mmode
                    if layers is not None:
                        node["phase_layers"] = copy.deepcopy(layers)
                    if gmode is not None or mmode is not None or layers is not None:
                        slm_touched = True

            elif op_name == "remove_node":
                if is_frozen:
                    raise ValueError(frozen_stage_error)
                if "node_ids" in raw_op:
                    targets = {str(x) for x in (raw_op.get("node_ids") or []) if x}
                else:
                    nid = str(raw_op.get("node_id") or raw_op.get("id") or "")
                    targets = {nid} if nid else set()
                if not targets:
                    raise ValueError("remove_node requires 'node_id' or non-empty 'node_ids'.")
                existing = {n["id"] for n in draft["nodes"]}
                missing = targets - existing
                if missing:
                    raise KeyError(f"Unknown node_id(s): {', '.join(sorted(missing))}")
                draft["nodes"] = [n for n in draft["nodes"] if n["id"] not in targets]
                _prune_constraints_for_nodes(targets)

            elif op_name == "add_constraint":
                if is_frozen:
                    raise ValueError(frozen_stage_error)
                c_in = raw_op.get("constraint")
                if isinstance(c_in, dict):
                    c_payload = dict(c_in)
                else:
                    c_payload = {k: v for k, v in raw_op.items() if k != "op" and v is not None}
                c_copy = normalize_constraint_fn(c_payload)
                existing_cids = {c["id"] for c in draft["constraints"]}
                if not c_copy.get("id"):
                    c_copy["id"] = _next_constraint_id()
                elif c_copy["id"] in existing_cids:
                    raise ValueError(f"Duplicate constraint id '{c_copy['id']}'.")
                draft["constraints"].append(c_copy)

            elif op_name == "patch_constraint":
                if is_frozen:
                    raise ValueError(frozen_stage_error)
                cid = str(raw_op.get("constraint_id") or raw_op.get("id") or "")
                c_idx = next((i for i, item in enumerate(draft["constraints"]) if item["id"] == cid), None)
                if c_idx is None:
                    raise KeyError(f"Unknown constraint_id '{cid}'.")
                c = dict(draft["constraints"][c_idx])
                if raw_op.get("enabled") is not None:
                    c["enabled"] = bool(raw_op["enabled"])
                if raw_op.get("distance_mm") is not None:
                    if c["type"] != "axial_distance":
                        raise ValueError(f"Constraint '{cid}' is not axial_distance.")
                    c["distance_mm"] = float(raw_op["distance_mm"])
                if "bend_angle_deg" in raw_op:
                    if c["type"] != "mirror_reflection":
                        raise ValueError(f"Constraint '{cid}' is not mirror_reflection.")
                    if raw_op["bend_angle_deg"] is None:
                        c.pop("bend_angle_deg", None)
                    else:
                        c["bend_angle_deg"] = float(raw_op["bend_angle_deg"])
                if raw_op.get("height_mm") is not None or "snap_grid_mm" in raw_op:
                    if c["type"] != "table_plane":
                        raise ValueError(f"Constraint '{cid}' is not table_plane.")
                    if raw_op.get("height_mm") is not None:
                        c["height_mm"] = float(raw_op["height_mm"])
                    if "snap_grid_mm" in raw_op:
                        if raw_op["snap_grid_mm"] is None:
                            c.pop("snap_grid_mm", None)
                        else:
                            c["snap_grid_mm"] = float(raw_op["snap_grid_mm"])
                if any(k in raw_op for k in ("x_mm", "y_mm", "z_mm")):
                    if c["type"] != "position_pin":
                        raise ValueError(f"Constraint '{cid}' is not position_pin.")
                    if raw_op.get("x_mm") is not None:
                        c["x_mm"] = float(raw_op["x_mm"])
                    if raw_op.get("y_mm") is not None:
                        c["y_mm"] = float(raw_op["y_mm"])
                    if "z_mm" in raw_op:
                        if raw_op["z_mm"] is None:
                            c.pop("z_mm", None)
                        else:
                            c["z_mm"] = float(raw_op["z_mm"])
                if raw_op.get("weight") is not None:
                    c["weight"] = float(raw_op["weight"])
                draft["constraints"][c_idx] = normalize_constraint_fn(c)

            elif op_name == "remove_constraint":
                if is_frozen:
                    raise ValueError(frozen_stage_error)
                cid = str(raw_op.get("constraint_id") or raw_op.get("id") or "")
                if not any(c["id"] == cid for c in draft["constraints"]):
                    raise KeyError(f"Unknown constraint_id '{cid}'.")
                draft["constraints"] = [c for c in draft["constraints"] if c["id"] != cid]

            elif op_name == "align_to_target":
                if is_frozen:
                    raise ValueError(frozen_stage_error)
                nid = str(raw_op.get("node_id") or "")
                tid = str(raw_op.get("target_node_id") or "")
                mode = str(raw_op.get("mode") or "aim")
                branch_id = raw_op.get("branch_id")
                assembly = build_assembly_fn(draft["nodes"], draft["constraints"])
                pose = plan_alignment_fn(assembly, nid, tid, mode, branch_id)
                changed_id = nid if mode == "aim" else tid
                next(node for node in draft["nodes"] if node["id"] == changed_id)["pose"] = pose

            elif op_name == "set_slm_layers":
                nid = str(raw_op.get("node_id") or "")
                node = next((n for n in draft["nodes"] if n["id"] == nid), None)
                if node is None:
                    raise KeyError(f"Unknown node_id '{nid}'.")
                if node["kind"] != "slm":
                    raise ValueError(f"Node '{nid}' is kind '{node['kind']}', not 'slm'.")
                layers = raw_op.get("layers")
                if not isinstance(layers, list):
                    raise ValueError("set_slm_layers requires 'layers' list.")
                node["phase_layers"] = copy.deepcopy(layers)
                slm_touched = True

            elif op_name == "apply_slm_compensation":
                assembly = build_assembly_fn(draft["nodes"], draft["constraints"])
                error_specs = {
                    n["id"]: normalize_error_spec_fn(n.get("error_spec"))
                    for n in draft["nodes"]
                }
                report = analyze_triage_fn(
                    assembly, error_specs, target_node_id=raw_op.get("target_node_id")
                )
                budget = report.get("slm_budget")
                if budget is None:
                    raise ValueError("No SLM in active optical path.")
                sid = str(budget["slm_node_id"])
                req_sid = raw_op.get("slm_node_id")
                if req_sid is not None and req_sid != sid:
                    raise ValueError(f"SLM '{req_sid}' is not the active upstream SLM ('{sid}').")
                if float(budget["budget_pct"]) > 100.0:
                    raise ValueError(
                        "Required SLM deflection exceeds safe Nyquist blaze budget; perform manual coarse alignment first."
                    )
                node = next((n for n in draft["nodes"] if n["id"] == sid), None)
                if node is None:
                    raise KeyError(f"Unknown node_id '{sid}'.")
                existing = [
                    layer
                    for layer in (node.get("phase_layers") or [])
                    if layer.get("id") not in ("triage_align_grating", "triage_align_lens")
                ]
                existing.append(
                    make_phase_layer_fn(
                        "grating",
                        {"tx_mrad": float(budget["tx_mrad"]), "ty_mrad": float(budget["ty_mrad"])},
                        layer_id="triage_align_grating",
                    )
                )
                if budget.get("focal_length_mm") is not None:
                    existing.append(
                        make_phase_layer_fn(
                            "lens",
                            {"focal_length_mm": float(budget["focal_length_mm"])},
                            layer_id="triage_align_lens",
                        )
                    )
                node["phase_layers"] = existing
                slm_touched = True

            else:
                raise TransactionOpError(
                    op_index=idx,
                    op=op_name,
                    code="unknown_op",
                    detail=(
                        f"Unsupported op '{op_name}'. Supported ops: set_stage, patch_bench, add_node, "
                        "patch_node, remove_node, add_constraint, patch_constraint, remove_constraint, "
                        "align_to_target, set_slm_layers, apply_slm_compensation."
                    ),
                )
        except TransactionOpError:
            raise
        except KeyError as exc:
            raise TransactionOpError(
                op_index=idx, op=op_name, code="not_found", detail=str(exc).strip("'")
            ) from exc
        except ValueError as exc:
            msg = str(exc)
            code = "stage_frozen" if msg == frozen_stage_error else "validation_error"
            raise TransactionOpError(op_index=idx, op=op_name, code=code, detail=msg) from exc

    return slm_touched
