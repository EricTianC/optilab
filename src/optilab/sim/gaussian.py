"""3D astigmatic Gaussian beam complex q-parameter & generalized ABCD propagation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np

from optilab.cad.constraints import LENS_FOCAL_DEFAULTS_MM, LENS_KINDS, OpticalBenchAssembly, OpticalSegment


def complex_q_from_waist(
    w0_mm: float,
    z_offset_mm: float,
    wavelength_mm: float,
    m2: float = 1.0,
) -> complex:
    """Construct complex beam parameter q = z + i * z_R from waist w0 and offset from waist."""
    z_r = math.pi * (w0_mm ** 2) / (m2 * wavelength_mm)
    return complex(float(z_offset_mm), float(z_r))


def spot_radius_mm(q: complex, wavelength_mm: float, m2: float = 1.0) -> float:
    """Compute 1/e^2 beam intensity radius w(z) in mm from complex q."""
    inv_q = 1.0 / q
    if inv_q.imag >= 0:
        return float("inf")
    return math.sqrt(-m2 * wavelength_mm / (math.pi * inv_q.imag))


def curvature_radius_mm(q: complex) -> float:
    """Compute wavefront radius of curvature R(z) in mm from complex q."""
    inv_q = 1.0 / q
    if abs(inv_q.real) < 1e-12:
        return float("inf")
    return 1.0 / inv_q.real


def waist_radius_mm(q: complex, wavelength_mm: float, m2: float = 1.0) -> float:
    """Compute equivalent waist radius w0 from imaginary part of q (Rayleigh range)."""
    z_r = max(q.imag, 1e-15)
    return math.sqrt(m2 * wavelength_mm * z_r / math.pi)


def waist_offset_mm(q: complex) -> float:
    """Distance from current plane to beam waist (-Re(q)); positive means waist is downstream."""
    return -float(q.real)


def rayleigh_range_mm(q: complex) -> float:
    """Rayleigh range z_R = Im(q) in mm."""
    return float(q.imag)


def divergence_half_angle_rad(q: complex, wavelength_mm: float, m2: float = 1.0) -> float:
    """Far-field 1/e^2 half-angle divergence theta = M^2 * lambda / (pi * w0)."""
    w0 = waist_radius_mm(q, wavelength_mm, m2)
    return m2 * wavelength_mm / (math.pi * max(w0, 1e-15))


def abcd_propagate_q(q: complex, A: float, B: float, C: float, D: float) -> complex:
    """Transform complex q parameter through ray-transfer matrix [[A, B], [C, D]]."""
    return (A * q + B) / (C * q + D)


@dataclass
class GaussianBeamState:
    """Instantaneous 3D astigmatic Gaussian beam state along the optical axis."""

    wavelength_nm: float
    z_mm: float
    qx: complex
    qy: complex
    m2_x: float = 1.0
    m2_y: float = 1.0
    gouy_phase_rad: float = 0.0
    power_transmission: float = 1.0
    power_mw: float = 10.0

    @property
    def wavelength_mm(self) -> float:
        return self.wavelength_nm * 1e-6

    @property
    def wx_mm(self) -> float:
        return spot_radius_mm(self.qx, self.wavelength_mm, self.m2_x)

    @property
    def wy_mm(self) -> float:
        return spot_radius_mm(self.qy, self.wavelength_mm, self.m2_y)

    @property
    def rx_mm(self) -> float:
        return curvature_radius_mm(self.qx)

    @property
    def ry_mm(self) -> float:
        return curvature_radius_mm(self.qy)

    @property
    def waist_x_mm(self) -> float:
        return waist_radius_mm(self.qx, self.wavelength_mm, self.m2_x)

    @property
    def waist_y_mm(self) -> float:
        return waist_radius_mm(self.qy, self.wavelength_mm, self.m2_y)

    @property
    def rayleigh_x_mm(self) -> float:
        return rayleigh_range_mm(self.qx)

    @property
    def rayleigh_y_mm(self) -> float:
        return rayleigh_range_mm(self.qy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "z_mm": float(self.z_mm),
            "wx_mm": float(self.wx_mm),
            "wy_mm": float(self.wy_mm),
            "rx_mm": None if math.isinf(self.rx_mm) else float(self.rx_mm),
            "ry_mm": None if math.isinf(self.ry_mm) else float(self.ry_mm),
            "waist_x_mm": float(self.waist_x_mm),
            "waist_y_mm": float(self.waist_y_mm),
            "waist_offset_x_mm": float(waist_offset_mm(self.qx)),
            "waist_offset_y_mm": float(waist_offset_mm(self.qy)),
            "rayleigh_x_mm": float(self.rayleigh_x_mm),
            "rayleigh_y_mm": float(self.rayleigh_y_mm),
            "gouy_phase_rad": float(self.gouy_phase_rad),
            "power_transmission": float(self.power_transmission),
            "power_mw": round(float(self.power_mw), 5),
        }


@dataclass
class BeamSamplePoint:
    """3D sampled point along the beam envelope for visualization & diagnostics."""

    z_mm: float
    position_mm: list[float]
    wx_mm: float
    wy_mm: float
    rx_mm: float | None
    ry_mm: float | None
    gouy_phase_rad: float
    power_transmission: float
    branch_id: str = "main"

@dataclass
class ComponentBeamReport:
    """Beam metrics immediately after passing through an optical component."""

    node_id: str
    kind: str
    z_mm: float
    state_before: GaussianBeamState
    state_after: GaussianBeamState
    aperture_radius_mm: float
    clipping_ratio: float
    element_transmission: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "z_mm": float(self.z_mm),
            "aperture_radius_mm": float(self.aperture_radius_mm),
            "clipping_ratio": float(self.clipping_ratio),
            "element_transmission": float(self.element_transmission),
            "before": self.state_before.to_dict(),
            "after": self.state_after.to_dict(),
        }


@dataclass
class GaussianSimulationResult:
    """Complete ABCD/q simulation result across the optical bench."""

    wavelength_nm: float
    segments: list[OpticalSegment]
    samples: list[BeamSamplePoint]
    component_reports: list[ComponentBeamReport]
    final_state: GaussianBeamState
    warnings: list[str] = field(default_factory=list)
    source_power_mw: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wavelength_nm": float(self.wavelength_nm),
            "source_power_mw": float(self.source_power_mw),
            "segments": [s.to_dict() for s in self.segments],
            "samples": [
                {
                    "z_mm": s.z_mm,
                    "position_mm": s.position_mm,
                    "wx_mm": s.wx_mm,
                    "wy_mm": s.wy_mm,
                    "rx_mm": s.rx_mm,
                    "ry_mm": s.ry_mm,
                    "gouy_phase_rad": s.gouy_phase_rad,
                    "power_transmission": s.power_transmission,
                    "branch_id": s.branch_id,
                }
                for s in self.samples
            ],
            "component_reports": [r.to_dict() for r in self.component_reports],
            "final_state": self.final_state.to_dict(),
            "warnings": self.warnings,
        }


def _gouy_delta(q_start: complex, q_end: complex) -> float:
    phi_start = math.atan2(q_start.real, q_start.imag)
    phi_end = math.atan2(q_end.real, q_end.imag)
    return phi_end - phi_start


def propagate_gaussian_workbench(
    assembly: OpticalBenchAssembly,
    sample_points_per_segment: int = 25,
    source_id: str | None = None,
) -> GaussianSimulationResult:
    """Trace the CAD axis with scalar Gaussian q-parameters; ignore polarization transformations."""
    segments = assembly.trace_optical_axis(source_id=source_id)
    if not segments:
        raise ValueError("No optical propagation segments found in assembly.")

    laser_id = segments[0].from_node_id
    laser = assembly.nodes[laser_id]
    wavelength_nm = float(laser.params.get("wavelength_nm", 632.8))
    if wavelength_nm <= 0.0:
        raise ValueError(f"Laser '{laser_id}' wavelength_nm must be > 0 (got {wavelength_nm}).")
    wavelength_mm = wavelength_nm * 1e-6
    w0 = float(laser.params.get("waist_radius_mm", 0.5))
    if w0 <= 0.0:
        raise ValueError(f"Laser '{laser_id}' waist_radius_mm must be > 0 (got {w0}).")
    m2 = float(laser.params.get("m2", 1.0))
    if m2 <= 0.0:
        raise ValueError(f"Laser '{laser_id}' m2 must be > 0 (got {m2}).")
    z0_offset = float(laser.params.get("waist_offset_mm", 0.0))
    source_power_mw = float(laser.params.get("power_mw", 10.0))
    if source_power_mw <= 0.0:
        raise ValueError(f"Laser '{laser_id}' power_mw must be > 0 (got {source_power_mw}).")

    q_init = complex_q_from_waist(w0, z0_offset, wavelength_mm, m2=m2)
    init_state = GaussianBeamState(
        wavelength_nm=wavelength_nm,
        z_mm=0.0,
        qx=q_init,
        qy=q_init,
        m2_x=m2,
        m2_y=m2,
        gouy_phase_rad=0.0,
        power_transmission=1.0,
        power_mw=source_power_mw,
    )

    samples: list[BeamSamplePoint] = []
    reports: list[ComponentBeamReport] = []
    warnings: list[str] = []
    outgoing_states: dict[int, GaussianBeamState] = {}
    last_state = init_state

    for seg_idx, seg in enumerate(segments):
        if seg.parent_segment_index is None:
            curr_state = init_state
            parent_power = 1.0
        else:
            curr_state = outgoing_states[seg.parent_segment_index]
            parent_power = max(segments[seg.parent_segment_index].branch_power, 1e-12)

        split_factor = seg.branch_power / parent_power if seg.parent_segment_index is not None else seg.branch_power
        start_power = curr_state.power_transmission * split_factor

        n_pts = max(2, sample_points_per_segment)
        s_vals = np.linspace(0.0, seg.length_mm, n_pts)
        for idx, s in enumerate(s_vals):
            if idx == 0 and seg.parent_segment_index is None and samples:
                continue
            s_f = float(s)
            qx_s = abcd_propagate_q(curr_state.qx, 1.0, s_f, 0.0, 1.0)
            qy_s = abcd_propagate_q(curr_state.qy, 1.0, s_f, 0.0, 1.0)
            dg = 0.5 * (_gouy_delta(curr_state.qx, qx_s) + _gouy_delta(curr_state.qy, qy_s))
            pos = (seg.start_mm + s_f * seg.direction).tolist()
            wx = spot_radius_mm(qx_s, wavelength_mm, curr_state.m2_x)
            wy = spot_radius_mm(qy_s, wavelength_mm, curr_state.m2_y)
            rx = curvature_radius_mm(qx_s)
            ry = curvature_radius_mm(qy_s)
            samples.append(
                BeamSamplePoint(
                    z_mm=curr_state.z_mm + s_f,
                    position_mm=[float(pos[0]), float(pos[1]), float(pos[2])],
                    wx_mm=wx,
                    wy_mm=wy,
                    rx_mm=None if math.isinf(rx) else rx,
                    ry_mm=None if math.isinf(ry) else ry,
                    gouy_phase_rad=curr_state.gouy_phase_rad + dg,
                    power_transmission=start_power,
                    branch_id=seg.branch_id,
                )
            )

        qx_end = abcd_propagate_q(curr_state.qx, 1.0, seg.length_mm, 0.0, 1.0)
        qy_end = abcd_propagate_q(curr_state.qy, 1.0, seg.length_mm, 0.0, 1.0)
        dg_seg = 0.5 * (_gouy_delta(curr_state.qx, qx_end) + _gouy_delta(curr_state.qy, qy_end))

        state_before = GaussianBeamState(
            wavelength_nm=wavelength_nm,
            z_mm=curr_state.z_mm + seg.length_mm,
            qx=qx_end,
            qy=qy_end,
            m2_x=curr_state.m2_x,
            m2_y=curr_state.m2_y,
            gouy_phase_rad=curr_state.gouy_phase_rad + dg_seg,
            power_transmission=start_power,
            power_mw=source_power_mw * start_power,
        )

        node = assembly.nodes[seg.to_node_id]
        ap_r = float(node.params.get("aperture_radius_mm", 12.7))
        if ap_r <= 0.0:
            raise ValueError(f"Component '{node.id}' aperture_radius_mm must be > 0 (got {ap_r}).")

        if node.kind == "aperture" and node.meta.get("aperture_shape") == "rectangular":
            half_wx = 0.5 * max(float(node.params.get("width_mm", 2.0 * ap_r)), 0.1)
            half_wy = 0.5 * max(float(node.params.get("height_mm", 2.0 * ap_r)), 0.1)
            tx_ap = math.erf(math.sqrt(2.0) * half_wx / max(state_before.wx_mm, 1e-12))
            ty_ap = math.erf(math.sqrt(2.0) * half_wy / max(state_before.wy_mm, 1e-12))
            elem_trans = tx_ap * ty_ap
            clip_ratio = max(state_before.wx_mm / half_wx, state_before.wy_mm / half_wy)
            eff_ap = min(half_wx, half_wy)
        else:
            w_eff = max(1e-12, math.sqrt(state_before.wx_mm * state_before.wy_mm))
            clip_ratio = max(state_before.wx_mm, state_before.wy_mm) / max(ap_r, 1e-12)
            elem_trans = 1.0 - math.exp(-2.0 * (ap_r ** 2) / (w_eff ** 2))
            eff_ap = ap_r

        if eff_ap < 1.5 * max(state_before.wx_mm, state_before.wy_mm):
            warnings.append(
                f"Aperture clipping at '{node.id}': w_max={max(state_before.wx_mm, state_before.wy_mm):.3f} mm "
                f"vs R_ap={eff_ap:.3f} mm (T={elem_trans:.4f})."
            )

        qx_after, qy_after = qx_end, qy_end
        if node.kind in LENS_KINDS:
            f = float(node.params.get("focal_length_mm", LENS_FOCAL_DEFAULTS_MM[node.kind]))
            if abs(f) < 1e-6:
                raise ValueError(f"Lens '{node.id}' focal_length_mm cannot be zero.")
            cos_theta = max(0.1, abs(math.cos(seg.incidence_angle_rad)))
            ft = f * cos_theta
            fs = f / cos_theta
            qx_after = abcd_propagate_q(qx_end, 1.0, 0.0, -1.0 / ft, 1.0)
            qy_after = abcd_propagate_q(qy_end, 1.0, 0.0, -1.0 / fs, 1.0)
        elif node.kind == "mirror":
            roc = float(node.params.get("roc_mm", float("inf")))
            if math.isfinite(roc) and abs(roc) > 1e-9:
                f = 0.5 * roc
                cos_theta = max(0.1, abs(math.cos(seg.incidence_angle_rad)))
                ft = f * cos_theta
                fs = f / cos_theta
                qx_after = abcd_propagate_q(qx_end, 1.0, 0.0, -1.0 / ft, 1.0)
                qy_after = abcd_propagate_q(qy_end, 1.0, 0.0, -1.0 / fs, 1.0)
        elif node.kind == "slm":
            layers = node.meta.get("phase_layers", [])
            diopter = 0.0
            for layer in layers:
                if layer.get("enabled", True) and layer.get("kind") == "lens":
                    f_slm = float(layer.get("params", {}).get("focal_length_mm", 500.0))
                    if abs(f_slm) >= 1e-3:
                        diopter += 1.0 / f_slm
            if abs(diopter) > 1e-9:
                cos_theta = max(0.2, abs(math.cos(seg.incidence_angle_rad))) if node.meta.get("geometry_mode") == "reflective" else 1.0
                qx_after = abcd_propagate_q(qx_end, 1.0, 0.0, -diopter / cos_theta, 1.0)
                qy_after = abcd_propagate_q(qy_end, 1.0, 0.0, -diopter * cos_theta, 1.0)

        state_after = GaussianBeamState(
            wavelength_nm=wavelength_nm,
            z_mm=state_before.z_mm,
            qx=qx_after,
            qy=qy_after,
            m2_x=state_before.m2_x,
            m2_y=state_before.m2_y,
            gouy_phase_rad=state_before.gouy_phase_rad,
            power_transmission=state_before.power_transmission * elem_trans,
            power_mw=source_power_mw * (state_before.power_transmission * elem_trans),
        )
        outgoing_states[seg_idx] = state_after
        last_state = state_after

        reports.append(
            ComponentBeamReport(
                node_id=node.id,
                kind=node.kind,
                z_mm=state_after.z_mm,
                state_before=state_before,
                state_after=state_after,
                aperture_radius_mm=eff_ap,
                clipping_ratio=clip_ratio,
                element_transmission=elem_trans,
            )
        )

    curr_state = last_state
    return GaussianSimulationResult(
        wavelength_nm=wavelength_nm,
        segments=segments,
        samples=samples,
        component_reports=reports,
        final_state=curr_state,
        warnings=warnings,
        source_power_mw=source_power_mw,
    )
