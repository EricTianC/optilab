"""Coherent Jones optics with exp(-i omega t) time dependence.

Vectors are electric-field amplitudes in transverse column axes (e1, e2),
with e1 cross e2 pointing along propagation. Angles run from e1 toward e2.
Positive retardance multiplies the perpendicular amplitude by exp(+i retardance).
S3 = 2 Im(conj(E1) E2); mirror reflectances are intensities, and mirror
phases are phases of the electric-field s/p coefficients.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np


SOURCE_DEFAULTS = {"polarization_angle_deg": 0.0, "polarization_phase_deg": 0.0}
MIRROR_DEFAULTS = {
    "reflectance_s": 1.0,
    "reflectance_p": 1.0,
    "phase_s_deg": 0.0,
    "phase_p_deg": 180.0,
}
SLM_DEFAULTS = {"polarization_selective": 0.0, "modulation_axis_deg": 0.0}


def source_jones(params: Mapping[str, float]) -> np.ndarray:
    """Return a unit-power source Jones vector; source power is separate."""
    angle = math.radians(float(params.get("polarization_angle_deg", SOURCE_DEFAULTS["polarization_angle_deg"])))
    phase = math.radians(float(params.get("polarization_phase_deg", SOURCE_DEFAULTS["polarization_phase_deg"])))
    return np.array([math.cos(angle), math.sin(angle) * np.exp(1j * phase)], dtype=complex)


def axis_projector(angle_deg: float) -> np.ndarray:
    """Project onto the linear axis at angle_deg from transverse e1 toward e2."""
    angle = math.radians(angle_deg)
    axis = np.array([math.cos(angle), math.sin(angle)])
    return np.outer(axis, axis)


def element_jones(kind: str, params: Mapping[str, float]) -> np.ndarray:
    """Return the local Jones matrix; unrecognized kinds are identity.

    Polarizer extinction_ratio is the blocked/pass intensity ratio. The
    waveplate axis_angle_deg identifies the zero-retardance eigenaxis.
    """
    along = axis_projector(float(params.get("axis_angle_deg", 0.0)))
    across = np.eye(2) - along
    if kind == "polarizer":
        leakage = float(params.get("extinction_ratio", 0.0))
        if not 0.0 <= leakage <= 1.0:
            raise ValueError("Polarizer extinction_ratio must lie in [0, 1].")
        return along + math.sqrt(leakage) * across
    if kind in {"half_wave_plate", "quarter_wave_plate"}:
        default = 180.0 if kind == "half_wave_plate" else 90.0
        retardance = math.radians(float(params.get("retardance_deg", default)))
        return along + np.exp(1j * retardance) * across
    return np.eye(2, dtype=complex)


def transverse_basis(direction: np.ndarray, preferred_axis: np.ndarray | None = None) -> np.ndarray:
    """Return a right-handed (3, 2) frame with preferred_axis projected onto e1."""
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        raise ValueError("Propagation direction cannot be zero.")
    d = d / norm
    preferred = np.array([0.0, 1.0, 0.0]) if preferred_axis is None else np.asarray(preferred_axis, dtype=float)
    e1 = preferred - np.dot(preferred, d) * d
    if np.linalg.norm(e1) < 1e-10:
        fallback = np.eye(3)[int(np.argmin(np.abs(d)))]
        e1 = fallback - np.dot(fallback, d) * d
    e1 /= np.linalg.norm(e1)
    return np.column_stack((e1, np.cross(d, e1)))


def local_axis_angle_deg(angle_deg: float, rotation: np.ndarray, basis: np.ndarray) -> float:
    """Rotate in the plate's local Y/Z plane, then project onto the ray frame."""
    angle = math.radians(angle_deg)
    axis = math.cos(angle) * rotation[:, 1] + math.sin(angle) * rotation[:, 2]
    projected = basis.T @ axis
    if np.linalg.norm(projected) < 1e-8:
        raise ValueError("Local polarization axis is parallel to propagation.")
    return math.degrees(math.atan2(float(projected[1]), float(projected[0])))


def mirror_jones(
    direction_in: np.ndarray,
    direction_out: np.ndarray,
    basis_in: np.ndarray,
    basis_out: np.ndarray,
    params: Mapping[str, float],
) -> np.ndarray:
    """Map incoming to outgoing Jones coordinates for a specular fold.

    s = unit(d_in cross d_out), p = s cross d. At normal incidence use
    the incoming e1 as s. Defaults (r_s=+1, r_p=-1) model an ideal mirror.
    """
    incoming = np.asarray(direction_in, dtype=float)
    outgoing = np.asarray(direction_out, dtype=float)
    incoming = incoming / np.linalg.norm(incoming)
    outgoing = outgoing / np.linalg.norm(outgoing)
    s = np.cross(incoming, outgoing)
    s_norm = float(np.linalg.norm(s))
    s = basis_in[:, 0] if s_norm < 1e-10 else s / s_norm
    p_in = np.cross(s, incoming)
    p_out = np.cross(s, outgoing)
    reflectances = [float(params.get(key, MIRROR_DEFAULTS[key])) for key in ("reflectance_s", "reflectance_p")]
    if any(not 0.0 <= r <= 1.0 for r in reflectances):
        raise ValueError("Mirror intensity reflectances must lie in [0, 1].")
    phases = [float(params.get(key, MIRROR_DEFAULTS[key])) for key in ("phase_s_deg", "phase_p_deg")]
    coefficients = np.sqrt(reflectances) * np.exp(1j * np.deg2rad(phases))
    incident_sp = np.column_stack((s, p_in))
    outgoing_sp = np.column_stack((s, p_out))
    return (basis_out.T @ outgoing_sp * coefficients) @ incident_sp.T @ basis_in


def stokes_from_moments(p1: float, p2: float, coherence: complex) -> dict[str, float]:
    """Convert component powers and integrated conj(E1) E2 to Stokes."""
    s0 = p1 + p2
    s1, s2, s3 = p1 - p2, 2.0 * coherence.real, 2.0 * coherence.imag
    degree = min(1.0, math.hypot(s1, s2, s3) / s0) if s0 > 0.0 else 0.0
    return {"s0": s0, "s1": s1, "s2": s2, "s3": s3, "degree_of_polarization": degree}


def stokes_from_field(field: np.ndarray, pixel_area: float = 1.0) -> dict[str, float]:
    """Integrate a Jones vector or (2, ...) field without renormalizing."""
    first, second = np.asarray(field)
    p1 = float(np.sum(np.abs(first) ** 2)) * pixel_area
    p2 = float(np.sum(np.abs(second) ** 2)) * pixel_area
    coherence = complex(np.sum(np.conj(first) * second)) * pixel_area
    return stokes_from_moments(p1, p2, coherence)
