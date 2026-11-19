"""Optical component ports, SolidWorks-style SE(3) geometric constraints, and solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np
from scipy.optimize import least_squares

from optilab.core.se3 import Pose6D

LensKind = Literal["lens", "collimator", "collector"]
PolarizationKind = Literal["polarizer", "half_wave_plate", "quarter_wave_plate"]
InstrumentKind = Literal[
    "laser", LensKind, "mirror", "slm", "camera", "aperture", "beamsplitter", PolarizationKind
]

LENS_FOCAL_DEFAULTS_MM: dict[LensKind, float] = {"lens": 100.0, "collimator": 18.0, "collector": 50.0}
LENS_KINDS = frozenset(LENS_FOCAL_DEFAULTS_MM)
POLARIZATION_KINDS = frozenset({"polarizer", "half_wave_plate", "quarter_wave_plate"})


@dataclass
class OpticalPort:
    """Directed optical port defined in the parent instrument's local frame."""

    name: str
    local_position: np.ndarray
    local_direction: np.ndarray

    def __post_init__(self) -> None:
        self.local_position = np.asarray(self.local_position, dtype=np.float64)
        d = np.asarray(self.local_direction, dtype=np.float64)
        norm = float(np.linalg.norm(d))
        if norm < 1e-12:
            raise ValueError(f"Port '{self.name}' direction vector cannot be zero.")
        self.local_direction = d / norm

    def world_position(self, T: np.ndarray) -> np.ndarray:
        return T[:3, :3] @ self.local_position + T[:3, 3]

    def world_direction(self, T: np.ndarray) -> np.ndarray:
        d = T[:3, :3] @ self.local_direction
        return d / max(float(np.linalg.norm(d)), 1e-15)


@dataclass
class InstrumentNode:
    """Rigid optical component on the optical bench with ports and physical parameters."""

    id: str
    kind: InstrumentKind
    pose: Pose6D = field(default_factory=Pose6D)
    fixed: bool = False
    ports: dict[str, OpticalPort] = field(default_factory=dict)
    params: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    def get_port(self, port_name: str) -> OpticalPort:
        if port_name not in self.ports:
            avail = ", ".join(sorted(self.ports.keys()))
            raise KeyError(
                f"Instrument '{self.id}' has no port '{port_name}'. Available ports: [{avail}]"
            )
        return self.ports[port_name]

    def world_port_position(self, port_name: str, T: np.ndarray | None = None) -> np.ndarray:
        mat = self.pose.to_matrix() if T is None else T
        return self.get_port(port_name).world_position(mat)

    def world_port_direction(self, port_name: str, T: np.ndarray | None = None) -> np.ndarray:
        mat = self.pose.to_matrix() if T is None else T
        return self.get_port(port_name).world_direction(mat)


def make_laser_source(
    node_id: str,
    pose: Pose6D | None = None,
    fixed: bool = True,
    wavelength_nm: float = 632.8,
    waist_radius_mm: float = 0.5,
    m2: float = 1.0,
    power_mw: float = 10.0,
    *,
    polarization_angle_deg: float = 0.0,
    polarization_phase_deg: float = 0.0,
) -> InstrumentNode:
    return InstrumentNode(
        id=node_id,
        kind="laser",
        pose=pose or Pose6D(),
        fixed=fixed,
        ports={
            "out": OpticalPort("out", np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        },
        params={
            "wavelength_nm": float(wavelength_nm),
            "waist_radius_mm": float(waist_radius_mm),
            "m2": float(m2),
            "power_mw": float(power_mw),
            "polarization_angle_deg": float(polarization_angle_deg),
            "polarization_phase_deg": float(polarization_phase_deg),
        },
    )


def _make_inline_optic(
    node_id: str,
    kind: LensKind | PolarizationKind,
    params: dict[str, float],
    pose: Pose6D | None,
    fixed: bool,
) -> InstrumentNode:
    return InstrumentNode(
        id=node_id,
        kind=kind,
        pose=pose or Pose6D(),
        fixed=fixed,
        ports={
            "in": OpticalPort("in", np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
            "out": OpticalPort("out", np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        },
        params=params,
    )


def make_thin_lens(
    node_id: str,
    focal_length_mm: float | None = None,
    aperture_radius_mm: float = 12.7,
    pose: Pose6D | None = None,
    fixed: bool = False,
    *,
    kind: LensKind = "lens",
) -> InstrumentNode:
    """Make an equivalent thin lens, optionally labeled as a collimator or collector."""
    default_focal_mm = LENS_FOCAL_DEFAULTS_MM[kind]
    return _make_inline_optic(
        node_id,
        kind,
        {
            "focal_length_mm": default_focal_mm if focal_length_mm is None else float(focal_length_mm),
            "aperture_radius_mm": float(aperture_radius_mm),
        },
        pose,
        fixed,
    )


def make_polarization_optic(
    node_id: str,
    kind: PolarizationKind,
    aperture_radius_mm: float = 12.7,
    axis_angle_deg: float = 0.0,
    pose: Pose6D | None = None,
    fixed: bool = False,
    *,
    extinction_ratio: float = 0.0,
    retardance_deg: float | None = None,
) -> InstrumentNode:
    """Make an inline polarizer or retarder. Extinction is a leakage intensity fraction."""
    params = {
        "aperture_radius_mm": float(aperture_radius_mm),
        "axis_angle_deg": float(axis_angle_deg),
    }
    if kind == "polarizer":
        params["extinction_ratio"] = float(extinction_ratio)
    elif kind in POLARIZATION_KINDS:
        default_retardance_deg = 180.0 if kind == "half_wave_plate" else 90.0
        params["retardance_deg"] = default_retardance_deg if retardance_deg is None else float(retardance_deg)
    else:
        raise ValueError(f"Unsupported polarization optic kind '{kind}'.")
    return _make_inline_optic(node_id, kind, params, pose, fixed)


def make_mirror(
    node_id: str,
    aperture_radius_mm: float = 12.7,
    roc_mm: float = float("inf"),
    pose: Pose6D | None = None,
    fixed: bool = False,
    *,
    reflectance_s: float = 1.0,
    reflectance_p: float = 1.0,
    phase_s_deg: float = 0.0,
    phase_p_deg: float = 180.0,
) -> InstrumentNode:
    return InstrumentNode(
        id=node_id,
        kind="mirror",
        pose=pose or Pose6D(),
        fixed=fixed,
        ports={
            "normal": OpticalPort(
                "normal", np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])
            ),
        },
        params={
            "aperture_radius_mm": float(aperture_radius_mm),
            "roc_mm": float(roc_mm),
            "reflectance_s": float(reflectance_s),
            "reflectance_p": float(reflectance_p),
            "phase_s_deg": float(phase_s_deg),
            "phase_p_deg": float(phase_p_deg),
        },
    )


def make_slm(
    node_id: str,
    aperture_radius_mm: float = 8.0,
    pixel_pitch_um: float = 8.0,
    pose: Pose6D | None = None,
    fixed: bool = False,
    geometry_mode: Literal["transmissive", "reflective"] = "transmissive",
    modulation_mode: Literal["phase", "amplitude"] = "phase",
    phase_layers: list[dict[str, Any]] | None = None,
    *,
    polarization_selective: float = 0.0,
    modulation_axis_deg: float = 0.0,
) -> InstrumentNode:
    """Make an SLM with its modulation axis measured from the local transverse axis."""
    if geometry_mode == "reflective":
        ports = {
            "normal": OpticalPort("normal", np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        }
    else:
        ports = {
            "in": OpticalPort("in", np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
            "out": OpticalPort("out", np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        }
    return InstrumentNode(
        id=node_id,
        kind="slm",
        pose=pose or Pose6D(),
        fixed=fixed,
        ports=ports,
        params={
            "aperture_radius_mm": float(aperture_radius_mm),
            "pixel_pitch_um": float(pixel_pitch_um),
            "polarization_selective": float(polarization_selective),
            "modulation_axis_deg": float(modulation_axis_deg),
        },
        meta={
            "geometry_mode": geometry_mode,
            "modulation_mode": modulation_mode,
            "phase_layers": list(phase_layers or []),
        },
    )


def make_camera(
    node_id: str,
    sensor_radius_mm: float = 5.0,
    pixel_pitch_um: float = 3.45,
    pose: Pose6D | None = None,
    fixed: bool = False,
) -> InstrumentNode:
    return InstrumentNode(
        id=node_id,
        kind="camera",
        pose=pose or Pose6D(),
        fixed=fixed,
        ports={
            "in": OpticalPort("in", np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        },
        params={
            "aperture_radius_mm": float(sensor_radius_mm),
            "pixel_pitch_um": float(pixel_pitch_um),
        },
    )


def make_aperture(
    node_id: str,
    aperture_radius_mm: float = 5.0,
    shape: Literal["circular", "rectangular"] = "circular",
    width_mm: float = 10.0,
    height_mm: float = 10.0,
    pose: Pose6D | None = None,
    fixed: bool = False,
) -> InstrumentNode:
    return InstrumentNode(
        id=node_id,
        kind="aperture",
        pose=pose or Pose6D(),
        fixed=fixed,
        ports={
            "in": OpticalPort("in", np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
            "out": OpticalPort("out", np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        },
        params={
            "aperture_radius_mm": float(aperture_radius_mm),
            "width_mm": float(width_mm),
            "height_mm": float(height_mm),
        },
        meta={"aperture_shape": shape},
    )


def make_beamsplitter(
    node_id: str,
    aperture_radius_mm: float = 12.7,
    split_ratio: float = 0.5,
    pose: Pose6D | None = None,
    fixed: bool = False,
) -> InstrumentNode:
    return InstrumentNode(
        id=node_id,
        kind="beamsplitter",
        pose=pose or Pose6D(),
        fixed=fixed,
        ports={
            "normal": OpticalPort(
                "normal", np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])
            ),
        },
        params={
            "aperture_radius_mm": float(aperture_radius_mm),
            "split_ratio": float(np.clip(split_ratio, 0.0, 1.0)),
        },
    )


class GeometricConstraint:
    """Base class for SE(3) optical-mechanical constraints."""

    name: str = "Constraint"

    def validate(self, nodes: dict[str, InstrumentNode]) -> None:
        raise NotImplementedError

    def residual(self, nodes: dict[str, InstrumentNode], transforms: dict[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError


@dataclass
class TablePlaneConstraint(GeometricConstraint):
    """Constrain component height to optical post level and keep optical axis horizontal."""

    node_id: str
    height_mm: float = 100.0
    snap_grid_mm: float | None = None
    weight: float = 1.0

    @property
    def name(self) -> str:
        return f"TablePlane({self.node_id}, z={self.height_mm}mm)"

    def validate(self, nodes: dict[str, InstrumentNode]) -> None:
        if self.node_id not in nodes:
            raise KeyError(f"Unknown node_id '{self.node_id}' in {self.name}")

    def residual(self, nodes: dict[str, InstrumentNode], transforms: dict[str, np.ndarray]) -> np.ndarray:
        T = transforms[self.node_id]
        R = T[:3, :3]
        t = T[:3, 3]
        # Lock z-height and keep local +z aligned with world +z (pitch=0, roll=0)
        r_z = t[2] - self.height_mm
        # Scale angular components by 50 mm lever arm for well-conditioned Jacobian
        r_up_x = 50.0 * R[0, 2]
        r_up_y = 50.0 * R[1, 2]
        r_up_hemisphere = 50.0 * max(0.0, 0.1 - R[2, 2])
        res = [r_z, r_up_x, r_up_y, r_up_hemisphere]
        if self.snap_grid_mm is not None and self.snap_grid_mm > 0.0:
            g = self.snap_grid_mm
            res.append((g / np.pi) * np.sin(np.pi * t[0] / g))
            res.append((g / np.pi) * np.sin(np.pi * t[1] / g))
        return self.weight * np.asarray(res, dtype=np.float64)


@dataclass
class CoaxialConstraint(GeometricConstraint):
    """Align two optical ports onto the same optical axis (anti-parallel mating by default)."""

    node_a: str
    port_a: str
    node_b: str
    port_b: str
    anti_parallel: bool = True
    weight: float = 1.0

    @property
    def name(self) -> str:
        return f"Coaxial({self.node_a}.{self.port_a} <-> {self.node_b}.{self.port_b})"

    def validate(self, nodes: dict[str, InstrumentNode]) -> None:
        if self.node_a not in nodes:
            raise KeyError(f"Unknown node '{self.node_a}' in {self.name}")
        if self.node_b not in nodes:
            raise KeyError(f"Unknown node '{self.node_b}' in {self.name}")
        nodes[self.node_a].get_port(self.port_a)
        nodes[self.node_b].get_port(self.port_b)

    def residual(self, nodes: dict[str, InstrumentNode], transforms: dict[str, np.ndarray]) -> np.ndarray:
        Ta = transforms[self.node_a]
        Tb = transforms[self.node_b]
        pa = nodes[self.node_a].world_port_position(self.port_a, Ta)
        da = nodes[self.node_a].world_port_direction(self.port_a, Ta)
        pb = nodes[self.node_b].world_port_position(self.port_b, Tb)
        db = nodes[self.node_b].world_port_direction(self.port_b, Tb)

        dp = pb - pa
        dp_perp = dp - np.dot(dp, da) * da
        dir_err = (da + db) if self.anti_parallel else (da - db)
        # Scale direction error by 50 mm for balanced translational/rotational conditioning
        return self.weight * np.concatenate([dp_perp, 50.0 * dir_err])


@dataclass
class AxialDistanceConstraint(GeometricConstraint):
    """Enforce signed axial spacing along the optical propagation axis between two ports."""

    node_a: str
    port_a: str
    node_b: str
    port_b: str
    distance_mm: float
    weight: float = 1.0

    @property
    def name(self) -> str:
        return f"AxialDistance({self.node_a}.{self.port_a} -> {self.node_b}.{self.port_b} = {self.distance_mm}mm)"

    def validate(self, nodes: dict[str, InstrumentNode]) -> None:
        if self.node_a not in nodes:
            raise KeyError(f"Unknown node '{self.node_a}' in {self.name}")
        if self.node_b not in nodes:
            raise KeyError(f"Unknown node '{self.node_b}' in {self.name}")
        nodes[self.node_a].get_port(self.port_a)
        nodes[self.node_b].get_port(self.port_b)

    def residual(self, nodes: dict[str, InstrumentNode], transforms: dict[str, np.ndarray]) -> np.ndarray:
        Ta = transforms[self.node_a]
        Tb = transforms[self.node_b]
        pa = nodes[self.node_a].world_port_position(self.port_a, Ta)
        da = nodes[self.node_a].world_port_direction(self.port_a, Ta)
        pb = nodes[self.node_b].world_port_position(self.port_b, Tb)
        db = nodes[self.node_b].world_port_direction(self.port_b, Tb)

        if nodes[self.node_a].kind in ("mirror", "slm", "beamsplitter") and self.port_a == "normal":
            axis = -db
        elif self.port_a == "in":
            axis = -da
        else:
            axis = da
        axial_dist = float(np.dot(pb - pa, axis))
        return np.array([self.weight * (axial_dist - self.distance_mm)], dtype=np.float64)


@dataclass
class MirrorReflectionConstraint(GeometricConstraint):
    """Enforce specular reflection law between incoming port, mirror normal, and outgoing port."""

    in_node: str
    in_port: str
    mirror_node: str
    mirror_port: str
    out_node: str
    out_port: str
    bend_angle_deg: float | None = None
    weight: float = 1.0

    @property
    def name(self) -> str:
        ang = f", bend={self.bend_angle_deg}deg" if self.bend_angle_deg is not None else ""
        return (
            f"MirrorReflection({self.in_node}.{self.in_port} -> "
            f"{self.mirror_node}.{self.mirror_port} -> {self.out_node}.{self.out_port}{ang})"
        )

    def validate(self, nodes: dict[str, InstrumentNode]) -> None:
        for nid, pid in [
            (self.in_node, self.in_port),
            (self.mirror_node, self.mirror_port),
            (self.out_node, self.out_port),
        ]:
            if nid not in nodes:
                raise KeyError(f"Unknown node '{nid}' in {self.name}")
            nodes[nid].get_port(pid)

    def residual(self, nodes: dict[str, InstrumentNode], transforms: dict[str, np.ndarray]) -> np.ndarray:
        Tin = transforms[self.in_node]
        Tm = transforms[self.mirror_node]
        Tout = transforms[self.out_node]

        p_in = nodes[self.in_node].world_port_position(self.in_port, Tin)
        d_in_port = nodes[self.in_node].world_port_direction(self.in_port, Tin)
        p_m = nodes[self.mirror_node].world_port_position(self.mirror_port, Tm)
        n_m = nodes[self.mirror_node].world_port_direction(self.mirror_port, Tm)
        p_out = nodes[self.out_node].world_port_position(self.out_port, Tout)
        d_out = nodes[self.out_node].world_port_direction(self.out_port, Tout)

        dp_in = p_m - p_in
        if self.in_port == "normal":
            # Cascaded reflection from upstream mirror/SLM/BS: incoming ray is the chord p_in -> p_m
            in_dist = max(float(np.linalg.norm(dp_in)), 1e-9)
            d_in = dp_in / in_dist
            dp_in_perp = np.zeros(3, dtype=np.float64)
        else:
            d_in = d_in_port
            dp_in_perp = dp_in - np.dot(dp_in, d_in) * d_in

        # Specular reflection direction: d_refl = d_in - 2 (d_in . n_m) n_m
        dot_in_n = float(np.dot(d_in, n_m))
        d_refl = d_in - 2.0 * dot_in_n * n_m
        d_refl = d_refl / max(float(np.linalg.norm(d_refl)), 1e-15)

        # 2. Outgoing port center lies on reflected ray
        dp_out = p_out - p_m
        dp_out_perp = dp_out - np.dot(dp_out, d_refl) * d_refl
        out_dist = max(float(np.linalg.norm(dp_out)), 1e-9)
        # Keep out_node strictly downstream along +d_refl (never behind mirror)
        fwd_out_err = 50.0 * max(0.0, 0.1 - float(np.dot(dp_out / out_dist, d_refl)))

        if self.out_port == "normal":
            # Oblique incidence onto downstream reflective surface: face incoming d_refl rather than perpendicular
            dir_err = np.array([50.0 * max(0.0, float(np.dot(d_refl, d_out)) + 0.05)], dtype=np.float64)
        else:
            # Outgoing port (.in) aligns collinearly opposite to d_refl (d_out = -d_refl)
            dir_err = 50.0 * (d_refl + d_out)

        # 4. Reflective front face faces against incoming ray (dot_in_n < 0)
        front_err = 50.0 * max(0.0, dot_in_n + 0.05)

        parts = [dp_in_perp, dp_out_perp, dir_err, np.array([front_err, fwd_out_err], dtype=np.float64)]
        if self.bend_angle_deg is not None:
            cos_target = float(np.cos(np.deg2rad(self.bend_angle_deg)))
            bend_err = 50.0 * (float(np.dot(d_in, d_refl)) - cos_target)
            parts.append(np.array([bend_err], dtype=np.float64))

        return self.weight * np.concatenate(parts)

@dataclass
class OpticalSegment:
    """Ordered optical propagation segment extracted after geometric constraint solving."""

    from_node_id: str
    from_port: str
    to_node_id: str
    to_port: str
    start_mm: np.ndarray
    end_mm: np.ndarray
    direction: np.ndarray
    length_mm: float
    incidence_angle_rad: float
    branch_id: str = "main"
    branch_power: float = 1.0
    parent_segment_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_node_id": self.from_node_id,
            "from_port": self.from_port,
            "to_node_id": self.to_node_id,
            "to_port": self.to_port,
            "start_mm": self.start_mm.tolist(),
            "end_mm": self.end_mm.tolist(),
            "direction": self.direction.tolist(),
            "length_mm": float(self.length_mm),
            "incidence_angle_rad": float(self.incidence_angle_rad),
            "branch_id": self.branch_id,
            "branch_power": float(self.branch_power),
            "parent_segment_index": self.parent_segment_index,
        }


@dataclass
class EscapedRay:
    """A live DAG emission with no matching downstream component."""

    from_node_id: str
    branch_id: str
    branch_power: float
    parent_segment_index: int | None
    start_mm: np.ndarray
    direction: np.ndarray


@dataclass
class ConstraintSolveReport:
    """Diagnostics and convergence report from SE(3) geometric constraint solver."""

    converged: bool
    iterations: int
    max_residual: float
    rms_residual: float
    dof_total: int
    jacobian_rank: int
    dof_remaining: int
    conflicting_constraints: list[str]
    poses: dict[str, Pose6D]

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "iterations": self.iterations,
            "max_residual": float(self.max_residual),
            "rms_residual": float(self.rms_residual),
            "dof_total": self.dof_total,
            "jacobian_rank": self.jacobian_rank,
            "dof_remaining": self.dof_remaining,
            "conflicting_constraints": self.conflicting_constraints,
            "poses": {k: v.to_dict() for k, v in self.poses.items()},
        }


class OpticalBenchAssembly:
    """Assembly of rigid optical instruments and SolidWorks-style geometric constraints."""

    def __init__(self) -> None:
        self.nodes: dict[str, InstrumentNode] = {}
        self.constraints: list[GeometricConstraint] = []

    def add_node(self, node: InstrumentNode) -> InstrumentNode:
        if node.id in self.nodes:
            raise ValueError(f"Duplicate instrument id '{node.id}'.")
        self.nodes[node.id] = node
        return node

    def add_constraint(self, constraint: GeometricConstraint) -> GeometricConstraint:
        constraint.validate(self.nodes)
        self.constraints.append(constraint)
        return constraint

    def solve_constraints(
        self,
        tol: float = 1e-9,
        max_nfev: int = 500,
    ) -> ConstraintSolveReport:
        for c in self.constraints:
            c.validate(self.nodes)

        free_ids = [nid for nid, n in self.nodes.items() if not n.fixed]
        dof_total = 6 * len(free_ids)
        base_transforms = {nid: node.pose.to_matrix() for nid, node in self.nodes.items()}

        if not free_ids or not self.constraints:
            return ConstraintSolveReport(
                converged=True,
                iterations=0,
                max_residual=0.0,
                rms_residual=0.0,
                dof_total=dof_total,
                jacobian_rank=0,
                dof_remaining=dof_total,
                conflicting_constraints=[],
                poses={nid: node.pose for nid, node in self.nodes.items()},
            )

        def build_transforms(xi_flat: np.ndarray) -> dict[str, np.ndarray]:
            T_map = dict(base_transforms)
            for idx, nid in enumerate(free_ids):
                xi = xi_flat[6 * idx : 6 * (idx + 1)]
                T_map[nid] = self.nodes[nid].pose.apply_right_twist(xi).to_matrix()
            return T_map

        def residual_fn(xi_flat: np.ndarray) -> np.ndarray:
            T_map = build_transforms(xi_flat)
            chunks = [c.residual(self.nodes, T_map) for c in self.constraints]
            return np.concatenate(chunks)

        x0 = np.zeros(dof_total, dtype=np.float64)
        sol = least_squares(
            residual_fn,
            x0,
            method="trf",
            ftol=tol,
            xtol=tol,
            gtol=tol,
            max_nfev=max_nfev,
        )

        # Commit solved poses back onto nodes
        final_transforms = build_transforms(sol.x)
        for nid in free_ids:
            self.nodes[nid].pose = Pose6D.from_matrix(final_transforms[nid])

        # SVD rank & DoF analysis on final Jacobian
        J = sol.jac
        if J.size > 0:
            svals = np.linalg.svd(J, compute_uv=False)
            sigma_max = float(svals[0]) if len(svals) > 0 else 0.0
            rank_tol = max(1e-7 * sigma_max, 1e-10)
            jac_rank = int(np.sum(svals > rank_tol))
        else:
            jac_rank = 0
        dof_remaining = max(0, dof_total - jac_rank)

        # Per-constraint residual breakdown for conflict detection
        conflicting: list[str] = []
        max_res = 0.0
        for c in self.constraints:
            r_c = c.residual(self.nodes, final_transforms)
            c_max = float(np.max(np.abs(r_c))) if r_c.size > 0 else 0.0
            max_res = max(max_res, c_max)
            if c_max > 1e-4:
                conflicting.append(f"{c.name} (max_err={c_max:.3e})")

        rms_res = float(np.sqrt(np.mean(sol.fun ** 2))) if sol.fun.size > 0 else 0.0
        converged = bool(max_res <= 1e-4)

        return ConstraintSolveReport(
            converged=converged,
            iterations=int(sol.nfev),
            max_residual=max_res,
            rms_residual=rms_res,
            dof_total=dof_total,
            jacobian_rank=jac_rank,
            dof_remaining=dof_remaining,
            conflicting_constraints=conflicting,
            poses={nid: node.pose for nid, node in self.nodes.items()},
        )

    def trace_optical_axis(
        self,
        source_id: str | None = None,
        max_ray_miss_mm: float = 15.0,
        *,
        escaped_rays: list[EscapedRay] | None = None,
    ) -> list[OpticalSegment]:
        """Trace the chief-ray DAG; optionally collect live emissions that miss."""
        from collections import deque

        if source_id is None:
            lasers = [nid for nid, n in self.nodes.items() if n.kind == "laser"]
            if not lasers:
                raise ValueError("No laser source found in optical bench assembly.")
            source_id = lasers[0]

        if source_id not in self.nodes:
            raise KeyError(f"Source node '{source_id}' not found.")

        src_node = self.nodes[source_id]
        p0 = src_node.world_port_position("out")
        d0 = src_node.world_port_direction("out")

        # Queue items: (curr_node, curr_port, p_curr, d_curr, branch_id, branch_power, parent_seg_idx, branch_visits)
        queue: deque[
            tuple[InstrumentNode, str, np.ndarray, np.ndarray, str, float, int | None, dict[str, int]]
        ] = deque([(src_node, "out", p0, d0, "main", 1.0, None, {source_id: 1})])
        segments: list[OpticalSegment] = []
        max_segments = 64

        while queue and len(segments) < max_segments:
            curr_node, curr_port, p_curr, d_curr, branch_id, branch_power, parent_idx, visits = queue.popleft()
            if branch_power < 1e-4:
                continue

            best_t = float("inf")
            best_candidate: tuple[str, str, np.ndarray, np.ndarray] | None = None

            for nid, node in self.nodes.items():
                if nid == curr_node.id:
                    continue
                max_v = 2 if node.kind == "beamsplitter" else 1
                if visits.get(nid, 0) >= max_v:
                    continue
                is_reflective = node.kind == "mirror" or (
                    node.kind == "slm" and node.meta.get("geometry_mode") == "reflective"
                )
                entry_port = "normal" if (is_reflective or node.kind == "beamsplitter") else "in"
                if entry_port not in node.ports:
                    continue
                p_port = node.world_port_position(entry_port)
                d_port = node.world_port_direction(entry_port)
                delta = p_port - p_curr
                ap_r = float(node.params.get("aperture_radius_mm", max_ray_miss_mm))
                if node.kind in POLARIZATION_KINDS:
                    # A tilted, zero-thickness plate clips at the actual ray-plane hit.
                    incidence = float(np.dot(d_curr, d_port))
                    if abs(incidence) < 1e-12:
                        continue
                    t = float(np.dot(delta, d_port)) / incidence
                    if t <= 1e-6 or t >= best_t:
                        continue
                    hit = p_curr + t * d_curr
                    if float(np.linalg.norm(hit - p_port)) <= min(max_ray_miss_mm, ap_r):
                        best_t = t
                        best_candidate = (nid, entry_port, hit, d_port)
                else:
                    t = float(np.dot(delta, d_curr))
                    if t <= 1e-6 or t >= best_t:
                        continue
                    perp = float(np.linalg.norm(delta - t * d_curr))
                    if perp <= min(max_ray_miss_mm, ap_r + 1.0):
                        best_t = t
                        best_candidate = (nid, entry_port, p_port, d_port)

            if best_candidate is None:
                if escaped_rays is not None:
                    escaped_rays.append(
                        EscapedRay(curr_node.id, branch_id, branch_power, parent_idx, p_curr.copy(), d_curr.copy())
                    )
                continue

            next_id, next_port, p_next, d_next = best_candidate
            next_visits = dict(visits)
            next_visits[next_id] = next_visits.get(next_id, 0) + 1

            next_node = self.nodes[next_id]
            dot_val = float(np.dot(d_curr, -d_next))
            if next_node.kind == "beamsplitter":
                dot_val = abs(dot_val)
            cos_inc = float(np.clip(dot_val, -1.0, 1.0))
            inc_angle = float(np.arccos(cos_inc))

            seg_idx = len(segments)
            segments.append(
                OpticalSegment(
                    from_node_id=curr_node.id,
                    from_port=curr_port,
                    to_node_id=next_id,
                    to_port=next_port,
                    start_mm=p_curr.copy(),
                    end_mm=p_next.copy(),
                    direction=d_curr.copy(),
                    length_mm=best_t,
                    incidence_angle_rad=inc_angle,
                    branch_id=branch_id,
                    branch_power=branch_power,
                    parent_segment_index=parent_idx,
                )
            )

            is_next_reflective = next_node.kind == "mirror" or (
                next_node.kind == "slm" and next_node.meta.get("geometry_mode") == "reflective"
            )
            if next_node.kind == "beamsplitter":
                r_ratio = float(np.clip(next_node.params.get("split_ratio", 0.5), 0.0, 1.0))
                t_ratio = 1.0 - r_ratio
                p_bs = next_node.world_port_position("normal")
                n_bs = next_node.world_port_direction("normal")
                if t_ratio > 1e-4:
                    b_t = "T" if branch_id == "main" else f"{branch_id}.T"
                    queue.append((next_node, "normal", p_bs, d_curr.copy(), b_t, branch_power * t_ratio, seg_idx, dict(next_visits)))
                if r_ratio > 1e-4:
                    d_refl = d_curr - 2.0 * float(np.dot(d_curr, n_bs)) * n_bs
                    d_refl = d_refl / max(float(np.linalg.norm(d_refl)), 1e-15)
                    b_r = "R" if branch_id == "main" else f"{branch_id}.R"
                    queue.append((next_node, "normal", p_bs, d_refl, b_r, branch_power * r_ratio, seg_idx, dict(next_visits)))
            elif is_next_reflective:
                n_m = next_node.world_port_direction("normal")
                d_refl = d_curr - 2.0 * float(np.dot(d_curr, n_m)) * n_m
                d_refl = d_refl / max(float(np.linalg.norm(d_refl)), 1e-15)
                p_m = next_node.world_port_position("normal")
                queue.append((next_node, "normal", p_m, d_refl, branch_id, branch_power, seg_idx, next_visits))
            elif next_node.kind in POLARIZATION_KINDS:
                queue.append((next_node, "out", p_next, d_curr, branch_id, branch_power, seg_idx, next_visits))
            elif "out" in next_node.ports:
                p_out = next_node.world_port_position("out")
                d_out = next_node.world_port_direction("out")
                queue.append((next_node, "out", p_out, d_out, branch_id, branch_power, seg_idx, next_visits))

        return segments
