"""Design-stage chief-ray alignment and display-only escaped ray projection."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
import math
from typing import Any

import numpy as np

from optilab.cad.constraints import EscapedRay, InstrumentNode, OpticalBenchAssembly, OpticalSegment
from optilab.core.se3 import Pose6D, so3_exp


_FORWARD_EPS_MM = 1e-6


def _bench_exit_length(ray: EscapedRay, half_width: float, half_height: float) -> float:
    fallback = max(100.0, math.hypot(half_width, half_height))
    enter, leave = 0.0, math.inf
    for origin, direction, half_size in zip(ray.start_mm[:2], ray.direction[:2], (half_width, half_height)):
        if abs(direction) <= 1e-12:
            if abs(origin) > half_size:
                return fallback
            continue
        t1 = (-half_size - float(origin)) / float(direction)
        t2 = (half_size - float(origin)) / float(direction)
        enter = max(enter, min(t1, t2))
        leave = min(leave, max(t1, t2))
    # Nearly vertical rays and rays that never cross the tabletop still need a visible tail.
    return leave if math.isfinite(leave) and leave > enter and leave > _FORWARD_EPS_MM else fallback


def display_escaped_rays(escaped_rays: Sequence[EscapedRay], bench: Mapping[str, Any]) -> list[dict[str, Any]]:
    """End each tail at the forward XY bench edge when one is available."""
    width, height = float(bench.get("widthMm", 1200.0)), float(bench.get("heightMm", 900.0))
    half_width = width / 2.0 if math.isfinite(width) and width > 0.0 else 600.0
    half_height = height / 2.0 if math.isfinite(height) and height > 0.0 else 450.0
    return [
        {
            "from_node_id": ray.from_node_id,
            "branch_id": ray.branch_id,
            "branch_power": ray.branch_power,
            "parent_segment_index": ray.parent_segment_index,
            "start_mm": ray.start_mm.tolist(),
            "end_mm": (ray.start_mm + _bench_exit_length(ray, half_width, half_height) * ray.direction).tolist(),
            "direction": ray.direction.tolist(),
        }
        for ray in escaped_rays
    ]


def _is_reflective(node: InstrumentNode) -> bool:
    return node.kind == "mirror" or (node.kind == "slm" and node.meta.get("geometry_mode") == "reflective")


def _entry_port(node: InstrumentNode) -> str:
    return "normal" if _is_reflective(node) or node.kind == "beamsplitter" else "in"


def _rotate_axis(node: InstrumentNode, port: str, desired: np.ndarray) -> None:
    """Transport the existing frame by the shortest rotation, without adding roll."""
    transform = node.pose.to_matrix()
    current = node.world_port_direction(port, transform)
    cross = np.cross(current, desired)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(current, desired), -1.0, 1.0))
    if sine > 1e-12:
        rotation = so3_exp(cross * (math.atan2(sine, cosine) / sine))
    elif cosine < 0.0:
        # At 180° choose the current transverse axis rather than a world-axis roll reset.
        rotation = so3_exp(transform[:3, 1] * math.pi)
    else:
        return
    transform[:3, :3] = rotation @ transform[:3, :3]
    node.pose = Pose6D.from_matrix(transform)


def _selected_emission(
    assembly: OpticalBenchAssembly, node_id: str, branch_id: str | None
) -> tuple[list[OpticalSegment], int | None, OpticalSegment | EscapedRay]:
    escaped: list[EscapedRay] = []
    segments = assembly.trace_optical_axis(escaped_rays=escaped)
    candidates: list[tuple[int | None, OpticalSegment | EscapedRay]] = [
        (index, segment) for index, segment in enumerate(segments) if segment.from_node_id == node_id
    ]
    candidates.extend((None, ray) for ray in escaped if ray.from_node_id == node_id)
    if branch_id is not None:
        candidates = [(index, ray) for index, ray in candidates if ray.branch_id == branch_id]
    if not candidates:
        if branch_id is not None:
            raise ValueError(f"所选器件没有可用于对准的出射分支：{branch_id}。")
        raise ValueError("所选器件没有出射光，请先检查上游光路和分支功率。")
    if len(candidates) != 1:
        if branch_id is not None:
            raise ValueError(f"出射分支 {branch_id} 对应多条光线，无法唯一确定对准光路。")
        raise ValueError("所选器件有多条出射光线，请指定唯一的出射分支。")
    index, ray = candidates[0]
    return segments, index, ray


def _ancestors(
    segments: list[OpticalSegment], emission: OpticalSegment | EscapedRay
) -> Iterator[OpticalSegment]:
    index = emission.parent_segment_index
    while index is not None:
        segment = segments[index]
        yield segment
        index = segment.parent_segment_index


def _lineage(ancestors: Sequence[OpticalSegment]) -> list[tuple[str, str, str]]:
    # Segment indices can change when other branches hit or miss; their ordered edges identify the path.
    return [(segment.from_node_id, segment.to_node_id, segment.branch_id) for segment in ancestors]


def _hits_pupil(node: InstrumentNode, segment: OpticalSegment) -> bool:
    """Test this nominal DAG edge at the receiving plane, without retracing the bench."""
    transform = node.pose.to_matrix()
    normal = node.world_port_direction(segment.to_port, transform)
    slope = float(np.dot(segment.direction, normal))
    if abs(slope) <= 1e-8:
        return False
    delta = segment.end_mm - segment.start_mm
    distance = float(np.dot(delta, normal)) / slope
    if distance <= _FORWARD_EPS_MM:
        return False
    offset = distance * segment.direction - delta
    tolerance = 1e-7
    radius = float(node.params.get("aperture_radius_mm", 15.0))
    if node.kind == "aperture" and node.meta.get("aperture_shape") == "rectangular":
        half_width = 0.5 * float(node.params.get("width_mm", 2.0 * radius))
        half_height = 0.5 * float(node.params.get("height_mm", 2.0 * radius))
        local_y, local_z = offset @ transform[:3, 1:3]
        return abs(local_y) <= half_width + tolerance and abs(local_z) <= half_height + tolerance
    return float(np.dot(offset, offset)) <= (radius + tolerance) ** 2


def _validate_recompute(planned: OpticalBenchAssembly) -> None:
    """Reject edits that conflict with enabled constraints or cause the solver to move a part."""
    if not planned.constraints:
        return
    transforms = {node_id: node.pose.to_matrix() for node_id, node in planned.nodes.items()}
    for constraint in planned.constraints:
        constraint.validate(planned.nodes)
        residual = constraint.residual(planned.nodes, transforms)
        if not np.all(np.isfinite(residual)) or np.any(np.abs(residual) > 1e-4):
            raise ValueError(f"对准与现有约束冲突：{constraint.name}。请先明确修改约束。")

    report = planned.solve_constraints()
    if not report.converged:
        raise ValueError("约束求解无法满足本次对准，未修改任何器件或约束。")
    for node_id, node in planned.nodes.items():
        if not np.allclose(node.pose.to_matrix(), transforms[node_id], atol=1e-4, rtol=0.0):
            raise ValueError("约束求解会改变指定姿态或移动其他器件，本次对准已拒绝。")


def _validate_target(
    planned: OpticalBenchAssembly,
    node_id: str,
    target_node_id: str,
    branch_id: str,
    ancestors: list[OpticalSegment],
) -> None:
    segments, index, emission = _selected_emission(planned, node_id, branch_id)
    planned_ancestors = list(_ancestors(segments, emission))
    if _lineage(planned_ancestors) != _lineage(ancestors):
        raise ValueError("对准会改变所选出射光的上游路径，本次对准已拒绝。")
    for segment in planned_ancestors:
        if not _hits_pupil(planned.nodes[segment.to_node_id], segment):
            raise ValueError(f"实际入射光未命中器件 {segment.to_node_id} 的有限孔径。")

    if index is not None:
        previous = index
        for current in range(index, len(segments)):
            segment = segments[current]
            if current != index and segment.parent_segment_index != previous:
                continue
            receiver = planned.nodes[segment.to_node_id]
            if not _hits_pupil(receiver, segment):
                raise ValueError(f"所选分支未命中器件 {receiver.id} 的有限孔径。")
            if receiver.id == target_node_id:
                return
            if _is_reflective(receiver) or receiver.kind == "beamsplitter":
                raise ValueError(f"器件 {receiver.id} 在目标之前截获所选分支，无法直接对准目标。")
            previous = current
    raise ValueError("对准后所选分支未在下游命中目标；请检查遮挡、朝向和有限孔径。")


def plan_alignment(
    assembly: OpticalBenchAssembly,
    node_id: str,
    target_node_id: str,
    mode: str,
    branch_id: str | None = None,
) -> dict[str, float]:
    """Return the one proposed pose, without modifying the assembly or its constraints."""
    if node_id not in assembly.nodes:
        raise KeyError(f"未找到所选器件：{node_id}")
    if target_node_id not in assembly.nodes:
        raise KeyError(f"未找到目标器件：{target_node_id}")
    if mode not in ("aim", "place_target"):
        raise ValueError("未知对准方式，请选择转向目标或将目标移到出射光线上。")
    if node_id == target_node_id:
        raise ValueError("目标不能是所选器件自身。")
    node, target = assembly.nodes[node_id], assembly.nodes[target_node_id]
    if node.kind == "camera":
        raise ValueError("相机没有可用于对准的出射光。")
    if target.kind == "laser":
        raise ValueError("激光器不能作为接收光线的目标。")
    target_port = _entry_port(target)
    if target_port not in target.ports:
        raise ValueError("目标器件没有可用于接收光线的端口。")
    active_laser = next((part.id for part in assembly.nodes.values() if part.kind == "laser"), None)
    if active_laser is None:
        raise ValueError("没有激光光源，无法进行对准。")
    if node.kind == "laser" and node_id != active_laser:
        raise ValueError("只有当前光路的第一台激光器有可用于对准的出射光。")
    if mode == "aim" and node.kind != "laser" and not _is_reflective(node):
        raise ValueError("只有激光器、反射镜和已配置为反射式的 SLM 可以转向目标。")
    moving = node if mode == "aim" else target
    if moving.fixed:
        raise ValueError("要调整的器件已固定，请先解除固定。")

    segments, _, emission = _selected_emission(assembly, node_id, branch_id)
    ancestors = list(_ancestors(segments, emission))
    if any(segment.to_node_id == target_node_id for segment in ancestors):
        raise ValueError("目标位于所选分支的上游，不能对准已通过的器件。")

    # The solver only replaces node poses. Share port/parameter data without copying SLM layers.
    planned = OpticalBenchAssembly()
    planned.nodes = {part_id: replace(part) for part_id, part in assembly.nodes.items()}
    planned.constraints = assembly.constraints
    adjusted = planned.nodes[moving.id]
    target_center = target.world_port_position(target_port)
    delta = target_center - emission.start_mm
    if mode == "aim":
        length = float(np.linalg.norm(delta))
        if length <= _FORWARD_EPS_MM:
            raise ValueError("目标与所选器件位置重合，无法确定出射方向。")
        desired = delta / length
        if node.kind == "laser":
            _rotate_axis(adjusted, "out", desired)
        else:
            # The upstream trace emits from the nominal port center. Use its actual
            # incident direction for the specular bisector, then check the new pupil.
            incident = ancestors[0].direction
            normal = incident - desired
            norm = float(np.linalg.norm(normal))
            if norm <= _FORWARD_EPS_MM:
                raise ValueError("目标方向需要掠入射反射，无法稳定对准。")
            normal /= norm
            if float(np.dot(normal, node.world_port_direction("normal"))) < 0.0:
                normal = -normal
            _rotate_axis(adjusted, "normal", normal)
    else:
        distance = float(np.dot(delta, emission.direction))
        if distance <= _FORWARD_EPS_MM:
            raise ValueError("目标位于出射点后方或与出射点重合，不能沿前向光线放置。")
        if not _is_reflective(target) and target.kind != "beamsplitter":
            _rotate_axis(adjusted, target_port, -emission.direction)
        destination = emission.start_mm + distance * emission.direction
        shift = destination - adjusted.world_port_position(target_port)
        x, y, z = adjusted.pose.translation() + shift
        adjusted.pose = replace(adjusted.pose, x=float(x), y=float(y), z=float(z))

    requested_pose = adjusted.pose.to_dict()
    _validate_recompute(planned)
    _validate_target(planned, node_id, target_node_id, emission.branch_id, ancestors)
    return requested_pose
