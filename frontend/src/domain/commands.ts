import type { ConstraintSpecDTO, InstrumentNodeDTO, OpticalProject } from "./types";

export interface HistoryEntry {
  label: string;
  project: OpticalProject;
}

export function cloneProject(project: OpticalProject): OpticalProject {
  return {
    version: project.version,
    name: project.name,
    bench: { ...project.bench },
    nodes: project.nodes.map((n) => ({
      ...n,
      pose: { ...n.pose },
      params: { ...n.params },
    })),
    constraints: project.constraints.map((c) => ({ ...c })),
  };
}

export function applyProjectTransaction(
  current: OpticalProject,
  past: HistoryEntry[],
  label: string,
  mutator: (draft: OpticalProject) => void,
  maxHistory = 60
): { project: OpticalProject; past: HistoryEntry[]; future: HistoryEntry[] } {
  const prevSnapshot = cloneProject(current);
  const next = cloneProject(current);
  mutator(next);
  const nextPast = [...past, { label, project: prevSnapshot }];
  if (nextPast.length > maxHistory) {
    nextPast.shift();
  }
  return { project: next, past: nextPast, future: [] };
}

export function stepUndo(
  current: OpticalProject,
  past: HistoryEntry[],
  future: HistoryEntry[]
): { project: OpticalProject; past: HistoryEntry[]; future: HistoryEntry[] } | null {
  if (past.length === 0) return null;
  const entry = past[past.length - 1];
  const nextPast = past.slice(0, -1);
  const nextFuture = [{ label: entry.label, project: cloneProject(current) }, ...future];
  return {
    project: cloneProject(entry.project),
    past: nextPast,
    future: nextFuture,
  };
}

export function stepRedo(
  current: OpticalProject,
  past: HistoryEntry[],
  future: HistoryEntry[]
): { project: OpticalProject; past: HistoryEntry[]; future: HistoryEntry[] } | null {
  if (future.length === 0) return null;
  const entry = future[0];
  const nextFuture = future.slice(1);
  const nextPast = [...past, { label: entry.label, project: cloneProject(current) }];
  return {
    project: cloneProject(entry.project),
    past: nextPast,
    future: nextFuture,
  };
}

export function generateUniqueNodeId(prefix: string, nodes: InstrumentNodeDTO[]): string {
  const existing = new Set(nodes.map((n) => n.id));
  let idx = 1;
  while (existing.has(`${prefix}${idx}`)) {
    idx += 1;
  }
  return `${prefix}${idx}`;
}

export function generateUniqueConstraintId(constraints: ConstraintSpecDTO[]): string {
  const existing = new Set(constraints.map((c) => c.id));
  let idx = 1;
  while (existing.has(`c_${idx}`)) {
    idx += 1;
  }
  return `c_${idx}`;
}

export function constraintTypeLabel(type: ConstraintSpecDTO["type"]): string {
  if (type === "table_plane") return "台面";
  if (type === "position_pin") return "孔位";
  if (type === "coaxial") return "共轴";
  if (type === "axial_distance") return "间距";
  return "反射";
}

export function constraintAccentColor(type: ConstraintSpecDTO["type"]): string {
  if (type === "table_plane") return "#94a3b8";
  if (type === "position_pin") return "#0d9488";
  if (type === "coaxial") return "#2563eb";
  if (type === "axial_distance") return "#475569";
  return "#d97706";
}

export function describeConstraint(c: ConstraintSpecDTO): string {
  if (c.type === "table_plane") {
    const snap = c.snap_grid_mm ? ` · ${c.snap_grid_mm}mm网格` : "";
    return `${c.node_id} · z=${c.height_mm}${snap}`;
  }
  if (c.type === "position_pin") {
    const zPart = c.z_mm !== null && c.z_mm !== undefined ? `, ${c.z_mm}` : "";
    return `${c.node_id} · (${c.x_mm}, ${c.y_mm}${zPart})`;
  }
  if (c.type === "coaxial") {
    return `${c.node_a} ↔ ${c.node_b}`;
  }
  if (c.type === "axial_distance") {
    return `${c.node_a} → ${c.node_b} · ${c.distance_mm} mm`;
  }
  const inc =
    c.bend_angle_deg !== null && c.bend_angle_deg !== undefined
      ? ` · θ=${((180 - c.bend_angle_deg) / 2).toFixed(1)}°`
      : "";
  return `${c.in_node} → ${c.mirror_node} → ${c.out_node}${inc}`;
}
