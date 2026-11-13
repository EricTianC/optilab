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

export function describeConstraint(c: ConstraintSpecDTO): string {
  if (c.type === "table_plane") {
    return `台面基准: ${c.node_id} (z=${c.height_mm}mm)`;
  }
  if (c.type === "coaxial") {
    return `共光轴: ${c.node_a}.${c.port_a} ↔ ${c.node_b}.${c.port_b}`;
  }
  if (c.type === "axial_distance") {
    return `轴向间距: ${c.node_a}.${c.port_a} → ${c.node_b}.${c.port_b} = ${c.distance_mm} mm`;
  }
  return `反射折转: ${c.in_node} → ${c.mirror_node} → ${c.out_node}`;
}
