import { useState } from "react";
import { COMPONENT_REGISTRY } from "../domain/registry";
import type { EscapedRayDTO, InstrumentNodeDTO, OpticalSegmentDTO } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

type Emission = OpticalSegmentDTO | EscapedRayDTO;
type AlignmentMode = "aim" | "place_target";

function emissionLabel(ray: Emission) {
  return `${ray.branch_id ?? "main"} · ${"to_node_id" in ray ? `命中 ${ray.to_node_id}` : "逸出（未命中下游）"}`;
}

function ancestorsOf(ray: Emission | undefined, segments: OpticalSegmentDTO[]) {
  const upstream = new Set<string>();
  let index = ray?.parent_segment_index;
  while (index != null) {
    const parent = segments[index];
    upstream.add(parent.from_node_id);
    index = parent.parent_segment_index;
  }
  return upstream;
}

export function DesignAlignmentPanel({ node }: { node: InstrumentNodeDTO }) {
  const { project, segments, escapedRays, alignToTarget, isSolving } = useOpticalBenchStore();
  const [targetId, setTargetId] = useState("");
  const [branchId, setBranchId] = useState("");
  const [pending, setPending] = useState(false);
  const [feedback, setFeedback] = useState<{ error: boolean; text: string } | null>(null);

  const emissions: Emission[] = [
    ...segments.filter((segment) => segment.from_node_id === node.id),
    ...escapedRays.filter((ray) => ray.from_node_id === node.id),
  ];
  const branches = new Map<string, Emission[]>();
  for (const ray of emissions) {
    const id = ray.branch_id ?? "main";
    const rays = branches.get(id);
    if (rays) rays.push(ray);
    else branches.set(id, [ray]);
  }
  const chooseBranch = emissions.length > 1;
  const selectedBranch = chooseBranch ? branches.get(branchId) : undefined;
  const emission = chooseBranch ? (selectedBranch?.length === 1 ? selectedBranch[0] : undefined) : emissions[0];
  const upstream = ancestorsOf(emission, segments);
  const targets = project.nodes.filter((candidate) => candidate.id !== node.id && candidate.kind !== "laser");
  const target = targets.find((candidate) => candidate.id === targetId);
  const busy = pending || isSolving;

  const slmReflective = node.kind === "slm" && node.geometry_mode === "reflective";
  const canAim = node.kind === "laser" || node.kind === "mirror" || slmReflective;

  let invalidTarget: string | undefined;
  let behindRay = false;
  if (target && emission) {
    // All current receiving ports are at the node's pose origin.
    const dx = target.pose.x - emission.start_mm[0];
    const dy = target.pose.y - emission.start_mm[1];
    const dz = target.pose.z - emission.start_mm[2];
    if (upstream.has(target.id)) invalidTarget = "该目标位于所选分支上游，请选择此分支尚未经过的器件。";
    else if (Math.hypot(dx, dy, dz) <= 1e-6) invalidTarget = "目标与出射点重合，请选择其他目标。";
    behindRay = dx * emission.direction[0] + dy * emission.direction[1] + dz * emission.direction[2] <= 1e-6;
  }
  const aimDisabled = busy || !target || !emission || !!invalidTarget || !canAim || node.fixed;
  const placeDisabled = busy || !target || !emission || !!invalidTarget || target.fixed || behindRay;

  const align = async (mode: AlignmentMode) => {
    if (!target || (mode === "aim" ? aimDisabled : placeDisabled)) return;
    setPending(true);
    setFeedback(null);
    try {
      await alignToTarget(node.id, target.id, mode, chooseBranch ? branchId : undefined);
      setFeedback({ error: false, text: mode === "aim" ? "当前元件已转向目标。" : "目标已移至选定出射光线上。" });
    } catch (error) {
      setFeedback({ error: true, text: error instanceof Error ? error.message : "对准失败，请检查约束与光路。" });
    } finally {
      setPending(false);
    }
  };

  return (
    <section aria-label="目标对准" className="pm-card" style={{ gap: 6, fontSize: 11, color: "var(--text-secondary)" }}>
      <strong style={{ color: "var(--text)", fontSize: 11 }}>目标对准</strong>
      {node.kind === "camera" ? (
        <span style={{ color: "var(--text-muted)" }}>相机无出射光</span>
      ) : (
        <>
          {chooseBranch ? (
            <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>出射分支</span>
              <select className="optilab-select" value={selectedBranch ? branchId : ""} disabled={busy} onChange={(event) => { setBranchId(event.target.value); setFeedback(null); }}>
                <option value="">选择分支</option>
                {[...branches].map(([id, rays]) => (
                  <option key={id} value={id} disabled={rays.length !== 1}>
                    {rays.length === 1 ? emissionLabel(rays[0]) : `${id} · 不唯一`}
                  </option>
                ))}
              </select>
            </label>
          ) : emission ? (
            <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{emissionLabel(emission)}</span>
          ) : (
            <span style={{ color: "var(--warn)", fontSize: 10.5 }}>无可用出射光</span>
          )}
          <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
            <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>目标器件</span>
            <select className="optilab-select" value={target?.id ?? ""} disabled={busy || !targets.length} onChange={(event) => { setTargetId(event.target.value); setFeedback(null); }}>
              <option value="">{targets.length ? "选择目标" : "无目标"}</option>
              {targets.map((candidate) => (
                <option key={candidate.id} value={candidate.id}>
                  {candidate.id} · {COMPONENT_REGISTRY[candidate.kind].shortTag}{candidate.fixed ? " [固]" : ""}{upstream.has(candidate.id) ? " (上游)" : ""}
                </option>
              ))}
            </select>
          </label>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
            <button type="button" className="ui-btn" data-active={!aimDisabled} disabled={aimDisabled} onClick={() => void align("aim")}>
              转向目标
            </button>
            <button type="button" className="ui-btn" data-active={!placeDisabled} disabled={placeDisabled} onClick={() => void align("place_target")}>
              移至光线
            </button>
          </div>
          {invalidTarget ? (
            <span style={{ color: "var(--warn)", fontSize: 10.5 }}>{invalidTarget}</span>
          ) : behindRay ? (
            <span style={{ color: "var(--warn)", fontSize: 10.5 }}>目标位于出射点后方</span>
          ) : null}
          {pending && <span role="status" style={{ fontSize: 10.5 }}>对准中…</span>}
          {feedback && (
            <span role={feedback.error ? "alert" : "status"} style={{ color: feedback.error ? "var(--danger)" : "var(--ok)", fontSize: 10.5, overflowWrap: "anywhere" }}>
              {feedback.text}
            </span>
          )}
        </>
      )}
    </section>
  );
}
