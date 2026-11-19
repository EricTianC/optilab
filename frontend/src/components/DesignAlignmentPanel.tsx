import { useState, type CSSProperties } from "react";
import { COMPONENT_REGISTRY } from "../domain/registry";
import type { EscapedRayDTO, InstrumentNodeDTO, OpticalSegmentDTO } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

type Emission = OpticalSegmentDTO | EscapedRayDTO;
type AlignmentMode = "aim" | "place_target";

const selectStyle: CSSProperties = {
  width: "100%", minWidth: 0, padding: "4px 5px", borderRadius: 4,
  border: "1px solid #cbd5e1", background: "#ffffff", color: "#0f172a", fontSize: 11,
};
const buttonStyle: CSSProperties = {
  width: "100%", padding: "5px 6px", borderRadius: 4,
  border: "1px solid #bfdbfe", background: "#eff6ff", color: "#1d4ed8", fontSize: 11,
};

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
  const aimHint = node.kind === "slm"
    ? slmReflective
      ? "依据实际入射光转动反射式 SLM；不改变光路形态和相位层。"
      : "透射式 SLM 不能转向目标。仅在上方已设为反射式时才可转向；本操作不切换形态或改变相位层。"
    : node.kind === "beamsplitter"
      ? "分光镜不能转向对准；请选择出射分支并移动未固定的目标。"
      : canAim ? "仅旋转当前元件，不移动目标。" : "当前元件不支持转向对准，可沿现有出射光线放置目标。";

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
    <section aria-label="目标对准" style={{ padding: 8, background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: 4, display: "grid", gap: 5, fontSize: 11, lineHeight: 1.4, color: "#475569" }}>
      <strong style={{ color: "#334155" }}>目标对准</strong>
      {node.kind === "camera" ? (
        <span>相机没有出射光。请选中上游器件，再将相机选为目标。</span>
      ) : (
        <>
          {chooseBranch ? (
            <label>
              出射分支
              <select style={selectStyle} value={selectedBranch ? branchId : ""} disabled={busy} onChange={(event) => { setBranchId(event.target.value); setFeedback(null); }}>
                <option value="">请选择出射分支</option>
                {[...branches].map(([id, rays]) => (
                  <option key={id} value={id} disabled={rays.length !== 1}>
                    {rays.length === 1 ? emissionLabel(rays[0]) : `${id} · 光线不唯一`}
                  </option>
                ))}
              </select>
            </label>
          ) : emission ? <span>出射分支：{emissionLabel(emission)}</span> : (
            <span style={{ color: "#92400e" }}>当前器件无可用出射光，请检查光源、上游光路和分支功率。</span>
          )}
          {chooseBranch && !emission && ![...branches.values()].some((rays) => rays.length === 1) && (
            <span style={{ color: "#92400e" }}>没有可唯一指定的出射分支，请检查光路。</span>
          )}
          <label>
            目标器件
            <select style={selectStyle} value={target?.id ?? ""} disabled={busy || !targets.length} onChange={(event) => { setTargetId(event.target.value); setFeedback(null); }}>
              <option value="">{targets.length ? "请选择接收器件" : "无可用接收器件"}</option>
              {targets.map((candidate) => (
                <option key={candidate.id} value={candidate.id}>
                  {candidate.id} · {COMPONENT_REGISTRY[candidate.kind].label}{candidate.fixed ? "（固定）" : ""}{upstream.has(candidate.id) ? "（上游）" : ""}
                </option>
              ))}
            </select>
          </label>
          <button type="button" disabled={aimDisabled} onClick={() => void align("aim")} style={{ ...buttonStyle, opacity: aimDisabled ? 0.55 : 1 }}>
            转向目标
          </button>
          <span>{aimHint}</span>
          <button type="button" disabled={placeDisabled} onClick={() => void align("place_target")} style={{ ...buttonStyle, opacity: placeDisabled ? 0.55 : 1 }}>
            将目标移到出射光线上
          </button>
          <span>当前元件不动；接收面朝向入射光，反射镜、反射式 SLM 和分光镜保留法线。</span>
          {node.fixed && canAim && <span style={{ color: "#92400e" }}>当前元件已固定，不能旋转。</span>}
          {target?.fixed && <span style={{ color: "#92400e" }}>目标已固定，不能移动；固定目标仍可用于转向对准。</span>}
          {invalidTarget ? <span style={{ color: "#92400e" }}>{invalidTarget}</span> : behindRay && (
            <span style={{ color: "#92400e" }}>目标须位于所选出射方向前方才能沿光线放置。</span>
          )}
          <span>保留现有约束；若约束阻止对准，将显示原因。</span>
          {pending && <span role="status">正在对准…</span>}
          {feedback && <span role={feedback.error ? "alert" : "status"} style={{ color: feedback.error ? "#b91c1c" : "#15803d", overflowWrap: "anywhere" }}>{feedback.text}</span>}
        </>
      )}
    </section>
  );
}
