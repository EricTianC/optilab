import React, { useState } from "react";
import { describeConstraint } from "../domain/commands";
import { COMPONENT_PALETTE_ORDER, COMPONENT_REGISTRY, isLensKind } from "../domain/registry";
import type { HardwareMode } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

type TargetPresetKind = "diffraction_limited_spot" | "spot_array" | "top_hat" | "vortex_ring";

export const WorkflowLeftDock: React.FC = () => {
  const {
    workflowStage,
    project,
    activeTool,
    placingKind,
    selectedNodeId,
    selectedConstraintId,
    triageReport,
    hardwareStatus,
    lastCalibrationResult,
    lastSynthesisResult,
    operatorRunning,
    setTool,
    selectNode,
    selectConstraint,
    toggleConstraintEnabled,
    applyTriageCompensation,
    configureHardwareBridge,
    runProbeCalibration,
    runTargetSynthesis,
  } = useOpticalBenchStore();

  const [rigSeed, setRigSeed] = useState<number>(2026);
  const [inferNodeId, setInferNodeId] = useState<string>("");
  const [targetKind, setTargetKind] = useState<TargetPresetKind>("diffraction_limited_spot");

  const clearanceByNode = new Map(
    (triageReport?.surface_clearances ?? []).map((sc) => [sc.node_id, sc])
  );
  const calibratableNodes = project.nodes.filter((n) => n.kind !== "laser" && n.kind !== "camera");
  const defaultInferId =
    calibratableNodes.find((n) => isLensKind(n.kind))?.id ??
    calibratableNodes.find((n) => n.kind === "slm")?.id ??
    calibratableNodes[0]?.id ??
    "";
  const resolvedInferId =
    inferNodeId && calibratableNodes.some((n) => n.id === inferNodeId)
      ? inferNodeId
      : defaultInferId;

  const firstCamId = project.nodes.find((n) => n.kind === "camera")?.id ?? "cam1";
  const firstSlmId = project.nodes.find((n) => n.kind === "slm")?.id ?? "slm1";

  const handleSynthesize = () => {
    const spec: Record<string, unknown> = { kind: targetKind };
    if (targetKind === "spot_array") {
      spec.rows = 3;
      spec.cols = 3;
    } else if (targetKind === "vortex_ring") {
      spec.charge = 1;
    }
    void runTargetSynthesis(spec);
  };

  return (
    <aside
      style={{
        width: "clamp(205px, 19vw, 270px)",
        flexShrink: 0,
        background: "#ffffff",
        borderRight: "1px solid #cbd5e1",
        display: "flex",
        flexDirection: "column",
        overflowY: "auto",
      }}
    >
      {workflowStage === "design" && (
        <>
          {/* Palette */}
          <div style={{ padding: "8px 10px", borderBottom: "1px solid #e2e8f0" }}>
            <div
              style={{
                fontSize: 11,
                fontWeight: 700,
                color: "#475569",
                marginBottom: 6,
                textTransform: "uppercase",
              }}
            >
              元件库 · 点击后放置于 2D 平台
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 5 }}>
              {COMPONENT_PALETTE_ORDER.map((kind) => {
                const meta = COMPONENT_REGISTRY[kind];
                const isPlacing = activeTool === "place" && placingKind === kind;
                return (
                  <button
                    key={kind}
                    title={meta.label}
                    aria-pressed={isPlacing}
                    onClick={() => setTool("place", kind)}
                    style={{
                      padding: "6px 6px",
                      borderRadius: 4,
                      border: `1px solid ${isPlacing ? "#2563eb" : "#cbd5e1"}`,
                      background: isPlacing ? "#eff6ff" : "#f8fafc",
                      color: isPlacing ? "#1d4ed8" : "#0f172a",
                      fontSize: 11,
                      fontWeight: 600,
                      textAlign: "left",
                      cursor: "pointer",
                      display: "flex",
                      alignItems: "center",
                      gap: 5,
                    }}
                  >
                    <span
                      style={{
                        width: 8,
                        height: 8,
                        borderRadius: "50%",
                        background: meta.accentColor,
                        flexShrink: 0,
                      }}
                    />
                    <span>{meta.shortTag}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* FeatureManager Tree: Nodes */}
          <div style={{ padding: "8px 10px", borderBottom: "1px solid #e2e8f0" }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 6 }}>
              装配体元件 ({project.nodes.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {project.nodes.map((n) => {
                const isSel = n.id === selectedNodeId;
                return (
                  <button
                    key={n.id}
                    onClick={() => selectNode(n.id)}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 4,
                      padding: "4px 8px",
                      borderRadius: 4,
                      border: `1px solid ${isSel ? "#2563eb" : "transparent"}`,
                      background: isSel ? "#eff6ff" : "transparent",
                      color: isSel ? "#1d4ed8" : "#0f172a",
                      fontSize: 11.5,
                      cursor: "pointer",
                    }}
                  >
                    <span style={{ minWidth: 0, overflowWrap: "anywhere", textAlign: "left" }}>
                      <strong>{n.id}</strong>{" "}
                      <span style={{ color: "#64748b", fontSize: 10.5 }}>({n.kind})</span>
                    </span>
                    <span style={{ fontSize: 10.5, color: "#64748b", flexShrink: 0 }}>
                      {n.fixed ? "固定" : `${n.pose.x.toFixed(0)},${n.pose.y.toFixed(0)}`}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* FeatureManager Tree: Constraints */}
          <div style={{ padding: "8px 10px", flex: 1 }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 6 }}>
              几何配合约束 ({project.constraints.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {project.constraints.map((c, idx) => {
                const isSel = c.id === selectedConstraintId;
                return (
                  <div
                    key={c.id || `c_${idx}`}
                    onClick={() => selectConstraint(c.id)}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 6,
                      padding: "4px 6px",
                      borderRadius: 4,
                      border: `1px solid ${isSel ? "#2563eb" : "transparent"}`,
                      background: isSel ? "#eff6ff" : "transparent",
                      color: c.enabled ? "#0f172a" : "#94a3b8",
                      fontSize: 11,
                      cursor: "pointer",
                      textDecoration: c.enabled ? "none" : "line-through",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={c.enabled}
                      onClick={(e) => e.stopPropagation()}
                      onChange={() => toggleConstraintEnabled(c.id)}
                    />
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {describeConstraint(c)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}

      {workflowStage === "align" && (
        <div style={{ padding: "8px 10px", display: "flex", flexDirection: "column", gap: 10 }}>
          {/* Triage summary bar */}
          <div
            style={{
              padding: "7px 8px",
              borderRadius: 6,
              background: "#f8fafc",
              border: "1px solid #e2e8f0",
            }}
          >
            <div style={{ fontSize: 11, fontWeight: 700, color: "#334155", marginBottom: 5 }}>
              搭建误差物理分诊
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4, fontSize: 10.5 }}>
              <div style={{ padding: "3px 5px", borderRadius: 4, background: "#fef2f2", color: "#b91c1c", textAlign: "center", fontWeight: 700 }}>
                必调 {triageReport?.summary.human_must_count ?? 0}
              </div>
              <div style={{ padding: "3px 5px", borderRadius: 4, background: "#fffbeb", color: "#b45309", textAlign: "center", fontWeight: 700 }}>
                SLM {triageReport?.summary.slm_absorbable_count ?? 0}
              </div>
              <div style={{ padding: "3px 5px", borderRadius: 4, background: "#eff6ff", color: "#1d4ed8", textAlign: "center", fontWeight: 700 }}>
                孪生 {triageReport?.summary.twin_absorbable_count ?? 0}
              </div>
            </div>
          </div>

          {/* Components with static bias & clipping badge */}
          <div>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 4 }}>
              实际搭建偏置检测 ({project.nodes.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {project.nodes.map((n) => {
                const isSel = n.id === selectedNodeId;
                const es = n.error_spec;
                const posMag = Math.hypot(es?.dx_mm ?? 0, es?.dy_mm ?? 0, es?.dz_mm ?? 0);
                const tiltMag = Math.hypot(es?.tilt_x_mrad ?? 0, es?.tilt_y_mrad ?? 0);
                const sc = clearanceByNode.get(n.id);
                const clipPct = sc ? sc.clipping_loss * 100 : 0;
                return (
                  <button
                    key={n.id}
                    onClick={() => selectNode(n.id)}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      padding: "5px 7px",
                      borderRadius: 4,
                      border: `1px solid ${isSel ? "#2563eb" : "#e2e8f0"}`,
                      background: isSel ? "#eff6ff" : "#ffffff",
                      color: "#0f172a",
                      fontSize: 11,
                      cursor: "pointer",
                      gap: 4,
                    }}
                  >
                    <span>
                      <strong>{n.id}</strong>{" "}
                      <span style={{ color: "#64748b", fontSize: 10 }}>({n.kind})</span>
                    </span>
                    <span style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10 }}>
                      {clipPct > 2.0 && (
                        <span style={{ padding: "1px 4px", borderRadius: 3, background: "#fee2e2", color: "#b91c1c", fontWeight: 700 }}>
                          截光 {clipPct.toFixed(0)}%
                        </span>
                      )}
                      {posMag > 1e-3 || tiltMag > 1e-3 ? (
                        <span style={{ padding: "1px 4px", borderRadius: 3, background: "#dbeafe", color: "#1d4ed8", fontWeight: 600 }}>
                          {posMag > 1e-3 ? `Δ${posMag.toFixed(2)}mm` : `${tiltMag.toFixed(1)}mrad`}
                        </span>
                      ) : (
                        <span style={{ color: "#94a3b8" }}>0 偏置</span>
                      )}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Triage Action Cards */}
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#475569" }}>分诊建议与操作</div>
            {(triageReport?.items ?? [])
              .filter((it) => it.category === "human_must_adjust")
              .map((it, i) => (
                <div
                  key={`human_${it.node_id}_${i}`}
                  style={{
                    padding: "7px 8px",
                    borderRadius: 6,
                    background: "#fef2f2",
                    border: "1px solid #fecaca",
                    fontSize: 11,
                    color: "#991b1b",
                    lineHeight: 1.45,
                  }}
                >
                  <div style={{ fontWeight: 700, marginBottom: 2 }}>
                    人工必调 · {it.recommended_knob ?? it.node_id}
                  </div>
                  <div>{it.message}</div>
                </div>
              ))}

            {(triageReport?.items ?? [])
              .filter((it) => it.category === "slm_absorbable")
              .map((it, i) => (
                <div
                  key={`slm_${it.node_id}_${i}`}
                  style={{
                    padding: "7px 8px",
                    borderRadius: 6,
                    background: "#fffbeb",
                    border: "1px solid #fde68a",
                    fontSize: 11,
                    color: "#92400e",
                    lineHeight: 1.45,
                  }}
                >
                  <div style={{ fontWeight: 700, marginBottom: 2 }}>
                    SLM 可吸收 · 闪耀预算 {it.compensation?.budget_pct ?? 0}%
                  </div>
                  <div style={{ marginBottom: 6 }}>{it.message}</div>
                  <button
                    type="button"
                    disabled={operatorRunning}
                    onClick={() => void applyTriageCompensation(it.compensation?.slm_node_id)}
                    style={{
                      width: "100%",
                      padding: "5px 8px",
                      borderRadius: 4,
                      border: "none",
                      background: "#d97706",
                      color: "#ffffff",
                      fontSize: 11.5,
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    {operatorRunning ? "应用中..." : "一键由 SLM 吸收"}
                  </button>
                </div>
              ))}

            {(triageReport?.items ?? []).some((it) => it.category === "twin_absorbable") && (
              <details
                style={{
                  padding: "6px 8px",
                  borderRadius: 6,
                  background: "#eff6ff",
                  border: "1px solid #bfdbfe",
                  fontSize: 11,
                  color: "#1e40af",
                }}
              >
                <summary style={{ cursor: "pointer", fontWeight: 700 }}>
                  数字孪生已吸收 ({triageReport?.summary.twin_absorbable_count ?? 0})
                </summary>
                <div style={{ marginTop: 5, display: "flex", flexDirection: "column", gap: 4 }}>
                  {(triageReport?.items ?? [])
                    .filter((it) => it.category === "twin_absorbable")
                    .map((it, i) => (
                      <div key={`twin_${it.node_id}_${i}`} style={{ lineHeight: 1.4 }}>
                        • {it.message}
                      </div>
                    ))}
                </div>
              </details>
            )}
          </div>
        </div>
      )}

      {workflowStage === "live" && (
        <div style={{ padding: "8px 10px", display: "flex", flexDirection: "column", gap: 9 }}>
          {/* Card 1: Hardware / Data Source */}
          <div
            style={{
              padding: "8px 9px",
              borderRadius: 6,
              background: "#f8fafc",
              border: "1px solid #cbd5e1",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div style={{ fontSize: 11, fontWeight: 700, color: "#0f172a" }}>
              1 · 数据与控制流源
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              {(
                [
                  ["twin_sim", "孪生仿真 (Twin Sim)"],
                  ["virtual_rig", "虚拟实机 (含未知装调误差)"],
                  ["local_driver", "本地驱动适配器 (Local Driver)"],
                  ["external_stream", "外部实机流 HTTP (Worker)"],
                ] as const
              ).map(([mode, label]) => {
                const active = (hardwareStatus?.mode ?? "twin_sim") === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    disabled={operatorRunning}
                    onClick={() => void configureHardwareBridge(mode as HardwareMode, rigSeed)}
                    style={{
                      padding: "5px 7px",
                      borderRadius: 4,
                      border: `1px solid ${active ? "#2563eb" : "#cbd5e1"}`,
                      background: active ? "#eff6ff" : "#ffffff",
                      color: active ? "#1d4ed8" : "#334155",
                      fontSize: 11,
                      fontWeight: active ? 700 : 500,
                      textAlign: "left",
                      cursor: "pointer",
                    }}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            {hardwareStatus?.mode === "virtual_rig" && (
              <div style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 2 }}>
                <span style={{ fontSize: 10.5, color: "#475569" }}>种子 #{hardwareStatus.rig_seed}</span>
                <button
                  type="button"
                  disabled={operatorRunning}
                  onClick={() => {
                    const nextSeed = rigSeed + 1;
                    setRigSeed(nextSeed);
                    void configureHardwareBridge("virtual_rig", nextSeed);
                  }}
                  style={{
                    flex: 1,
                    padding: "4px 6px",
                    borderRadius: 4,
                    border: "1px solid #cbd5e1",
                    background: "#ffffff",
                    fontSize: 10.5,
                    fontWeight: 600,
                    cursor: "pointer",
                  }}
                >
                  重抽随机装调偏差
                </button>
              </div>
            )}

            {hardwareStatus?.mode === "local_driver" && (
              <div
                style={{
                  padding: "5px 6px",
                  borderRadius: 4,
                  background: "#ffffff",
                  border: "1px solid #e2e8f0",
                  fontSize: 10,
                  color: "#475569",
                  lineHeight: 1.45,
                }}
              >
                <div>
                  SLM 驱动:{" "}
                  <strong>
                    {Object.values(hardwareStatus.local_drivers?.slms ?? {})[0]?.driver_name ?? "未挂载"}
                  </strong>
                </div>
                <div>
                  相机驱动:{" "}
                  <strong>
                    {Object.values(hardwareStatus.local_drivers?.cameras ?? {})[0]?.driver_name ?? "未挂载"}
                  </strong>
                </div>
              </div>
            )}

            {hardwareStatus?.mode === "external_stream" && (
              <div
                style={{
                  padding: "5px 6px",
                  borderRadius: 4,
                  background: "#ffffff",
                  border: "1px solid #e2e8f0",
                  fontSize: 10,
                  color: "#475569",
                  lineHeight: 1.45,
                  wordBreak: "break-all",
                }}
              >
                <div>
                  推帧: <code>/api/v1/hardware/camera/{firstCamId}/push-frame</code>
                </div>
                <div>
                  上屏: <code>/api/v1/hardware/slm/{firstSlmId}/active-pattern?native=true</code>
                </div>
                <div style={{ marginTop: 2, color: "#0f172a", fontWeight: 600 }}>
                  已收帧: #{hardwareStatus.external_cameras[firstCamId]?.frame_seq ?? 0} · SLM rev #
                  {hardwareStatus.slm_phase_revision}
                  {hardwareStatus.external_cameras[firstCamId]?.is_synced_to_slm ? " (已同步)" : ""}
                </div>
              </div>
            )}
          </div>

          {/* Card 2: Probe Calibration */}
          <div
            style={{
              padding: "8px 9px",
              borderRadius: 6,
              background: "#ffffff",
              border: "1px solid #cbd5e1",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div style={{ fontSize: 11, fontWeight: 700, color: "#0f172a" }}>
              2 · SLM-Cam 探针位形反演
            </div>
            <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 10.5 }}>
              <span style={{ color: "#64748b" }}>待标定元件</span>
              <select
                value={resolvedInferId}
                onChange={(e) => setInferNodeId(e.target.value)}
                style={{ padding: "4px 6px", borderRadius: 4, border: "1px solid #cbd5e1", fontSize: 11 }}
              >
                {calibratableNodes.map((n) => (
                  <option key={n.id} value={n.id}>
                    {n.id} ({n.kind})
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              disabled={operatorRunning || !resolvedInferId}
              onClick={() => void runProbeCalibration(resolvedInferId)}
              style={{
                padding: "6px 8px",
                borderRadius: 4,
                border: "none",
                background: "#0284c7",
                color: "#ffffff",
                fontSize: 11.5,
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              {operatorRunning ? "运行中..." : "运行 5 帧探针标定"}
            </button>
            {lastCalibrationResult && (
              <div
                style={{
                  padding: "5px 6px",
                  borderRadius: 4,
                  background: "#f0f9ff",
                  border: "1px solid #bae6fd",
                  fontSize: 10.5,
                  color: "#0369a1",
                  lineHeight: 1.45,
                }}
              >
                <div>
                  残差:{" "}
                  <strong>
                    {lastCalibrationResult.residual_before_mm.toFixed(3)} mm →{" "}
                    {lastCalibrationResult.residual_after_mm.toFixed(4)} mm
                  </strong>
                </div>
                <div>
                  反演 ({lastCalibrationResult.infer_node_id}):{" "}
                  {Object.entries(lastCalibrationResult.inferred_offset)
                    .map(([k, v]) => `${k.replace("_mm", "")}=${v.toFixed(3)}`)
                    .join(", ")}
                </div>
              </div>
            )}
          </div>

          {/* Card 3: Target Wavefront Synthesis */}
          <div
            style={{
              padding: "8px 9px",
              borderRadius: 6,
              background: "#ffffff",
              border: "1px solid #cbd5e1",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div style={{ fontSize: 11, fontWeight: 700, color: "#0f172a" }}>
              3 · 综合模型目标波前优化
            </div>
            <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 10.5 }}>
              <span style={{ color: "#64748b" }}>目标光场类型</span>
              <select
                value={targetKind}
                onChange={(e) => setTargetKind(e.target.value as TargetPresetKind)}
                style={{ padding: "4px 6px", borderRadius: 4, border: "1px solid #cbd5e1", fontSize: 11 }}
              >
                <option value="diffraction_limited_spot">消像差单焦点</option>
                <option value="spot_array">均匀点阵 3×3</option>
                <option value="top_hat">平顶光斑 Top-Hat</option>
                <option value="vortex_ring">涡旋光环 l=1</option>
              </select>
            </label>
            <button
              type="button"
              disabled={operatorRunning}
              onClick={handleSynthesize}
              style={{
                padding: "6px 8px",
                borderRadius: 4,
                border: "none",
                background: "#7c3aed",
                color: "#ffffff",
                fontSize: 11.5,
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              {operatorRunning ? "优化中..." : "基于当前位形优化 SLM"}
            </button>
            {lastSynthesisResult && (
              <div
                style={{
                  padding: "5px 6px",
                  borderRadius: 4,
                  background: "#faf5ff",
                  border: "1px solid #e9d5ff",
                  fontSize: 10.5,
                  color: "#6b21a8",
                  lineHeight: 1.45,
                }}
              >
                <div>
                  Strehl:{" "}
                  <strong>
                    {lastSynthesisResult.initial_strehl.toFixed(3)} →{" "}
                    {lastSynthesisResult.final_strehl.toFixed(3)}
                  </strong>
                </div>
                <div>
                  PCC: <strong>{lastSynthesisResult.target_pcc.toFixed(3)}</strong>
                  {lastSynthesisResult.uniformity_cv !== null &&
                    ` · CV: ${(lastSynthesisResult.uniformity_cv * 100).toFixed(1)}%`}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </aside>
  );
};
