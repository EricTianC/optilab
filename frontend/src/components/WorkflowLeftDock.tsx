import React, { useState } from "react";
import { constraintAccentColor, describeConstraint } from "../domain/commands";
import { COMPONENT_PALETTE_ORDER, COMPONENT_REGISTRY, isLensKind } from "../domain/registry";
import type { ConstraintSpecDTO, HardwareMode } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";
import { ComponentIcon } from "./Icons";

type TargetPresetKind = "diffraction_limited_spot" | "spot_array" | "top_hat" | "vortex_ring";

export const WorkflowLeftDock: React.FC<{ width?: number }> = ({ width = 236 }) => {
  const {
    workflowStage,
    project,
    activeTool,
    placingKind,
    selectedNodeIds,
    selectedConstraintId,
    triageReport,
    hardwareStatus,
    lastCalibrationResult,
    lastSynthesisResult,
    operatorRunning,
    setTool,
    selectNode,
    toggleNodeSelection,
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
      className="dock-aside optilab-scroll"
      style={{
        width,
        borderRight: "1px solid var(--border)",
      }}
    >
      {workflowStage === "design" && (
        <>
          {/* Palette */}
          <div style={{ padding: "8px 10px", borderBottom: "1px solid var(--border)" }}>
            <div
              style={{
                fontSize: 10.5,
                fontWeight: 700,
                color: "var(--text-muted)",
                marginBottom: 6,
                letterSpacing: "0.04em",
                textTransform: "uppercase",
              }}
            >
              元件库
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 4 }}>
              {COMPONENT_PALETTE_ORDER.map((kind) => {
                const meta = COMPONENT_REGISTRY[kind];
                const isPlacing = activeTool === "place" && placingKind === kind;
                return (
                  <button
                    key={kind}
                    type="button"
                    aria-label={meta.label}
                    aria-pressed={isPlacing}
                    onClick={() => setTool("place", kind)}
                    style={{
                      padding: "5px 6px",
                      borderRadius: 5,
                      border: `1px solid ${isPlacing ? "var(--accent-border)" : "var(--border)"}`,
                      background: isPlacing ? "var(--accent-soft)" : "var(--surface-subtle)",
                      color: isPlacing ? "var(--accent-text)" : "var(--text)",
                      fontSize: 11,
                      fontWeight: 600,
                      textAlign: "left",
                      cursor: "pointer",
                      display: "flex",
                      alignItems: "center",
                      gap: 5,
                    }}
                  >
                    <ComponentIcon kind={kind} size={13} color={isPlacing ? "var(--accent-text)" : meta.accentColor} />
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {meta.shortTag}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* FeatureManager Tree: Nodes */}
          <div style={{ padding: "8px 10px", borderBottom: "1px solid var(--border)" }}>
            <div style={{ fontSize: 10.5, fontWeight: 700, color: "var(--text-muted)", marginBottom: 6, letterSpacing: "0.04em" }}>
              元件 ({project.nodes.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              {project.nodes.map((n) => {
                const isSel = selectedNodeIds.includes(n.id);
                return (
                  <button
                    key={n.id}
                    type="button"
                    onClick={(e) => {
                      if (e.shiftKey || e.ctrlKey || e.metaKey) toggleNodeSelection(n.id);
                      else selectNode(n.id);
                    }}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 4,
                      padding: "4px 6px",
                      borderRadius: 5,
                      border: `1px solid ${isSel ? "var(--accent-border)" : "transparent"}`,
                      background: isSel ? "var(--accent-soft)" : "transparent",
                      color: isSel ? "var(--accent-text)" : "var(--text)",
                      fontSize: 11.5,
                      cursor: "pointer",
                    }}
                  >
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 5, minWidth: 0, textAlign: "left" }}>
                      <ComponentIcon kind={n.kind} size={12} color={COMPONENT_REGISTRY[n.kind].accentColor} />
                      <strong style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{n.id}</strong>
                    </span>
                    <span className="tabular" style={{ fontSize: 10.5, color: "var(--text-muted)", flexShrink: 0 }}>
                      {n.fixed ? "固定" : `${n.pose.x.toFixed(0)}, ${n.pose.y.toFixed(0)}`}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* FeatureManager Tree: Constraints (grouped with native <details>) */}
          <div style={{ padding: "8px 10px", flex: 1 }}>
            <div style={{ fontSize: 10.5, fontWeight: 700, color: "var(--text-muted)", marginBottom: 6, letterSpacing: "0.04em" }}>
              约束 ({project.constraints.length})
            </div>
            {(() => {
              const optical = project.constraints.filter(
                (c) => c.type === "coaxial" || c.type === "axial_distance" || c.type === "mirror_reflection"
              );
              const anchors = project.constraints.filter(
                (c) => c.type === "table_plane" || c.type === "position_pin"
              );
              const renderRows = (items: ConstraintSpecDTO[]) => (
                <div className="constraint-group-list">
                  {items.map((c, idx) => {
                    const isSel = c.id === selectedConstraintId;
                    return (
                      <div
                        key={c.id || `c_${idx}`}
                        className="constraint-row"
                        data-selected={isSel}
                        data-enabled={c.enabled}
                      >
                        <input
                          type="checkbox"
                          aria-label={`启用约束 ${c.id}`}
                          checked={c.enabled}
                          onChange={() => toggleConstraintEnabled(c.id)}
                        />
                        <button
                          type="button"
                          className="constraint-row-btn"
                          onClick={() => selectConstraint(c.id)}
                        >
                          <span
                            className="constraint-dot"
                            aria-hidden="true"
                            style={{ "--dot-color": constraintAccentColor(c.type) } as React.CSSProperties}
                          />
                          <span className="constraint-text">{describeConstraint(c)}</span>
                        </button>
                      </div>
                    );
                  })}
                </div>
              );
              return (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {optical.length > 0 && (
                    <details className="constraint-group" open>
                      <summary>
                        <span>光路配合</span>
                        <span className="pm-badge">{optical.length}</span>
                      </summary>
                      {renderRows(optical)}
                    </details>
                  )}
                  {anchors.length > 0 && (
                    <details className="constraint-group" open={optical.length === 0}>
                      <summary>
                        <span>台面与定位</span>
                        <span className="pm-badge">{anchors.length}</span>
                      </summary>
                      {renderRows(anchors)}
                    </details>
                  )}
                </div>
              );
            })()}
          </div>
        </>
      )}

      {workflowStage === "align" && (
        <div style={{ padding: "8px 10px", display: "flex", flexDirection: "column", gap: 10 }}>
          {/* Triage summary bar */}
          <div className="pm-card">
            <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text)" }}>
              装调误差分诊
            </div>
            <div className="tabular" style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4, fontSize: 10.5 }}>
              <div style={{ padding: "3px 5px", borderRadius: 4, background: "var(--danger-soft)", border: "1px solid var(--danger-border)", color: "var(--danger)", textAlign: "center", fontWeight: 700 }}>
                必调 {triageReport?.summary.human_must_count ?? 0}
              </div>
              <div style={{ padding: "3px 5px", borderRadius: 4, background: "var(--warn-soft)", border: "1px solid var(--warn-border)", color: "var(--warn)", textAlign: "center", fontWeight: 700 }}>
                SLM {triageReport?.summary.slm_absorbable_count ?? 0}
              </div>
              <div style={{ padding: "3px 5px", borderRadius: 4, background: "var(--accent-soft)", border: "1px solid var(--accent-border)", color: "var(--accent-text)", textAlign: "center", fontWeight: 700 }}>
                孪生 {triageReport?.summary.twin_absorbable_count ?? 0}
              </div>
            </div>
          </div>

          {/* Components with static bias & clipping badge */}
          <div>
            <div style={{ fontSize: 10.5, fontWeight: 700, color: "var(--text-muted)", marginBottom: 5 }}>
              偏置检测 ({project.nodes.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {project.nodes.map((n) => {
                const isSel = selectedNodeIds.includes(n.id);
                const es = n.error_spec;
                const posMag = Math.hypot(es?.dx_mm ?? 0, es?.dy_mm ?? 0, es?.dz_mm ?? 0);
                const tiltMag = Math.hypot(es?.tilt_x_mrad ?? 0, es?.tilt_y_mrad ?? 0);
                const sc = clearanceByNode.get(n.id);
                const clipPct = sc ? sc.clipping_loss * 100 : 0;
                return (
                  <button
                    key={n.id}
                    type="button"
                    onClick={() => selectNode(n.id)}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      padding: "5px 7px",
                      borderRadius: 5,
                      border: `1px solid ${isSel ? "var(--accent-border)" : "var(--border)"}`,
                      background: isSel ? "var(--accent-soft)" : "var(--surface-subtle)",
                      color: "var(--text)",
                      fontSize: 11,
                      cursor: "pointer",
                      gap: 4,
                    }}
                  >
                    <span>
                      <strong>{n.id}</strong>{" "}
                      <span style={{ color: "var(--text-muted)", fontSize: 10 }}>({n.kind})</span>
                    </span>
                    <span className="tabular" style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10 }}>
                      {clipPct > 2.0 && (
                        <span style={{ padding: "1px 4px", borderRadius: 3, background: "var(--danger-soft)", color: "var(--danger)", fontWeight: 700 }}>
                          截光 {clipPct.toFixed(0)}%
                        </span>
                      )}
                      {posMag > 1e-3 || tiltMag > 1e-3 ? (
                        <span style={{ padding: "1px 4px", borderRadius: 3, background: "var(--accent-soft)", color: "var(--accent-text)", fontWeight: 600 }}>
                          {posMag > 1e-3 ? `Δ${posMag.toFixed(2)}mm` : `${tiltMag.toFixed(1)}mrad`}
                        </span>
                      ) : (
                        <span style={{ color: "var(--text-muted)" }}>0</span>
                      )}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Triage Action Cards */}
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ fontSize: 10.5, fontWeight: 700, color: "var(--text-muted)" }}>分诊建议</div>
            {(triageReport?.items ?? [])
              .filter((it) => it.category === "human_must_adjust")
              .map((it, i) => (
                <div
                  key={`human_${it.node_id}_${i}`}
                  style={{
                    padding: "7px 8px",
                    borderRadius: 6,
                    background: "var(--danger-soft)",
                    border: "1px solid var(--danger-border)",
                    fontSize: 11,
                    color: "var(--danger)",
                    lineHeight: 1.45,
                  }}
                >
                  <div style={{ fontWeight: 700, marginBottom: 2 }}>
                    必调 · {it.recommended_knob ?? it.node_id}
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
                    background: "var(--warn-soft)",
                    border: "1px solid var(--warn-border)",
                    fontSize: 11,
                    color: "var(--warn)",
                    lineHeight: 1.45,
                  }}
                >
                  <div className="tabular" style={{ fontWeight: 700, marginBottom: 2 }}>
                    SLM 可吸收 · 闪耀 {it.compensation?.budget_pct ?? 0}%
                  </div>
                  <div style={{ marginBottom: 6 }}>{it.message}</div>
                  <button
                    type="button"
                    disabled={operatorRunning}
                    onClick={() => void applyTriageCompensation(it.compensation?.slm_node_id)}
                    style={{
                      width: "100%",
                      padding: "5px 8px",
                      borderRadius: 5,
                      border: "none",
                      background: "#d97706",
                      color: "#ffffff",
                      fontSize: 11.5,
                      fontWeight: 700,
                      cursor: "pointer",
                    }}
                  >
                    {operatorRunning ? "应用中…" : "由 SLM 吸收"}
                  </button>
                </div>
              ))}

            {(triageReport?.items ?? []).some((it) => it.category === "twin_absorbable") && (
              <details
                className="constraint-group"
                style={{
                  padding: "6px 8px",
                  borderRadius: 6,
                  background: "var(--accent-soft)",
                  border: "1px solid var(--accent-border)",
                  fontSize: 11,
                  color: "var(--accent-text)",
                }}
              >
                <summary style={{ color: "var(--accent-text)" }}>
                  <span>数字孪生已吸收</span>
                  <span className="pm-badge">{triageReport?.summary.twin_absorbable_count ?? 0}</span>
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
          <div className="pm-card">
            <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text)" }}>
              1 · 数据与控制流源
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              {(
                [
                  ["twin_sim", "孪生仿真 (Twin Sim)"],
                  ["virtual_rig", "虚拟实机 (含随机偏差)"],
                  ["local_driver", "本地驱动适配器"],
                  ["external_stream", "外部实机流 HTTP"],
                ] as const
              ).map(([mode, label]) => {
                const active = (hardwareStatus?.mode ?? "twin_sim") === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    className="ui-btn"
                    data-active={active}
                    disabled={operatorRunning}
                    onClick={() => void configureHardwareBridge(mode as HardwareMode, rigSeed)}
                    style={{ justifyContent: "flex-start", width: "100%" }}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            {hardwareStatus?.mode === "virtual_rig" && (
              <div style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 2 }}>
                <span className="tabular" style={{ fontSize: 10.5, color: "var(--text-secondary)" }}>#{hardwareStatus.rig_seed}</span>
                <button
                  type="button"
                  className="ui-btn"
                  disabled={operatorRunning}
                  onClick={() => {
                    const nextSeed = rigSeed + 1;
                    setRigSeed(nextSeed);
                    void configureHardwareBridge("virtual_rig", nextSeed);
                  }}
                  style={{ flex: 1 }}
                >
                  重抽偏差
                </button>
              </div>
            )}

            {hardwareStatus?.mode === "local_driver" && (
              <div
                style={{
                  padding: "5px 6px",
                  borderRadius: 4,
                  background: "var(--surface)",
                  border: "1px solid var(--border)",
                  fontSize: 10,
                  color: "var(--text-secondary)",
                  lineHeight: 1.45,
                }}
              >
                <div>
                  SLM:{" "}
                  <strong style={{ color: "var(--text)" }}>
                    {Object.values(hardwareStatus.local_drivers?.slms ?? {})[0]?.driver_name ?? "未挂载"}
                  </strong>
                </div>
                <div>
                  相机:{" "}
                  <strong style={{ color: "var(--text)" }}>
                    {Object.values(hardwareStatus.local_drivers?.cameras ?? {})[0]?.driver_name ?? "未挂载"}
                  </strong>
                </div>
              </div>
            )}

            {hardwareStatus?.mode === "external_stream" && (
              <div
                className="tabular"
                style={{
                  padding: "5px 6px",
                  borderRadius: 4,
                  background: "var(--surface)",
                  border: "1px solid var(--border)",
                  fontSize: 10,
                  color: "var(--text-secondary)",
                  lineHeight: 1.45,
                  wordBreak: "break-all",
                }}
              >
                <div>推帧: <code>/api/v1/hardware/camera/{firstCamId}/push-frame</code></div>
                <div>上屏: <code>/api/v1/hardware/slm/{firstSlmId}/active-pattern?native=true</code></div>
                <div style={{ marginTop: 2, color: "var(--text)", fontWeight: 600 }}>
                  帧 #{hardwareStatus.external_cameras[firstCamId]?.frame_seq ?? 0} · SLM #{hardwareStatus.slm_phase_revision}
                  {hardwareStatus.external_cameras[firstCamId]?.is_synced_to_slm ? " (同步)" : ""}
                </div>
              </div>
            )}
          </div>

          {/* Card 2: Probe Calibration */}
          <div className="pm-card">
            <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text)" }}>
              2 · 探针位形反演
            </div>
            <label style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 10.5 }}>
              <span style={{ color: "var(--text-muted)" }}>待标定元件</span>
              <select
                className="optilab-select"
                value={resolvedInferId}
                onChange={(e) => setInferNodeId(e.target.value)}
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
              className="ui-btn-primary"
              disabled={operatorRunning || !resolvedInferId}
              onClick={() => void runProbeCalibration(resolvedInferId)}
              style={{ width: "100%" }}
            >
              {operatorRunning ? "运行中…" : "5 帧探针标定"}
            </button>
            {lastCalibrationResult && (
              <div
                className="tabular"
                style={{
                  padding: "5px 6px",
                  borderRadius: 5,
                  background: "var(--accent-soft)",
                  border: "1px solid var(--accent-border)",
                  fontSize: 10.5,
                  color: "var(--accent-text)",
                  lineHeight: 1.45,
                }}
              >
                <div>
                  残差:{" "}
                  <strong>
                    {lastCalibrationResult.residual_before_mm.toFixed(3)} → {lastCalibrationResult.residual_after_mm.toFixed(4)} mm
                  </strong>
                </div>
                <div>
                  {lastCalibrationResult.infer_node_id}:{" "}
                  {Object.entries(lastCalibrationResult.inferred_offset)
                    .map(([k, v]) => `${k.replace("_mm", "")}=${v.toFixed(3)}`)
                    .join(", ")}
                </div>
              </div>
            )}
          </div>

          {/* Card 3: Target Wavefront Synthesis */}
          <div className="pm-card">
            <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text)" }}>
              3 · 目标波前优化
            </div>
            <label style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 10.5 }}>
              <span style={{ color: "var(--text-muted)" }}>目标光场</span>
              <select
                className="optilab-select"
                value={targetKind}
                onChange={(e) => setTargetKind(e.target.value as TargetPresetKind)}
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
                width: "100%",
                height: 26,
                borderRadius: 5,
                border: "none",
                background: "#7c3aed",
                color: "#ffffff",
                fontSize: 11.5,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              {operatorRunning ? "优化中…" : "优化 SLM 相位"}
            </button>
            {lastSynthesisResult && (
              <div
                className="tabular"
                style={{
                  padding: "5px 6px",
                  borderRadius: 5,
                  background: "var(--accent-soft)",
                  border: "1px solid var(--accent-border)",
                  fontSize: 10.5,
                  color: "var(--accent-text)",
                  lineHeight: 1.45,
                }}
              >
                <div>
                  Strehl:{" "}
                  <strong>
                    {lastSynthesisResult.initial_strehl.toFixed(3)} → {lastSynthesisResult.final_strehl.toFixed(3)}
                  </strong>
                </div>
                <div>
                  PCC: <strong>{lastSynthesisResult.target_pcc.toFixed(3)}</strong>
                  {lastSynthesisResult.uniformity_cv !== null &&
                    ` · CV ${(lastSynthesisResult.uniformity_cv * 100).toFixed(1)}%`}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </aside>
  );
};
