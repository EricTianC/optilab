import React, { useEffect, useState } from "react";
import { constraintTypeLabel, describeConstraint } from "../domain/commands";
import { COMPONENT_REGISTRY, getNodePorts, isLensKind } from "../domain/registry";
import type { ConstraintSpecDTO, SLMGeometryMode, SLMModulationMode } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";
import { DesignAlignmentPanel } from "./DesignAlignmentPanel";
import { SLMPhaseModal } from "./SLMPhaseModal";
const inputStyle: React.CSSProperties = {
  width: "100%",
  minWidth: 0,
  background: "var(--surface)",
  border: "1px solid var(--border-strong)",
  color: "var(--text)",
  borderRadius: 5,
  padding: "4px 6px",
  fontSize: 11.5,
  fontVariantNumeric: "tabular-nums",
};

function NumericDraftInput({
  value,
  step = 1,
  min,
  max,
  disallowZero = false,
  disabled = false,
  ariaLabel,
  style,
  onCommit,
}: {
  value: number;
  step?: number;
  min?: number;
  max?: number;
  disallowZero?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  style?: React.CSSProperties;
  onCommit: (nextValue: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  const [isFocused, setIsFocused] = useState(false);

  useEffect(() => {
    if (!isFocused) {
      setDraft(String(value));
    }
  }, [value, isFocused]);

  const commitDraft = () => {
    setIsFocused(false);
    const trimmed = draft.trim();
    if (trimmed === "" || trimmed === "-" || trimmed === ".") {
      setDraft(String(value));
      return;
    }
    const num = Number(trimmed);
    if (!Number.isFinite(num)) {
      setDraft(String(value));
      return;
    }
    if (disallowZero && Math.abs(num) < 1e-6) {
      setDraft(String(value));
      return;
    }
    if (min !== undefined && num < min) {
      setDraft(String(value));
      return;
    }
    if (max !== undefined && num > max) {
      setDraft(String(value));
      return;
    }
    if (num !== value) {
      onCommit(num);
    }
    setDraft(String(num));
  };

  return (
    <input
      aria-label={ariaLabel}
      type="number"
      step={step}
      min={min}
      max={max}
      disabled={disabled}
      value={draft}
      onFocus={() => setIsFocused(true)}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commitDraft}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          (e.currentTarget as HTMLInputElement).blur();
        } else if (e.key === "Escape") {
          setDraft(String(value));
          setIsFocused(false);
          (e.currentTarget as HTMLInputElement).blur();
        }
      }}
      style={style ?? inputStyle}
    />
  );
}

export const PropertyManager: React.FC<{ width?: number }> = ({ width = 244 }) => {
  const {
    workflowStage,
    project,
    projectId,
    segments,
    selectedNodeId,
    selectedNodeIds,
    selectedConstraintId,
    solveReport,
    slmPreviews,
    selectNode,
    updateNodePose,
    updateNodeFixed,
    updateNodeParam,
    updateNodeErrorSpec,
    updateSlmConfig,
    removeComponent,
    removeComponents,
    rotateSelectedNodes,
    updateBench,
    addPositionPinConstraint,
    updateConstraintDistance,
    updateConstraintBendAngle,
    updateConstraintTablePlane,
    updateConstraintPositionPin,
    toggleConstraintEnabled,
    removeConstraint,
  } = useOpticalBenchStore();

  const isGeometryFrozen = workflowStage !== "design";
  const [show3dPose, setShow3dPose] = useState(false);
  const [showErrorModel, setShowErrorModel] = useState(false);
  const [showSlmModal, setShowSlmModal] = useState(false);

  useEffect(() => {
    if (workflowStage !== "design") {
      setShowErrorModel(true);
    }
  }, [workflowStage]);

  const selectedNodes = project.nodes.filter((n) => selectedNodeIds.includes(n.id));
  const isMultiSelect = selectedNodes.length > 1;
  const selectedNode = !isMultiSelect ? (project.nodes.find((n) => n.id === selectedNodeId) ?? null) : null;
  const selectedConstraint = project.constraints.find((c) => c.id === selectedConstraintId) ?? null;
  const selectedNodePin = selectedNode
    ? project.constraints.find((c) => c.type === "position_pin" && c.node_id === selectedNode.id) ?? null
    : null;

  const estimateCurrentBendAngleDeg = (
    c: Extract<ConstraintSpecDTO, { type: "mirror_reflection" }>
  ): number => {
    const seg = segments.find((s) => s.to_node_id === c.mirror_node && s.from_node_id === c.in_node);
    if (seg && Number.isFinite(seg.incidence_angle_rad)) {
      const incDeg = Math.min(89.5, Math.max(0.5, (seg.incidence_angle_rad * 180) / Math.PI));
      return Number((180 - 2 * incDeg).toFixed(1));
    }
    const nIn = project.nodes.find((n) => n.id === c.in_node);
    const nMir = project.nodes.find((n) => n.id === c.mirror_node);
    const nOut = project.nodes.find((n) => n.id === c.out_node);
    if (nIn && nMir && nOut) {
      const ax = nMir.pose.x - nIn.pose.x;
      const ay = nMir.pose.y - nIn.pose.y;
      const bx = nOut.pose.x - nMir.pose.x;
      const by = nOut.pose.y - nMir.pose.y;
      const na = Math.hypot(ax, ay);
      const nb = Math.hypot(bx, by);
      if (na > 1e-6 && nb > 1e-6) {
        const cosB = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (na * nb)));
        const bend = (Math.acos(cosB) * 180) / Math.PI;
        if (bend > 0.5 && bend < 179.5) return Number(bend.toFixed(1));
      }
    }
    return 90.0;
  };

  return (
    <>
      <aside
      className="dock-aside optilab-scroll"
      style={{
        width,
        borderLeft: "1px solid var(--border)",
      }}
    >
      <div className="dock-header">
        属性检查器
      </div>

      {selectedNode ? (
        <div style={{ padding: 10, display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <div style={{ fontSize: 13.5, fontWeight: 700, color: "var(--text)" }}>{selectedNode.id}</div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                {COMPONENT_REGISTRY[selectedNode.kind].label}
              </div>
            </div>
            {!isGeometryFrozen && (
              <button
                type="button"
                className="ui-btn-danger"
                onClick={() => removeComponent(selectedNode.id)}
              >
                删除
              </button>
            )}
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <label className="pm-toggle" data-disabled={isGeometryFrozen}>
              <span>固定 6 DoF</span>
              <input
                type="checkbox"
                checked={selectedNode.fixed}
                disabled={isGeometryFrozen}
                onChange={(e) => updateNodeFixed(selectedNode.id, e.target.checked)}
              />
            </label>
            <label className="pm-toggle" data-disabled={isGeometryFrozen || selectedNode.fixed}>
              <span>锁定 XY</span>
              <input
                type="checkbox"
                checked={Boolean(selectedNodePin?.enabled)}
                disabled={isGeometryFrozen || selectedNode.fixed}
                onChange={(e) => {
                  if (e.target.checked) {
                    if (selectedNodePin) {
                      toggleConstraintEnabled(selectedNodePin.id);
                    } else {
                      addPositionPinConstraint(selectedNode.id, selectedNode.pose.x, selectedNode.pose.y);
                    }
                  } else if (selectedNodePin) {
                    removeConstraint(selectedNodePin.id);
                  }
                }}
              />
            </label>
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)" }}>
                台面位姿{" "}
                {isGeometryFrozen && (
                  <span style={{ color: "var(--warn)", fontSize: 10, fontWeight: 700 }}>· 已锁定</span>
                )}
              </span>
              <button
                type="button"
                onClick={() => setShow3dPose(!show3dPose)}
                className="tabular"
                style={{
                  border: "none",
                  background: "transparent",
                  padding: 0,
                  fontSize: 10.5,
                  color: "var(--text-muted)",
                  cursor: "pointer",
                }}
              >
                {show3dPose ? "▾ 收起 3D" : `▸ Z=${selectedNode.pose.z.toFixed(0)}`}
              </button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5 }}>
              {(["x", "y"] as const).map((axis) => (
                <label key={axis} style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                  <span style={{ fontSize: 10, color: "var(--text-muted)" }}>{axis.toUpperCase()}</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-${axis}`}
                    ariaLabel={`${selectedNode.id}-${axis}`}
                    disabled={selectedNode.fixed || isGeometryFrozen}
                    value={Number(selectedNode.pose[axis].toFixed(2))}
                    onCommit={(num) => updateNodePose(selectedNode.id, { [axis]: num })}
                    style={{
                      ...inputStyle,
                      background: selectedNode.fixed || isGeometryFrozen ? "var(--surface-subtle)" : "var(--surface)",
                    }}
                  />
                </label>
              ))}
              <label style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                <span style={{ fontSize: 10, color: "var(--text-muted)" }}>RZ (°)</span>
                <NumericDraftInput
                  key={`${selectedNode.id}-rz`}
                  ariaLabel={`${selectedNode.id}-rz`}
                  disabled={selectedNode.fixed || isGeometryFrozen}
                  value={Number(((selectedNode.pose.rz * 180) / Math.PI).toFixed(2))}
                  onCommit={(deg) =>
                    updateNodePose(selectedNode.id, { rz: (deg * Math.PI) / 180 })
                  }
                  style={{
                    ...inputStyle,
                    background: selectedNode.fixed || isGeometryFrozen ? "var(--surface-subtle)" : "var(--surface)",
                  }}
                />
              </label>
            </div>
            {show3dPose && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5, marginTop: 6 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                  <span style={{ fontSize: 10, color: "var(--text-muted)" }}>Z (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-z`}
                    ariaLabel={`${selectedNode.id}-z`}
                    disabled={selectedNode.fixed || isGeometryFrozen}
                    value={Number(selectedNode.pose.z.toFixed(2))}
                    onCommit={(num) => updateNodePose(selectedNode.id, { z: num })}
                    style={{
                      ...inputStyle,
                      background: selectedNode.fixed || isGeometryFrozen ? "var(--surface-subtle)" : "var(--surface)",
                    }}
                  />
                </label>
                {(["rx", "ry"] as const).map((rot) => (
                  <label key={rot} style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                    <span style={{ fontSize: 10, color: "var(--text-muted)" }}>{rot.toUpperCase()} (°)</span>
                    <NumericDraftInput
                      key={`${selectedNode.id}-${rot}`}
                      ariaLabel={`${selectedNode.id}-${rot}`}
                      disabled={selectedNode.fixed || isGeometryFrozen}
                      value={Number(((selectedNode.pose[rot] * 180) / Math.PI).toFixed(2))}
                      onCommit={(deg) =>
                        updateNodePose(selectedNode.id, { [rot]: (deg * Math.PI) / 180 })
                      }
                      style={{
                        ...inputStyle,
                        background: selectedNode.fixed || isGeometryFrozen ? "var(--surface-subtle)" : "var(--surface)",
                      }}
                    />
                  </label>
                ))}
              </div>
            )}
          </div>

          {selectedNode.kind === "slm" && (
            <div className="pm-card">
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 10.5 }}>
                  <span style={{ color: "var(--text-muted)", fontWeight: 600 }}>光路形态</span>
                  <select
                    aria-label={`${selectedNode.id}-geometry_mode`}
                    className="optilab-select"
                    value={selectedNode.geometry_mode ?? "transmissive"}
                    onChange={(e) =>
                      updateSlmConfig(selectedNode.id, { geometry_mode: e.target.value as SLMGeometryMode })
                    }
                  >
                    <option value="transmissive">透射式</option>
                    <option value="reflective">反射式 LCoS</option>
                  </select>
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 10.5 }}>
                  <span style={{ color: "var(--text-muted)", fontWeight: 600 }}>调制模式</span>
                  <select
                    aria-label={`${selectedNode.id}-modulation_mode`}
                    className="optilab-select"
                    value={selectedNode.modulation_mode ?? "phase"}
                    onChange={(e) =>
                      updateSlmConfig(selectedNode.id, { modulation_mode: e.target.value as SLMModulationMode })
                    }
                  >
                    <option value="phase">纯相位</option>
                    <option value="amplitude">振幅型</option>
                  </select>
                </label>
              </div>
              <button
                type="button"
                onClick={() => setShowSlmModal(true)}
                style={{
                  width: "100%",
                  height: 26,
                  borderRadius: 5,
                  border: "none",
                  background: "#7c3aed",
                  color: "#ffffff",
                  fontWeight: 600,
                  fontSize: 11.5,
                  cursor: "pointer",
                }}
              >
                相位编辑器 ({(selectedNode.phase_layers ?? []).length} 层)
              </button>
            </div>
          )}

          {!isGeometryFrozen && <DesignAlignmentPanel key={`${projectId}:${selectedNode.id}`} node={selectedNode} />}

          <div>
            <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", marginBottom: 4 }}>
              物理参数
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {COMPONENT_REGISTRY[selectedNode.kind].paramFields.map((f) => {
                const fieldId = `${selectedNode.id}-${f.key}`;
                const value =
                  selectedNode.params[f.key] ??
                  (selectedNode.kind === "camera" &&
                  (f.key === "sensor_width_mm" || f.key === "sensor_height_mm")
                    ? 2 * (selectedNode.params.aperture_radius_mm ?? 5.0)
                    : undefined) ??
                  COMPONENT_REGISTRY[selectedNode.kind].defaultParams[f.key] ??
                  0;
                if (f.control === "checkbox") {
                  return (
                    <label key={fieldId} className="pm-toggle">
                      <span>{f.label}</span>
                      <input
                        type="checkbox"
                        aria-label={fieldId}
                        checked={value === 1}
                        onChange={(e) => updateNodeParam(selectedNode.id, f.key, e.target.checked ? 1 : 0)}
                      />
                    </label>
                  );
                }
                return (
                  <label key={fieldId} style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                      {f.label} {f.unit ? `(${f.unit})` : ""}
                    </span>
                    <NumericDraftInput
                      ariaLabel={fieldId}
                      step={f.step}
                      min={f.min}
                      max={f.max}
                      disallowZero={f.key === "focal_length_mm"}
                      value={value}
                      onCommit={(num) => updateNodeParam(selectedNode.id, f.key, num)}
                    />
                    {f.help && <small style={{ fontSize: 10, color: "var(--text-muted)", lineHeight: 1.35 }}>{f.help}</small>}
                  </label>
                );
              })}
            </div>
            {selectedNode.kind === "camera" && (() => {
              const apR = selectedNode.params.aperture_radius_mm ?? 5.0;
              const wMm = selectedNode.params.sensor_width_mm ?? 2 * apR;
              const hMm = selectedNode.params.sensor_height_mm ?? 2 * apR;
              const pitchUm = Math.max(0.5, selectedNode.params.pixel_pitch_um ?? 3.45);
              const bin = Math.max(1, Math.round(selectedNode.params.binning ?? 1));
              const effUm = pitchUm * bin;
              const resX = Math.max(1, Math.round((wMm * 1000) / effUm));
              const resY = Math.max(1, Math.round((hMm * 1000) / effUm));
              return (
                <div className="tabular" style={{ marginTop: 6, padding: "5px 7px", borderRadius: 5, background: "var(--ok-soft)", border: "1px solid var(--ok-border)", fontSize: 10.5, color: "var(--ok)", lineHeight: 1.45 }}>
                  阵列: <strong>{resX} × {resY} px</strong> · {effUm.toFixed(2)} μm
                </div>
              );
            })()}
          </div>

          <div style={{ borderTop: "1px solid var(--border)", paddingTop: 6 }}>
            <button
              type="button"
              onClick={() => setShowErrorModel(!showErrorModel)}
              style={{
                width: "100%",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                border: "none",
                background: "transparent",
                padding: "2px 0",
                fontSize: 11,
                fontWeight: 600,
                color: "var(--text-secondary)",
                cursor: "pointer",
              }}
            >
              <span>{showErrorModel ? "▾ 偏置与公差" : "▸ 偏置与公差"}</span>
              <span className="tabular" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                ±{(selectedNode.error_spec?.pos_std_mm ?? 0.02).toFixed(2)}mm
              </span>
            </button>
            {showErrorModel && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5, marginTop: 5 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>位置公差 ±σ (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-pos_std`}
                    ariaLabel={`${selectedNode.id}-pos_std_mm`}
                    step={0.01}
                    min={0}
                    value={selectedNode.error_spec?.pos_std_mm ?? 0.02}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { pos_std_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>倾角公差 ±σ (mrad)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-tilt_std`}
                    ariaLabel={`${selectedNode.id}-tilt_std_mrad`}
                    step={0.1}
                    min={0}
                    value={selectedNode.error_spec?.tilt_std_mrad ?? 0.2}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { tilt_std_mrad: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>偏置 ΔX (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_dx`}
                    ariaLabel={`${selectedNode.id}-err_dx`}
                    step={0.05}
                    value={selectedNode.error_spec?.dx_mm ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { dx_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>偏置 ΔY (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_dy`}
                    ariaLabel={`${selectedNode.id}-err_dy`}
                    step={0.05}
                    value={selectedNode.error_spec?.dy_mm ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { dy_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>倾斜 θx (mrad)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_tx`}
                    ariaLabel={`${selectedNode.id}-err_tx`}
                    step={0.2}
                    value={selectedNode.error_spec?.tilt_x_mrad ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { tilt_x_mrad: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>轴向 ΔZ (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_dz`}
                    ariaLabel={`${selectedNode.id}-err_dz`}
                    step={0.1}
                    value={selectedNode.error_spec?.dz_mm ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { dz_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>俯仰 θy (mrad)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_ty`}
                    ariaLabel={`${selectedNode.id}-err_ty`}
                    step={0.2}
                    value={selectedNode.error_spec?.tilt_y_mrad ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { tilt_y_mrad: v })}
                  />
                </label>
                {isLensKind(selectedNode.kind) && (
                  <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <span style={{ fontSize: 10, color: "#64748b" }}>焦距偏差 Δf/f (%)</span>
                    <NumericDraftInput
                      key={`${selectedNode.id}-err_frel`}
                      ariaLabel={`${selectedNode.id}-focal_rel`}
                      step={0.5}
                      min={-45}
                      max={45}
                      value={Number(((selectedNode.error_spec?.focal_rel ?? 0) * 100).toFixed(2))}
                      onCommit={(pct) => updateNodeErrorSpec(selectedNode.id, { focal_rel: pct / 100 })}
                    />
                  </label>
                )}
                {isLensKind(selectedNode.kind) && (
                  <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <span style={{ fontSize: 10, color: "#64748b" }}>焦距公差 (%)</span>
                    <NumericDraftInput
                      key={`${selectedNode.id}-foc_std`}
                      ariaLabel={`${selectedNode.id}-focal_rel_std`}
                      step={0.5}
                      min={0}
                      max={30}
                      value={Number(((selectedNode.error_spec?.focal_rel_std ?? 0.005) * 100).toFixed(2))}
                      onCommit={(pct) => updateNodeErrorSpec(selectedNode.id, { focal_rel_std: pct / 100 })}
                    />
                  </label>
                )}
              </div>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 4, paddingTop: 2 }}>
            <span style={{ fontSize: 10.5, fontWeight: 600, color: "var(--text-muted)", marginRight: 2 }}>端口</span>
            {getNodePorts(selectedNode).map((p) => (
              <span key={p.name} className="pm-badge">
                .{p.name}
              </span>
            ))}
          </div>
        </div>
      ) : selectedConstraint ? (
        <div style={{ padding: 12, display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
              <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text)" }}>{selectedConstraint.id}</span>
              <span className="pm-badge">{constraintTypeLabel(selectedConstraint.type)}</span>
            </div>
            <div className="tabular" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
              {describeConstraint(selectedConstraint)}
            </div>
          </div>

          <label className="pm-toggle" data-disabled={isGeometryFrozen}>
            <span>启用</span>
            <input
              type="checkbox"
              disabled={isGeometryFrozen}
              checked={selectedConstraint.enabled}
              onChange={() => toggleConstraintEnabled(selectedConstraint.id)}
            />
          </label>

          {selectedConstraint.type === "table_plane" && (
            <div className="pm-card">
              <label style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <span style={{ fontSize: 11, color: "#64748b" }}>光轴高度 Z (mm)</span>
                <NumericDraftInput
                  key={`constraint-${selectedConstraint.id}-height`}
                  ariaLabel={`constraint-${selectedConstraint.id}-height`}
                  disabled={isGeometryFrozen}
                  value={selectedConstraint.height_mm}
                  onCommit={(v) => updateConstraintTablePlane(selectedConstraint.id, { height_mm: v })}
                />
              </label>
              <label className="pm-toggle" data-disabled={isGeometryFrozen}>
                <span>螺孔网格吸附</span>
                <input
                  type="checkbox"
                  disabled={isGeometryFrozen}
                  checked={
                    selectedConstraint.snap_grid_mm !== null &&
                    selectedConstraint.snap_grid_mm !== undefined
                  }
                  onChange={(e) =>
                    updateConstraintTablePlane(selectedConstraint.id, {
                      snap_grid_mm: e.target.checked ? project.bench.gridPitchMm : null,
                    })
                  }
                />
              </label>
              {selectedConstraint.snap_grid_mm !== null &&
                selectedConstraint.snap_grid_mm !== undefined && (
                  <label style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                    <span style={{ fontSize: 11, color: "#64748b" }}>螺距 (mm)</span>
                    <NumericDraftInput
                      key={`constraint-${selectedConstraint.id}-snap`}
                      ariaLabel={`constraint-${selectedConstraint.id}-snap`}
                      disabled={isGeometryFrozen}
                      min={1}
                      disallowZero
                      value={selectedConstraint.snap_grid_mm}
                      onCommit={(v) => updateConstraintTablePlane(selectedConstraint.id, { snap_grid_mm: v })}
                    />
                  </label>
                )}
            </div>
          )}

          {selectedConstraint.type === "position_pin" && (
            <div className="pm-card">
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 3, minWidth: 0 }}>
                  <span style={{ fontSize: 11, color: "#64748b" }}>X (mm)</span>
                  <NumericDraftInput
                    key={`constraint-${selectedConstraint.id}-x`}
                    ariaLabel={`constraint-${selectedConstraint.id}-x`}
                    disabled={isGeometryFrozen}
                    value={selectedConstraint.x_mm}
                    onCommit={(v) => updateConstraintPositionPin(selectedConstraint.id, { x_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 3, minWidth: 0 }}>
                  <span style={{ fontSize: 11, color: "#64748b" }}>Y (mm)</span>
                  <NumericDraftInput
                    key={`constraint-${selectedConstraint.id}-y`}
                    ariaLabel={`constraint-${selectedConstraint.id}-y`}
                    disabled={isGeometryFrozen}
                    value={selectedConstraint.y_mm}
                    onCommit={(v) => updateConstraintPositionPin(selectedConstraint.id, { y_mm: v })}
                  />
                </label>
              </div>
              <label className="pm-toggle" data-disabled={isGeometryFrozen}>
                <span>同时锁定 Z</span>
                <input
                  type="checkbox"
                  disabled={isGeometryFrozen}
                  checked={selectedConstraint.z_mm !== null && selectedConstraint.z_mm !== undefined}
                  onChange={(e) =>
                    updateConstraintPositionPin(selectedConstraint.id, {
                      z_mm: e.target.checked ? project.bench.postHeightMm : null,
                    })
                  }
                />
              </label>
              {selectedConstraint.z_mm !== null && selectedConstraint.z_mm !== undefined && (
                <label style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  <span style={{ fontSize: 11, color: "#64748b" }}>Z (mm)</span>
                  <NumericDraftInput
                    key={`constraint-${selectedConstraint.id}-z`}
                    ariaLabel={`constraint-${selectedConstraint.id}-z`}
                    disabled={isGeometryFrozen}
                    value={selectedConstraint.z_mm}
                    onCommit={(v) => updateConstraintPositionPin(selectedConstraint.id, { z_mm: v })}
                  />
                </label>
              )}
            </div>
          )}

          {selectedConstraint.type === "axial_distance" && (
            <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span style={{ fontSize: 11, color: "#64748b" }}>间距 (mm)</span>
              <NumericDraftInput
                key={`constraint-${selectedConstraint.id}-distance`}
                ariaLabel={`constraint-${selectedConstraint.id}-distance`}
                disabled={isGeometryFrozen}
                min={0.1}
                disallowZero
                value={selectedConstraint.distance_mm}
                onCommit={(v) => updateConstraintDistance(selectedConstraint.id, v)}
              />
            </label>
          )}

          {selectedConstraint.type === "mirror_reflection" && (
            <div className="pm-card">
              <label className="pm-toggle" data-disabled={isGeometryFrozen}>
                <span>锁定入射角</span>
                <input
                  type="checkbox"
                  disabled={isGeometryFrozen}
                  checked={
                    selectedConstraint.bend_angle_deg !== null &&
                    selectedConstraint.bend_angle_deg !== undefined
                  }
                  onChange={(e) =>
                    updateConstraintBendAngle(
                      selectedConstraint.id,
                      e.target.checked ? estimateCurrentBendAngleDeg(selectedConstraint) : null
                    )
                  }
                />
              </label>
              {selectedConstraint.bend_angle_deg !== null &&
                selectedConstraint.bend_angle_deg !== undefined && (
                  <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                      <span style={{ fontSize: 11, color: "#64748b" }}>入射角 θ (°)</span>
                      <span className="pm-badge">折转 {selectedConstraint.bend_angle_deg.toFixed(1)}°</span>
                    </div>
                    <NumericDraftInput
                      key={`constraint-${selectedConstraint.id}-inc`}
                      ariaLabel={`constraint-${selectedConstraint.id}-inc`}
                      disabled={isGeometryFrozen}
                      min={0.25}
                      max={89.75}
                      step={0.5}
                      disallowZero
                      value={Number(((180 - selectedConstraint.bend_angle_deg) / 2).toFixed(2))}
                      onCommit={(incDeg) =>
                        updateConstraintBendAngle(
                          selectedConstraint.id,
                          Number((180 - 2 * incDeg).toFixed(2))
                        )
                      }
                    />
                  </label>
                )}
            </div>
          )}

          {!isGeometryFrozen && (
            <button
              type="button"
              className="ui-btn-danger"
              onClick={() => removeConstraint(selectedConstraint.id)}
              style={{ width: "100%" }}
            >
              删除约束
            </button>
          )}
        </div>
      ) : isMultiSelect ? (
        <div style={{ padding: 12, display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="pm-card">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <strong style={{ fontSize: 12, color: "var(--text)" }}>
                已选中 {selectedNodes.length} 个元件
              </strong>
              <span className="pm-badge">
                可移动 {selectedNodes.filter((n) => !n.fixed).length}
              </span>
            </div>
            {!isGeometryFrozen && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4 }}>
                <button
                  type="button"
                  className="ui-btn tabular"
                  onClick={() => rotateSelectedNodes(-15)}
                >
                  -15°
                </button>
                <button
                  type="button"
                  className="ui-btn tabular"
                  onClick={() => rotateSelectedNodes(15)}
                >
                  +15°
                </button>
                <button
                  type="button"
                  className="ui-btn tabular"
                  onClick={() => rotateSelectedNodes(90)}
                >
                  +90°
                </button>
              </div>
            )}
            <div style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 220, overflowY: "auto" }} className="optilab-scroll">
              {selectedNodes.map((n) => (
                <button
                  key={n.id}
                  type="button"
                  className="pm-dof-item"
                  onClick={() => selectNode(n.id)}
                >
                  <span style={{ fontWeight: 500 }}>
                    {n.id}
                    {n.fixed ? " · 固" : ""}
                  </span>
                  <span className="pm-badge mono-num">
                    ({n.pose.x.toFixed(0)}, {n.pose.y.toFixed(0)})
                  </span>
                </button>
              ))}
            </div>
            {!isGeometryFrozen && (
              <button
                type="button"
                className="ui-btn-danger"
                style={{ width: "100%" }}
                onClick={() => removeComponents(selectedNodes.map((n) => n.id))}
              >
                批量删除 ({selectedNodes.length})
              </button>
            )}
          </div>
        </div>
      ) : (
        <div style={{ padding: 12, display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="pm-card">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text)" }}>光学台面</span>
              <span className="pm-badge mono-num">
                {Math.round(project.bench.widthMm)}×{Math.round(project.bench.heightMm)} mm
              </span>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>宽 W (mm)</span>
                <NumericDraftInput
                  ariaLabel="bench-width-mm"
                  min={300}
                  max={6000}
                  step={100}
                  value={Math.round(project.bench.widthMm)}
                  onCommit={(widthMm) => updateBench({ widthMm })}
                />
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>高 H (mm)</span>
                <NumericDraftInput
                  ariaLabel="bench-height-mm"
                  min={300}
                  max={4000}
                  step={100}
                  value={Math.round(project.bench.heightMm)}
                  onCommit={(heightMm) => updateBench({ heightMm })}
                />
              </label>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
              {(
                [
                  [900, 600],
                  [1200, 900],
                  [1800, 1200],
                  [2400, 1200],
                ] as const
              ).map(([w, h]) => {
                const active =
                  Math.abs(project.bench.widthMm - w) < 1 && Math.abs(project.bench.heightMm - h) < 1;
                return (
                  <button
                    key={`${w}x${h}`}
                    type="button"
                    className="ui-btn mono-num"
                    style={{
                      height: 24,
                      fontSize: 10.5,
                      borderColor: active ? "var(--accent)" : undefined,
                      color: active ? "var(--accent-text)" : undefined,
                      background: active ? "var(--accent-soft)" : undefined,
                    }}
                    onClick={() => updateBench({ widthMm: w, heightMm: h })}
                  >
                    {w}×{h}
                  </button>
                );
              })}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>螺孔间距</span>
                <select
                  aria-label="bench-pitch"
                  className="optilab-input mono-num"
                  value={Math.abs(project.bench.gridPitchMm - 25.4) < 0.05 ? "25.4" : "25"}
                  onChange={(e) => {
                    const pitch = Number(e.target.value);
                    updateBench({
                      gridPitchMm: pitch,
                      unitSystem: pitch === 25.4 ? "imperial" : "metric",
                    });
                  }}
                >
                  <option value="25">25 mm (M6)</option>
                  <option value="25.4">25.4 mm (1&quot;)</option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>光轴高 Z</span>
                <NumericDraftInput
                  ariaLabel="bench-post-height-mm"
                  disabled={isGeometryFrozen}
                  min={10}
                  max={500}
                  step={5}
                  value={project.bench.postHeightMm}
                  onCommit={(postHeightMm) => updateBench({ postHeightMm })}
                />
              </label>
            </div>
            {project.nodes.length > 0 && (
              <button
                type="button"
                className="ui-btn"
                style={{ width: "100%", height: 26, fontSize: 11 }}
                onClick={() => {
                  const maxAbsX = Math.max(...project.nodes.map((n) => Math.abs(n.pose.x) + 150), 450);
                  const maxAbsY = Math.max(...project.nodes.map((n) => Math.abs(n.pose.y) + 150), 300);
                  const nextW = Math.min(6000, Math.max(600, Math.ceil((maxAbsX * 2) / 100) * 100));
                  const nextH = Math.min(4000, Math.max(600, Math.ceil((maxAbsY * 2) / 100) * 100));
                  updateBench({ widthMm: nextW, heightMm: nextH });
                }}
              >
                按元件范围自动适配台面
              </button>
            )}
          </div>
          {solveReport && (
            <div className="pm-card">
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                <span
                  style={{
                    fontSize: 12,
                    fontWeight: 700,
                    color: !solveReport.converged
                      ? "var(--danger)"
                      : solveReport.dof_remaining === 0
                        ? "var(--ok)"
                        : "var(--warn)",
                  }}
                >
                  {!solveReport.converged
                    ? "过约束冲突"
                    : solveReport.dof_remaining === 0
                      ? "完全约束"
                      : "欠约束"}
                </span>
                <span className="pm-badge">
                  DoF {solveReport.dof_remaining}/{solveReport.dof_total}
                </span>
              </div>
              <div className="tabular" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                残差 {solveReport.max_residual.toExponential(1)}
              </div>
              {(solveReport.unconstrained_modes?.length ?? 0) > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 2 }}>
                  {solveReport.unconstrained_modes!.map((mode, idx) => {
                    const targetNode = mode.node_ids.length === 1 ? mode.node_ids[0] : null;
                    return (
                      <button
                        key={`${mode.kind}_${idx}`}
                        type="button"
                        className="pm-dof-item"
                        disabled={!targetNode}
                        onClick={() => targetNode && selectNode(targetNode)}
                      >
                        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {mode.label}
                        </span>
                        <span className="pm-badge">{mode.dof}</span>
                      </button>
                    );
                  })}
                </div>
              )}
              {solveReport.conflicting_constraints.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 3, color: "var(--danger)", fontSize: 11 }}>
                  {solveReport.conflicting_constraints.map((msg, idx) => (
                    <div key={idx}>{msg}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </aside>
      {showSlmModal && selectedNode && selectedNode.kind === "slm" && (
        <SLMPhaseModal
          node={selectedNode}
          preview={slmPreviews[selectedNode.id] ?? null}
          onClose={() => setShowSlmModal(false)}
        />
      )}
    </>
  );
};
