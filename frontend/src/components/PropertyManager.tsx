import React, { useEffect, useState } from "react";
import { describeConstraint } from "../domain/commands";
import { COMPONENT_REGISTRY, getNodePorts, isLensKind } from "../domain/registry";
import type { SLMGeometryMode, SLMModulationMode } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";
import { DesignAlignmentPanel } from "./DesignAlignmentPanel";
import { SLMPhaseModal } from "./SLMPhaseModal";
const inputStyle: React.CSSProperties = {
  width: "100%",
  minWidth: 0,
  background: "#ffffff",
  border: "1px solid #cbd5e1",
  color: "#0f172a",
  borderRadius: 4,
  padding: "4px 6px",
  fontSize: 12,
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

export const PropertyManager: React.FC = () => {
  const {
    workflowStage,
    project,
    projectId,
    selectedNodeId,
    selectedConstraintId,
    solveReport,
    slmPreviews,
    updateNodePose,
    updateNodeFixed,
    updateNodeParam,
    updateNodeErrorSpec,
    updateSlmConfig,
    removeComponent,
    updateConstraintDistance,
    updateConstraintBendAngle,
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

  const selectedNode = project.nodes.find((n) => n.id === selectedNodeId) ?? null;
  const selectedConstraint = project.constraints.find((c) => c.id === selectedConstraintId) ?? null;

  return (
    <>
      <aside
      style={{
        width: "clamp(195px, 20vw, 260px)",
        flexShrink: 0,
        background: "#ffffff",
        borderLeft: "1px solid #cbd5e1",
        display: "flex",
        flexDirection: "column",
        overflowY: "auto",
      }}
    >
      <div
        style={{
          padding: "8px 12px",
          borderBottom: "1px solid #e2e8f0",
          fontSize: 11,
          fontWeight: 700,
          color: "#475569",
          letterSpacing: "0.04em",
          textTransform: "uppercase",
          background: "#f8fafc",
        }}
      >
        PropertyManager · 属性检查器
      </div>

      {selectedNode ? (
        <div style={{ padding: 10, display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <div style={{ fontSize: 14, fontWeight: 700, color: "#0f172a" }}>{selectedNode.id}</div>
              <div style={{ fontSize: 11, color: "#64748b" }}>
                {COMPONENT_REGISTRY[selectedNode.kind].label}
              </div>
            </div>
            {!isGeometryFrozen && (
              <button
                onClick={() => removeComponent(selectedNode.id)}
                style={{
                  padding: "4px 8px",
                  fontSize: 11,
                  borderRadius: 4,
                  border: "1px solid #fecaca",
                  background: "#fef2f2",
                  color: "#dc2626",
                  cursor: "pointer",
                }}
              >
                删除
              </button>
            )}
          </div>

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              padding: "5px 8px",
              borderRadius: 4,
              background: "#f8fafc",
              border: "1px solid #e2e8f0",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={selectedNode.fixed}
              disabled={isGeometryFrozen}
              onChange={(e) => updateNodeFixed(selectedNode.id, e.target.checked)}
            />
            <span>固定基准位姿 (Fixed Ground)</span>
          </label>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <span style={{ fontSize: 11, fontWeight: 600, color: "#475569" }}>
                台面位姿 (2D){" "}
                {isGeometryFrozen && (
                  <span style={{ color: "#b45309", fontSize: 10, fontWeight: 700 }}>· 名义孔位已锁定</span>
                )}
              </span>
              <button
                type="button"
                onClick={() => setShow3dPose(!show3dPose)}
                style={{
                  border: "none",
                  background: "transparent",
                  padding: 0,
                  fontSize: 10.5,
                  color: "#64748b",
                  cursor: "pointer",
                }}
              >
                {show3dPose ? "▾ 收起 3D" : `▸ 3D Z=${selectedNode.pose.z.toFixed(0)}`}
              </button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5 }}>
              {(["x", "y"] as const).map((axis) => (
                <label key={axis} style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                  <span style={{ fontSize: 10.5, color: "#64748b" }}>{axis.toUpperCase()}</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-${axis}`}
                    ariaLabel={`${selectedNode.id}-${axis}`}
                    disabled={selectedNode.fixed || isGeometryFrozen}
                    value={Number(selectedNode.pose[axis].toFixed(2))}
                    onCommit={(num) => updateNodePose(selectedNode.id, { [axis]: num })}
                    style={{
                      ...inputStyle,
                      background: selectedNode.fixed || isGeometryFrozen ? "#f1f5f9" : "#ffffff",
                    }}
                  />
                </label>
              ))}
              <label style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                <span style={{ fontSize: 10.5, color: "#64748b" }}>RZ (°)</span>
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
                    background: selectedNode.fixed || isGeometryFrozen ? "#f1f5f9" : "#ffffff",
                  }}
                />
              </label>
            </div>
            {show3dPose && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5, marginTop: 6 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                  <span style={{ fontSize: 10.5, color: "#64748b" }}>Z (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-z`}
                    ariaLabel={`${selectedNode.id}-z`}
                    disabled={selectedNode.fixed || isGeometryFrozen}
                    value={Number(selectedNode.pose.z.toFixed(2))}
                    onCommit={(num) => updateNodePose(selectedNode.id, { z: num })}
                    style={{
                      ...inputStyle,
                      background: selectedNode.fixed || isGeometryFrozen ? "#f1f5f9" : "#ffffff",
                    }}
                  />
                </label>
                {(["rx", "ry"] as const).map((rot) => (
                  <label key={rot} style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                    <span style={{ fontSize: 10.5, color: "#64748b" }}>{rot.toUpperCase()} (°)</span>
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
                        background: selectedNode.fixed || isGeometryFrozen ? "#f1f5f9" : "#ffffff",
                      }}
                    />
                  </label>
                ))}
              </div>
            )}
          </div>

          {selectedNode.kind === "slm" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6, padding: "6px 8px", borderRadius: 6, background: "#faf5ff", border: "1px solid #e9d5ff" }}>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 10.5 }}>
                  <span style={{ color: "#6b21a8", fontWeight: 600 }}>光路形态</span>
                  <select
                    aria-label={`${selectedNode.id}-geometry_mode`}
                    value={selectedNode.geometry_mode ?? "transmissive"}
                    onChange={(e) =>
                      updateSlmConfig(selectedNode.id, { geometry_mode: e.target.value as SLMGeometryMode })
                    }
                    style={{ padding: "3px 4px", borderRadius: 4, border: "1px solid #d8b4fe", fontSize: 11, background: "#ffffff" }}
                  >
                    <option value="transmissive">透射式</option>
                    <option value="reflective">反射式 LCoS</option>
                  </select>
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 10.5 }}>
                  <span style={{ color: "#6b21a8", fontWeight: 600 }}>调制模式</span>
                  <select
                    aria-label={`${selectedNode.id}-modulation_mode`}
                    value={selectedNode.modulation_mode ?? "phase"}
                    onChange={(e) =>
                      updateSlmConfig(selectedNode.id, { modulation_mode: e.target.value as SLMModulationMode })
                    }
                    style={{ padding: "3px 4px", borderRadius: 4, border: "1px solid #d8b4fe", fontSize: 11, background: "#ffffff" }}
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
                  padding: "5px 8px",
                  borderRadius: 4,
                  border: "none",
                  background: "#7c3aed",
                  color: "#ffffff",
                  fontWeight: 600,
                  fontSize: 11.5,
                  cursor: "pointer",
                }}
              >
                打开相位加载编辑器 ({(selectedNode.phase_layers ?? []).length} 层)
              </button>
            </div>
          )}

          {!isGeometryFrozen && <DesignAlignmentPanel key={`${projectId}:${selectedNode.id}`} node={selectedNode} />}

          <div>
            <div style={{ fontSize: 11, fontWeight: 600, color: "#475569", marginBottom: 4 }}>
              光学物理参数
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
                    <label key={fieldId} style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 11, color: "#64748b" }}>
                      <input
                        type="checkbox"
                        aria-label={fieldId}
                        checked={value === 1}
                        onChange={(e) => updateNodeParam(selectedNode.id, f.key, e.target.checked ? 1 : 0)}
                      />
                      {f.label}
                    </label>
                  );
                }
                return (
                  <label key={fieldId} style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <span style={{ fontSize: 11, color: "#64748b" }}>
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
                    {f.help && <small style={{ fontSize: 10, color: "#64748b", lineHeight: 1.4 }}>{f.help}</small>}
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
                <div style={{ marginTop: 6, padding: "5px 7px", borderRadius: 4, background: "#f0fdf4", border: "1px solid #bbf7d0", fontSize: 10.5, color: "#166534", lineHeight: 1.45 }}>
                  物理阵列: <strong>{resX} × {resY} px</strong>
                  <br />
                  有效像元: {effUm.toFixed(2)} μm ({wMm.toFixed(1)}×{hMm.toFixed(1)} mm)
                </div>
              );
            })()}
          </div>

          <div style={{ borderTop: "1px solid #e2e8f0", paddingTop: 6 }}>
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
                color: "#475569",
                cursor: "pointer",
              }}
            >
              <span>{showErrorModel ? "▾ 近似实际偏置与公差模型" : "▸ 近似实际偏置与公差模型"}</span>
              <span style={{ fontSize: 10, color: "#94a3b8" }}>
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
            <span style={{ fontSize: 11, fontWeight: 600, color: "#64748b", marginRight: 2 }}>端口:</span>
            {getNodePorts(selectedNode).map((p) => (
              <span
                key={p.name}
                style={{
                  padding: "1px 6px",
                  borderRadius: 4,
                  background: "#f1f5f9",
                  border: "1px solid #cbd5e1",
                  fontSize: 10.5,
                  color: "#334155",
                }}
              >
                .{p.name}
              </span>
            ))}
          </div>
        </div>
      ) : selectedConstraint ? (
        <div style={{ padding: 12, display: "flex", flexDirection: "column", gap: 12 }}>
          <div>
            <div style={{ fontSize: 13, fontWeight: 700, color: "#0f172a" }}>约束 {selectedConstraint.id}</div>
            <div style={{ fontSize: 12, color: "#475569", marginTop: 4 }}>
              {describeConstraint(selectedConstraint)}
            </div>
          </div>

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              padding: "6px 8px",
              borderRadius: 4,
              background: "#f8fafc",
              border: "1px solid #e2e8f0",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={selectedConstraint.enabled}
              onChange={() => toggleConstraintEnabled(selectedConstraint.id)}
            />
            <span>启用此约束 (取消勾选以抑制)</span>
          </label>

          {selectedConstraint.type === "axial_distance" && (
            <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span style={{ fontSize: 11, color: "#64748b" }}>目标轴向间距 (mm)</span>
              <NumericDraftInput
                key={`constraint-${selectedConstraint.id}-distance`}
                ariaLabel={`constraint-${selectedConstraint.id}-distance`}
                min={0.1}
                disallowZero
                value={selectedConstraint.distance_mm}
                onCommit={(v) => updateConstraintDistance(selectedConstraint.id, v)}
              />
            </label>
          )}

          {selectedConstraint.type === "mirror_reflection" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11.5, color: "#334155", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={selectedConstraint.bend_angle_deg !== null && selectedConstraint.bend_angle_deg !== undefined}
                  onChange={(e) =>
                    updateConstraintBendAngle(selectedConstraint.id, e.target.checked ? 90.0 : null)
                  }
                />
                <span>锁定折转角 (取消为自适应命中)</span>
              </label>
              {selectedConstraint.bend_angle_deg !== null && selectedConstraint.bend_angle_deg !== undefined && (
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span style={{ fontSize: 11, color: "#64748b" }}>折转角 (°)</span>
                  <NumericDraftInput
                    key={`constraint-${selectedConstraint.id}-bend`}
                    ariaLabel={`constraint-${selectedConstraint.id}-bend`}
                    min={0.5}
                    max={179.5}
                    step={5}
                    disallowZero
                    value={selectedConstraint.bend_angle_deg}
                    onCommit={(v) => updateConstraintBendAngle(selectedConstraint.id, v)}
                  />
                </label>
              )}
            </div>
          )}
          <button
            onClick={() => removeConstraint(selectedConstraint.id)}
            style={{
              padding: "6px 10px",
              borderRadius: 4,
              border: "1px solid #fecaca",
              background: "#fef2f2",
              color: "#dc2626",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            删除该约束
          </button>
        </div>
      ) : (
        <div style={{ padding: 14, fontSize: 12, color: "#64748b", lineHeight: 1.6 }}>
          <div style={{ fontWeight: 600, color: "#334155", marginBottom: 6 }}>未选中对象</div>
          <div>点击画布或左侧设计树中的光学元件、尺寸标注或约束条目，可在此编辑精密参数。</div>
          {solveReport && (
            <div
              style={{
                marginTop: 14,
                padding: 10,
                borderRadius: 6,
                background: "#f8fafc",
                border: "1px solid #e2e8f0",
                fontSize: 11,
                color: "#334155",
              }}
            >
              <div style={{ fontWeight: 600, marginBottom: 4 }}>当前装配体求解摘要</div>
              <div>状态: {solveReport.converged ? "已收敛" : "存在冲突"}</div>
              <div>最大残差: {solveReport.max_residual.toExponential(2)}</div>
              <div>
                剩余自由度: {solveReport.dof_remaining} / {solveReport.dof_total}
              </div>
              {solveReport.conflicting_constraints.length > 0 && (
                <div style={{ color: "#dc2626", marginTop: 4 }}>
                  冲突: {solveReport.conflicting_constraints.join("; ")}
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
