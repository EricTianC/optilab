import React, { useEffect, useRef, useState } from "react";
import { AnalysisDrawer } from "./components/AnalysisDrawer";
import { IconFolder, IconMoon, IconPlus, IconRedo, IconSun, IconUndo } from "./components/Icons";
import { ModalDialog } from "./components/ModalDialog";
import { OpticalBenchCanvas } from "./components/OpticalBenchCanvas";
import { PropertyManager } from "./components/PropertyManager";
import { Schematic2DCanvas } from "./components/Schematic2DCanvas";
import { WorkflowLeftDock } from "./components/WorkflowLeftDock";
import type { ProjectTemplateId, WorkflowStage } from "./domain/types";
import { useTheme } from "./hooks/useTheme";
import { useOpticalBenchStore } from "./store/useOpticalBenchStore";

export default function App() {
  const {
    projectId,
    workflowStage,
    project,
    savedProjects,
    revision,
    undoCount,
    redoCount,
    wsConnected,
    viewMode,
    humanEscalation,
    isSolving,
    errorMsg,
    selectedNodeIds,
    selectedConstraintId,
    snapToGrid,
    connectSessionWs,
    setTool,
    setViewMode,
    setWorkflowStage,
    clearHumanEscalation,
    undo,
    redo,
    selectNodes,
    removeComponents,
    removeConstraint,
    nudgeSelectedNodes,
    createNewProject,
    renameProject,
    openSavedProject,
    duplicateProject,
    deleteSavedProject,
    importProjectJson,
    solveAndSimulate,
  } = useOpticalBenchStore();

  const { toggleTheme } = useTheme();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [editingName, setEditingName] = useState(false);
  const [nameDraft, setNameDraft] = useState(project.name);
  const [showNewModal, setShowNewModal] = useState(false);
  const [showProjectsModal, setShowProjectsModal] = useState(false);
  const [newProjName, setNewProjName] = useState("新建光路 1");
  const [newProjTemplate, setNewProjTemplate] = useState<ProjectTemplateId>("empty");
  const [newProjPitch, setNewProjPitch] = useState<number>(25.0);

  // Resizable side docks
  const [leftWidth, setLeftWidth] = useState(236);
  const [rightWidth, setRightWidth] = useState(244);
  const [draggingSplit, setDraggingSplit] = useState<"left" | "right" | null>(null);

  useEffect(() => {
    if (!editingName) setNameDraft(project.name);
  }, [project.name, editingName]);

  useEffect(() => {
    connectSessionWs();
  }, [connectSessionWs]);

  useEffect(() => {
    if (!draggingSplit) return;
    const onMove = (e: PointerEvent) => {
      if (draggingSplit === "left") {
        setLeftWidth(Math.min(340, Math.max(190, e.clientX)));
      } else {
        setRightWidth(Math.min(340, Math.max(190, window.innerWidth - e.clientX)));
      }
    };
    const onUp = () => setDraggingSplit(null);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingSplit]);

  // Desktop CAD keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "SELECT" ||
          target.tagName === "TEXTAREA" ||
          target.closest("[popover]:popover-open, dialog[open]"))
      ) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a" && workflowStage === "design") {
        e.preventDefault();
        selectNodes(project.nodes.map((n) => n.id));
      } else if ((e.key === "Delete" || e.key === "Backspace") && workflowStage === "design") {
        if (selectedNodeIds.length > 0) {
          e.preventDefault();
          removeComponents(selectedNodeIds);
        } else if (selectedConstraintId) {
          e.preventDefault();
          removeConstraint(selectedConstraintId);
        }
      } else if (
        (e.key === "ArrowUp" || e.key === "ArrowDown" || e.key === "ArrowLeft" || e.key === "ArrowRight") &&
        workflowStage === "design" &&
        selectedNodeIds.length > 0
      ) {
        e.preventDefault();
        const step = e.shiftKey ? 1 : snapToGrid ? project.bench.gridPitchMm : 5;
        const dx = e.key === "ArrowRight" ? step : e.key === "ArrowLeft" ? -step : 0;
        const dy = e.key === "ArrowUp" ? step : e.key === "ArrowDown" ? -step : 0;
        nudgeSelectedNodes(dx, dy);
      } else if (e.key.toLowerCase() === "v") {
        setTool("select");
      } else if (e.key.toLowerCase() === "w" && workflowStage === "design") {
        setTool("connect_coaxial");
      } else if (e.key.toLowerCase() === "d" && workflowStage === "design") {
        setTool("dimension");
      } else if (e.key.toLowerCase() === "m" && workflowStage === "design") {
        setTool("reflect");
      } else if (e.key === "Escape") {
        setTool("select");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    undo,
    redo,
    setTool,
    workflowStage,
    selectNodes,
    project.nodes,
    project.bench.gridPitchMm,
    selectedNodeIds,
    selectedConstraintId,
    snapToGrid,
    removeComponents,
    removeConstraint,
    nudgeSelectedNodes,
  ]);

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(project, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${project.name || "optilab-project"}.optilab.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", width: "100vw", height: "100vh", background: "var(--canvas-bg)" }}>
      {/* Top 42px Precision Command Bar */}
      <header className="topbar">
        {/* Left: Brand, Session Pill, Project & History */}
        <div className="topbar-group">
          <span
            style={{
              fontWeight: 700,
              fontSize: 13,
              letterSpacing: "-0.02em",
              color: "var(--text)",
              paddingRight: 2,
            }}
          >
            OptiLab
          </span>
          <span
            className="pm-badge tabular"
            style={{
              gap: 4,
              background: wsConnected ? "var(--ok-soft)" : "var(--danger-soft)",
              color: wsConnected ? "var(--ok)" : "var(--danger)",
              borderColor: wsConnected ? "var(--ok-border)" : "var(--danger-border)",
            }}
          >
            <span
              aria-hidden="true"
              style={{
                width: 5,
                height: 5,
                borderRadius: "50%",
                background: "currentColor",
              }}
            />
            #{revision}
          </span>

          {editingName ? (
            <input
              autoFocus
              aria-label="项目名称"
              className="optilab-input"
              value={nameDraft}
              onChange={(e) => setNameDraft(e.target.value)}
              onBlur={() => {
                setEditingName(false);
                if (nameDraft.trim() && nameDraft.trim() !== project.name) {
                  renameProject(nameDraft.trim());
                } else {
                  setNameDraft(project.name);
                }
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.currentTarget as HTMLInputElement).blur();
                if (e.key === "Escape") {
                  setNameDraft(project.name);
                  setEditingName(false);
                }
              }}
              style={{ width: 164, height: 26, fontWeight: 600 }}
            />
          ) : (
            <button
              type="button"
              className="ui-btn"
              onClick={() => {
                setNameDraft(project.name);
                setEditingName(true);
              }}
              style={{
                maxWidth: 180,
                background: "var(--surface-subtle)",
                fontWeight: 600,
                overflow: "hidden",
                textOverflow: "ellipsis",
              }}
            >
              <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{project.name}</span>
            </button>
          )}

          <button
            type="button"
            className="icon-btn"
            aria-label="新建工程"
            onClick={() => {
              setNewProjName(`光路工程 ${savedProjects.length + 1}`);
              setShowNewModal(true);
            }}
          >
            <IconPlus />
          </button>
          <button
            type="button"
            className="ui-btn tabular"
            onClick={() => setShowProjectsModal(true)}
          >
            <IconFolder size={13} />
            <span>{savedProjects.length || 1}</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              void file.text().then(importProjectJson);
              e.target.value = "";
            }}
          />

          <span className="topbar-divider" aria-hidden="true" />
          <button
            type="button"
            className="icon-btn"
            aria-label={`撤销 (${undoCount})`}
            disabled={undoCount === 0}
            onClick={undo}
          >
            <IconUndo />
          </button>
          <button
            type="button"
            className="icon-btn"
            aria-label={`重做 (${redoCount})`}
            disabled={redoCount === 0}
            onClick={redo}
          >
            <IconRedo />
          </button>
        </div>

        {/* Center: Lightroom 3-Stage Segmented Control */}
        <div role="tablist" aria-label="实验工作流阶段" className="segmented segmented-stage">
          {(
            [
              ["design", "1. 设计"],
              ["align", "2. 分诊"],
              ["live", "3. 联调"],
            ] as const
          ).map(([stage, label]) => {
            const active = workflowStage === stage;
            return (
              <button
                key={stage}
                type="button"
                role="tab"
                aria-selected={active}
                data-active={active}
                className="segmented-item"
                onClick={() => void setWorkflowStage(stage as WorkflowStage)}
              >
                {label}
              </button>
            );
          })}
        </div>

        {/* Right: View Mode, Theme Toggle, Solve */}
        <div className="topbar-group">
          <div className="segmented" role="group" aria-label="视图模式">
            {(
              [
                ["2d", "2D"],
                ["split", "双视"],
                ["3d", "3D"],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                data-active={viewMode === mode}
                className="segmented-item"
                onClick={() => setViewMode(mode)}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="icon-btn"
            onClick={toggleTheme}
            style={{ border: "1px solid var(--border)" }}
          >
            <span className="theme-toggle-light-icon">
              <IconSun />
              <span className="sr-only">切换到浅灰图纸主题</span>
            </span>
            <span className="theme-toggle-dark-icon">
              <IconMoon />
              <span className="sr-only">切换到光学暗室主题</span>
            </span>
          </button>

          {workflowStage === "design" && (
            <button
              type="button"
              className="ui-btn-primary"
              onClick={() => void solveAndSimulate()}
              disabled={isSolving}
            >
              {isSolving ? "求解中…" : "求解"}
            </button>
          )}
        </div>
      </header>

      {errorMsg && (
        <div
          role="alert"
          style={{
            padding: "5px 12px",
            background: "var(--danger-soft)",
            borderBottom: "1px solid var(--danger-border)",
            color: "var(--danger)",
            fontSize: 11.5,
          }}
        >
          {errorMsg}
        </div>
      )}

      {humanEscalation && (
        <div
          role="alert"
          style={{
            padding: "6px 12px",
            background: humanEscalation.severity === "critical" ? "var(--danger-soft)" : "var(--warn-soft)",
            borderBottom: `1px solid ${humanEscalation.severity === "critical" ? "var(--danger-border)" : "var(--warn-border)"}`,
            color: humanEscalation.severity === "critical" ? "var(--danger)" : "var(--warn)",
            fontSize: 11.5,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <strong>⚠ {humanEscalation.title}</strong>
            {humanEscalation.knob_instruction && (
              <code
                style={{
                  padding: "1px 6px",
                  borderRadius: 4,
                  background: "var(--surface)",
                  border: "1px solid currentColor",
                  fontWeight: 700,
                }}
              >
                {humanEscalation.knob_instruction}
              </code>
            )}
            <span>{humanEscalation.reason}</span>
          </div>
          <button
            type="button"
            className="ui-btn-danger"
            onClick={() => void clearHumanEscalation()}
          >
            已完成调整
          </button>
        </div>
      )}

      {/* Middle 3-Column Area with draggable splitters */}
      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        <WorkflowLeftDock width={leftWidth} />
        <div
          className="splitter-v"
          data-dragging={draggingSplit === "left"}
          onPointerDown={(e) => {
            e.preventDefault();
            setDraggingSplit("left");
          }}
        />

        {/* Center Main Viewport (2D Schematic / 3D Assembly / Split View) */}
        <main style={{ flex: 1, minWidth: 200, display: "flex", minHeight: 0 }}>
          {(viewMode === "2d" || viewMode === "split") && (
            <div
              style={{
                flex: 1,
                minWidth: 0,
                height: "100%",
                borderRight: viewMode === "split" ? "1px solid var(--border)" : "none",
              }}
            >
              <Schematic2DCanvas />
            </div>
          )}
          {(viewMode === "3d" || viewMode === "split") && (
            <div style={{ flex: 1, minWidth: 0, height: "100%" }}>
              <OpticalBenchCanvas />
            </div>
          )}
        </main>

        <div
          className="splitter-v"
          data-dragging={draggingSplit === "right"}
          onPointerDown={(e) => {
            e.preventDefault();
            setDraggingSplit("right");
          }}
        />
        <PropertyManager width={rightWidth} />
      </div>

      {/* Bottom Collapsible & Resizable Analysis Drawer */}
      <AnalysisDrawer />

      {/* Native <dialog> — New Project */}
      <ModalDialog
        open={showNewModal}
        title="新建光路工程"
        width={380}
        onClose={() => setShowNewModal(false)}
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            const clean = newProjName.trim();
            if (!clean) return;
            createNewProject(clean, newProjTemplate, newProjPitch);
            setShowNewModal(false);
          }}
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
        >
          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5 }}>
            <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>工程名称</span>
            <input
              autoFocus
              aria-label="新建工程名称"
              className="optilab-input"
              type="text"
              value={newProjName}
              onChange={(e) => setNewProjName(e.target.value)}
            />
          </label>

          <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 11.5 }}>
            <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>起始模板</span>
            {(
              [
                ["empty", "空白光学平台"],
                ["laser_lens_camera", "激光-透镜-相机聚焦"],
                ["4f_folded", "4f 折转成像"],
              ] as const
            ).map(([tpl, label]) => (
              <label
                key={tpl}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  padding: "6px 8px",
                  borderRadius: 5,
                  border: `1px solid ${newProjTemplate === tpl ? "var(--accent-border)" : "var(--border)"}`,
                  background: newProjTemplate === tpl ? "var(--accent-soft)" : "var(--surface-subtle)",
                  color: "var(--text)",
                  cursor: "pointer",
                }}
              >
                <input
                  type="radio"
                  name="proj_tpl"
                  checked={newProjTemplate === tpl}
                  onChange={() => setNewProjTemplate(tpl)}
                />
                <span>{label}</span>
              </label>
            ))}
          </div>

          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5 }}>
            <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>平台螺孔规范</span>
            <select
              className="optilab-select"
              value={newProjPitch}
              onChange={(e) => setNewProjPitch(Number(e.target.value))}
            >
              <option value={25}>公制 M6 (25.0 mm)</option>
              <option value={25.4}>英制 1/4-20 (25.4 mm)</option>
            </select>
          </label>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 6, marginTop: 4 }}>
            <button type="button" className="ui-btn" onClick={() => setShowNewModal(false)}>
              取消
            </button>
            <button type="submit" className="ui-btn-primary">
              创建工程
            </button>
          </div>
        </form>
      </ModalDialog>

      {/* Native <dialog> — Saved Projects Library */}
      <ModalDialog
        open={showProjectsModal}
        title="光路工程库"
        width={520}
        onClose={() => setShowProjectsModal(false)}
        headerActions={
          <>
            <button type="button" className="ui-btn" onClick={() => duplicateProject()}>
              另存副本
            </button>
            <button type="button" className="ui-btn" onClick={handleExportJson}>
              导出
            </button>
            <button type="button" className="ui-btn" onClick={() => fileInputRef.current?.click()}>
              导入
            </button>
          </>
        }
      >
        <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 360 }}>
          {savedProjects.map((item) => {
            const isCur = item.project_id === projectId;
            return (
              <div
                key={item.project_id}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "8px 10px",
                  borderRadius: 6,
                  border: `1px solid ${isCur ? "var(--accent-border)" : "var(--border)"}`,
                  background: isCur ? "var(--accent-soft)" : "var(--surface-subtle)",
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--text)", display: "flex", alignItems: "center", gap: 6 }}>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {item.name}
                    </span>
                    {isCur && <span className="pm-badge" style={{ color: "var(--accent-text)", borderColor: "var(--accent-border)" }}>当前</span>}
                  </div>
                  <div className="tabular" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                    {item.project_id} · {item.node_count} 元件 · {item.constraint_count} 约束
                  </div>
                </div>
                {!isCur && (
                  <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                    <button
                      type="button"
                      className="ui-btn"
                      data-active="true"
                      onClick={() => {
                        openSavedProject(item.project_id);
                        setShowProjectsModal(false);
                      }}
                    >
                      打开
                    </button>
                    <button
                      type="button"
                      className="ui-btn-danger"
                      onClick={() => deleteSavedProject(item.project_id)}
                    >
                      删除
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </ModalDialog>
    </div>
  );
}
