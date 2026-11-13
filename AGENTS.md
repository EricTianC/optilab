# AGENTS.md — OptiLab CAD & Differentiable Optical Digital Twin

## Overview
OptiLab combines a SolidWorks/Qucs-S-style 2D/3D optical bench CAD workbench with differentiable physics and collaborative Agent tooling:
- **Backend (`src/optilab/`)**: Python 3.14, SciPy (`SE(3)` geometric constraint solver), NumPy (Gaussian ABCD/`q`, Phase A augmented tolerance, camera sensor ADU simulation), PyTorch (Band-Limited ASM diffraction, STE SLM + Camera twin), FastAPI + WebSocket + MCP JSON-RPC.
- **Frontend (`frontend/`)**: React 19, TypeScript, Vite, Zustand, Canvas2D + SVG 2D top-down schematic editor (`Schematic2DCanvas`), Three.js / React-Three-Fiber 3D preview (`OpticalBenchCanvas`).

---

## Environment & Commands

- **Python virtualenv**: `.venv/` (managed by `uv`, Python 3.14).
- **NixOS NVIDIA / OpenGL env**: `.envrc` sets `export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"`. Note: GPU0 on this workstation is `sm_50` (GeForce 940MX), while installed `torch==2.15.0+cu132` targets `sm_75+`, so PyTorch optical tensors default to `device="cpu"`.
- **Wayland desktop tools**: `flake.nix` provides `grim`, `ydotool`/`ydotoold`, `wtype`, `wl-clipboard` (socket `.agent_works/ydotool.sock`).

```bash
# Backend tests (from repo root)
.venv/bin/pytest -v

# CLI end-to-end demo
.venv/bin/optilab-demo

# Start FastAPI backend (REST + WebSocket + MCP)
LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH" .venv/bin/uvicorn optilab.api.server:app --host 127.0.0.1 --port 8000

# Frontend typecheck, build, and dev server
cd frontend
npx tsc --noEmit && npm run build
npx vite --host 0.0.0.0 --port 5173
```

---

## Repository Map

- `src/optilab/core/se3.py`: `so3_exp`/`so3_log`, `se3_exp`/`se3_log`, `Pose6D` ($R = R_z R_y R_x$, mm & rad).
- `src/optilab/cad/constraints.py`: `OpticalPort`, `InstrumentNode`, `TablePlaneConstraint`, `CoaxialConstraint`, `AxialDistanceConstraint`, `MirrorReflectionConstraint`, `OpticalBenchAssembly.solve_constraints()`, `trace_optical_axis()`.
- `src/optilab/sim/gaussian.py`: Dual-plane astigmatic Gaussian `q` / ABCD propagation (`propagate_gaussian_workbench`).
- `src/optilab/sim/tolerance.py`: Phase A misaligned augmented ABCD ray/Gaussian propagation, 1σ Tornado sensitivity ranking, Monte Carlo spot diagram, and 3σ jitter envelope (`analyze_workbench_tolerance`).
- `src/optilab/sim/camera_sim.py`: Physical camera sensor capture (`simulate_camera_capture` — pixel footprint quadrature, shot/readout noise, ADC bit-depth clipping, D4σ/centroid measurement bias).
- `src/optilab/sim/diffraction.py`: PyTorch differentiable BL-ASM (`angular_spectrum_propagate`), thin lens, 15-mode OSA/ANSI Zernike aberrations.
- `src/optilab/twin/`: `error_model.py` (autograd Jacobian + Monte Carlo) & `slm_camera.py` (8-bit STE SLM + Camera wavefront compensation & phase-diversity calibration).
- `src/optilab/api/session.py`: `SharedProjectSession` (single source of truth, parameter bounds validation, 60-step Undo/Redo, `.optilab_projects/` disk persistence).
- `src/optilab/api/server.py`: FastAPI REST, `WS /api/v1/session/ws` live broadcast, and `POST /api/v1/mcp` JSON-RPC 2.0 endpoint.
- `frontend/src/domain/`: `types.ts`, `registry.ts` (`COMPONENT_REGISTRY`), `commands.ts`.
- `frontend/src/store/useOpticalBenchStore.ts`: Zustand store synced with `SharedProjectSession` via REST + WebSocket.
- `frontend/src/components/`: `Schematic2DCanvas.tsx` (primary 2D editor), `OpticalBenchCanvas.tsx` (light-theme 3D preview), `PropertyManager.tsx` (`NumericDraftInput` + collapsible 3D/error drawers), `AnalysisDrawer.tsx` (`w(z)` hover/extrema, port table, BOM, Tornado+Spot tolerance, Camera ADU imaging).

---

## Architectural Invariants

1. **Nominal CAD vs. Error Layer Separation**: Never write mechanical alignment tolerances or deterministic offsets (`error_spec`) into `node.pose`. `Pose6D` + `constraints` represent the ideal nominal geometry solved by `OpticalBenchAssembly`; `error_spec` is applied strictly as an orthogonal perturbation layer in `tolerance.py` and `camera_sim.py`.
2. **Server-Authoritative Shared Session**: Interactive UI actions and external Agents (REST `/api/v1/session/...` or MCP `/api/v1/mcp`) mutate the same `SharedProjectSession`. Every mutation validates parameters against `COMPONENT_REGISTRY`, re-solves constraints, recomputes Gaussian/tolerance/camera previews, persists to `.optilab_projects/`, and broadcasts a `session_snapshot` over `WS /api/v1/session/ws`.
3. **Safe Numeric Editing (`NumericDraftInput`)**: Do not trigger `PATCH` on intermediate keystrokes (e.g. `""` or `"-"`). Commit on `Enter` / `onBlur` after finite + non-zero + bounds checks, and do not follow `PATCH` with an unawaited `PUT` (`solveAndSimulate`) to avoid stale-state overwrite races.
4. **2D Port Picking**: Physically `lens`/`slm` `.in` and `.out` ports coincide at local `(0,0,0)`. In `connect_coaxial` (`W`) and `dimension` (`D`) modes, `Schematic2DCanvas` offsets clickable handles `22 px` along their world directions in a top-most SVG overlay so ports remain independently selectable.
5. **Known Boundaries / Future Work**:
   - Optical topology currently traces a single linear/folded chief-ray chain (branching splitters `BS`/`PBS` not yet modeled).
   - `SLM` currently models transmissive phase-only modulation (`geometry_mode` reflective & `modulation_mode` amplitude split not yet implemented); `/api/v1/twin/optimize-slm` uses a standalone optical bench rather than compiling the active CAD graph.
   - Under `ydotool 1.0.4` on Niri Wayland, avoid `mousemove -a` (slams via `(0,0)` and triggers Niri Overview hot-corner); use bounded relative `mousemove -- dx dy`.
