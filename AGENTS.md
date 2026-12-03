# AGENTS.md — OptiLab CAD & Differentiable Optical Digital Twin

## Overview
OptiLab combines a SolidWorks/Qucs-S-style 2D/3D optical bench CAD workbench with differentiable physics and collaborative Agent tooling:
- **Backend (`src/optilab/`)**: Python 3.14, SciPy (`SE(3)` geometric constraint solver), NumPy (Gaussian ABCD/`q`, Phase A augmented tolerance, camera sensor ADU simulation), PyTorch (Band-Limited ASM diffraction, STE SLM + Camera twin), FastAPI + WebSocket + MCP JSON-RPC.
- **Frontend (`frontend/`)**: React 19, TypeScript, Vite, Zustand, Canvas2D + SVG 2D top-down schematic editor (`Schematic2DCanvas`), Three.js / React-Three-Fiber 3D preview (`OpticalBenchCanvas`).

---

## Environment & Commands

- **Python virtualenv**: `.venv/` (managed by `uv`, Python 3.14).
- **NixOS NVIDIA / OpenGL env**: `.envrc` adds `/run/opengl-driver/lib` to `LD_LIBRARY_PATH`. `default_torch_device("auto")` follows `torch.cuda.is_available()`; use CPU for a reproducible baseline or if CUDA initialization fails. See [handoff](docs/HANDOFF.md) for the verified environment.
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
npx vite --host 127.0.0.1 --port 5173
```

---

## Repository Map

- `src/optilab/core/se3.py`: `so3_exp`/`so3_log`, `se3_exp`/`se3_log`, `Pose6D` ($R = R_z R_y R_x$, mm & rad).
- `src/optilab/cad/constraints.py`: `OpticalPort`, `InstrumentNode`, `make_laser_source` (incl. `power_mw=10.0` & polarization angle/phase), `make_thin_lens`, `make_collimator`, `make_collector`, `make_polarization_optic`, `make_polarizer`, `make_half_wave_plate`, `make_quarter_wave_plate`, `make_mirror` (incl. `s`/`p` reflectance & phase), `make_slm` (`transmissive`/`reflective`, optional polarization-selective modulation axis), `make_camera`, `make_aperture` (`circular`/`rectangular`), `make_beamsplitter`, `TablePlaneConstraint`, `CoaxialConstraint`, `AxialDistanceConstraint`, `MirrorReflectionConstraint`, `OpticalBenchAssembly.solve_constraints()`, and multi-branch DAG `trace_optical_axis()` (with optional `EscapedRay` collection).
- `src/optilab/cad/alignment.py`: Display-only escaped DAG ray projection (`display_escaped_rays`) and branch-aware, constraint-guarded design-stage target alignment (`plan_alignment`).
- `src/optilab/sim/gaussian.py`: Dual-plane astigmatic Gaussian `q` / ABCD propagation & stage `power_mw` tracking (`propagate_gaussian_workbench`).
- `src/optilab/sim/tolerance.py`: Phase A misaligned augmented ABCD ray/Gaussian propagation, 1σ Tornado sensitivity ranking, Monte Carlo spot diagram, and 3σ jitter envelope (`analyze_workbench_tolerance`).
- `src/optilab/sim/polarization.py`: Coherent Jones vectors/matrices (`source_jones`, `element_jones`, `mirror_jones`, `transverse_basis`, `local_axis_angle_deg`) and detector-integrated Stokes parameters (`stokes_from_field`, `stokes_from_moments`).
- `src/optilab/sim/camera_sim.py`: `simulate_camera_capture` converts optical power to photoelectrons and ADU using exposure, QE, OD, gain and sensor noise (plus detector-integrated `stokes` in diffraction mode). Exact Gaussian pixel integration; sampled diffraction irradiance. `measured_power_mw` is a simulated ADU-derived estimate, not an external camera measurement.
- `src/optilab/sim/diffraction.py`: PyTorch differentiable BL-ASM (`angular_spectrum_propagate`, `FreeSpaceBLASMOp`, `ThinLensOp`, `ApertureOp`, `CustomWavefrontOp`), `pilot_frft_2d`, `synthesize_phase_layers_torch`, 15-mode OSA/ANSI Zernike aberrations, and `compute_autograd_jacobian`.
- `src/optilab/devices/`: `contracts.py` (`SLMHardwareAdapter`, `CameraHardwareAdapter`, `CameraSLMCalibration` `setup.npz` interop, 8-bit `.bmp` codec, `SaturationError`), `adapters.py` (`InMemoryMock*`, `Slmsuite*`, `Callable*`, dynamic `"module:factory"` driver registry), `selftest.py` (executable hardware contract verifier `run_hardware_selftest` / `selftest_from_specs`), `slm.py` (`SLMDevice`, `synthesize_slm_pattern`, PNG/BMP export, `make_phase_layer`), `bridge.py` (`HardwareBridgeManager` supporting `twin_sim`, `virtual_rig`, `local_driver`, `external_stream`), & `worker.py` (`HardwareStreamWorker` synchronized cross-process HTTP worker).
- `src/optilab/twin/`: `bench_twin.py` (`compile_bench_wavefront` -> `CompiledBenchWavefront` supporting `bl_asm` & `scaled_frft`, `SLMHardwareModel` with STE quantization/crosstalk/fill-factor/zero-order leakage, `CameraSensorModel`, `build_target_intensity_tensor`, `optimize_slm_to_target`, `infer_alignment_errors_from_camera`) & `triage.py` (`analyze_alignment_triage` 4-tier physical alignment triage & SLM Nyquist blaze budget).
- `src/optilab/api/`: `session.py` (`SharedProjectSession` — single source of truth, `OPTILAB_DATA_DIR` isolation, Lightroom-style `design`/`align`/`live` freeze rules, 60-step Undo/Redo, revision history ring buffer, `.optilab_projects/` persistence), `facility.py` (compact stage-aware `build_session_digest`, `compute_project_diff`, atomic `apply_ir_ops_to_draft` Bench Transaction IR, `RevisionConflictError`), `agent_docs.py` (embedded topic contracts & `/JOIN.md` renderer), and `server.py` (FastAPI REST incl. `/session/digest`, `/session/diff`, `/session/apply`, `/hardware/selftest`, `/JOIN.md`, `/api/v1/docs/{topic}`, optional single-port static UI serving, `WS /api/v1/session/ws`, and `POST /api/v1/mcp`).
- `src/optilab/agent_cli.py`: Harness-agnostic `optilab` CLI (`up`/`down`/`doctor`, `doc`, `digest`, `diff`, `show`, `apply --dry-run`, `sim`, `triage`, `eval`, `escalate`, `hw selftest`/`worker`) with semantic exit codes (`0/1/2/3/4/5`).
- `src/optilab/evals.py`: Pluggable read-only evaluator toolbox (`EvalContext`, built-in checks, `selftest` -> `register` ratchet).
- `docs/JOIN.md`: Concise one-prompt onboarding & deployment contract for external coding harnesses (Linux/macOS/Windows, simulation & live hardware; also served at `GET /JOIN.md`).
- `pages/`: Static project portal & quickstart site (deployable via GitLab Pages `.gitlab-ci.yml` / GitHub Pages).
- `frontend/src/domain/`: `types.ts`, `registry.ts` (`COMPONENT_REGISTRY`), `commands.ts`.
- `frontend/src/store/useOpticalBenchStore.ts`: Zustand store synced with `SharedProjectSession` via REST + WebSocket.
- `frontend/src/components/`: `WorkflowLeftDock.tsx` (stage-aware component palette/tree, alignment triage cards, live rig/calibration/synthesis panel), `Schematic2DCanvas.tsx` (primary 2D editor with escaped-ray tails), `OpticalBenchCanvas.tsx` (light-theme 3D preview), `PropertyManager.tsx` (`NumericDraftInput`, `DesignAlignmentPanel.tsx` + SLM/error drawers), `SLMPhaseModal.tsx` (PhaseLayer stack editor & 1:1 PNG export), `AnalysisDrawer.tsx` (`w(z)` hover/extrema, port table with `power_mw`, BOM, Tornado+Spot tolerance, Camera ADU imaging with `measured_power_mw` & 1x/2x/4x magnifier).
- `docs/`: [Architecture](docs/ARCHITECTURE_AND_TECH_STACK.md), [handoff runbook](docs/HANDOFF.md), and [Windows/Linux hardware abstraction guide](docs/HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md).

---

## Architectural Invariants

1. **Nominal CAD vs. Error Layer Separation & Stage Freeze**: Never write mechanical alignment tolerances or deterministic offsets (`error_spec`) into `node.pose`. `Pose6D` + `constraints` represent the ideal nominal geometry solved by `OpticalBenchAssembly`; `error_spec` is applied strictly as an orthogonal perturbation layer in `tolerance.py`, `camera_sim.py`, `triage.py`, and `bench_twin.py`. Outside `workflow_stage === "design"` (i.e. in `align` and `live`), nominal `pose` and `constraints` are frozen by `SharedProjectSession`.
2. **Server-Authoritative Shared Session**: UI and MCP agents share one `SharedProjectSession`. Project edits validate parameters, re-solve in `design`, recompute analyses and persist to `.optilab_projects/`. REST and MCP mutation handlers broadcast JSON `session_snapshot` messages over `/api/v1/session/ws`. Hardware status, frame caches and human escalation are session state, not persisted project fields.
3. **Safe Numeric Editing (`NumericDraftInput`)**: Do not trigger `PATCH` on intermediate keystrokes (e.g. `""` or `"-"`). Commit on `Enter` / `onBlur` after finite + non-zero + bounds checks, and do not follow `PATCH` with an unawaited `PUT` (`solveAndSimulate`) to avoid stale-state overwrite races.
4. **2D Port Picking**: Physically inline optics (`lens`/`collimator`/`collector`/`slm`/`polarizer`/`half_wave_plate`/`quarter_wave_plate`) `.in` and `.out` ports coincide at local `(0,0,0)`. In `connect_coaxial` (`W`) and `dimension` (`D`) modes, `Schematic2DCanvas` offsets clickable handles `22 px` along their world directions in a top-most SVG overlay so ports remain independently selectable.
5. **Known Boundaries / Future Work**:
   - Tier-3 diffraction (`CompiledBenchWavefront`) propagates 2-component coherent Jones fields across `polarizer`, `half_wave_plate`, `quarter_wave_plate`, `mirror` (`s`/`p`), polarization-selective `slm`, and multi-branch `beamsplitter` interferometers (recombining in the common physical detector transverse basis and reporting integrated `stokes`), while preserving the fast scalar path when polarization parameters are at defaults. Polarizing beamsplitters (`PBS`), partial coherence, and wavelength-dispersive coatings remain future work; Gaussian and tolerance engines remain scalar.
   - `collimator` (`COLL`, default `f = 18 mm`) and `collector` (`COLLECT`, default `f = 50 mm`) share the thin-lens optical model across all three engines.
   - `SLM` supports `transmissive`/`reflective` geometry modes, `phase`/`amplitude` modulation modes (with `SLMHardwareModel` supporting `"complex"` internally; REST/UI currently expose `"phase"` and `"amplitude"`), and optional single-axis `polarization_selective` modulation.
   - Live physical hardware connects either in-process via `local_driver` (`SLMHardwareAdapter` / `CameraHardwareAdapter`, supporting `slmsuite`, `Callable*` DLL wrappers, or `"module:factory"` plugins) or out-of-process via the HTTP `external_stream` bridge (`HardwareStreamWorker`); see [Hardware Abstraction & Windows Guide](docs/HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md).
   - Under `ydotool 1.0.4` on Niri Wayland, avoid `mousemove -a` (slams via `(0,0)` and triggers Niri Overview hot-corner); use bounded relative `mousemove -- dx dy`.
