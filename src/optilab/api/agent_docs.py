"""Embedded harness-agnostic contract docs served via `optilab doc <topic>` and HTTP `/JOIN.md`."""

from __future__ import annotations

from pathlib import Path


DOC_TOPICS: tuple[str, ...] = ("index", "design", "align", "hardware", "ir", "eval", "exit-codes")


def _repo_join_md_path() -> Path | None:
    # Resolve repo docs/JOIN.md if running from an editable checkout
    here = Path(__file__).resolve()
    for parent in (here.parents[3], here.parents[2], Path.cwd()):
        for rel in ("docs/JOIN.md", "AGENT.md"):
            cand = parent / rel
            if cand.is_file():
                return cand
    return None


_TOPIC_DOCS: dict[str, str] = {
    "index": """# OptiLab Facility Contract — Index

OptiLab is a zero-LLM deterministic optical bench CAD, differentiable physics digital twin,
and live SLM/Camera closed-loop facility. The Web UI is the shared live viewport for humans;
the CLI (`optilab`) and HTTP API (`/api/v1/*`) are the canonical programmatic surfaces.

## Progressive Topic Docs
Load only the topic you need:
- `optilab doc design`     — Nominal CAD, SE(3) solver, SVD DoF, and atomic Bench Transaction IR
- `optilab doc align`      — Frozen geometry, orthogonal `error_spec`, 4-tier physical triage, human escalation
- `optilab doc hardware`   — Linux/Windows real hardware (`local_driver` vs `external_stream`), `hw selftest`, worker
- `optilab doc ir`         — Exact `optilab apply` transaction op grammar and examples
- `optilab doc eval`       — Read-only pluggable evaluator toolbox (`C_toolbox`), selftest & register ratchet
- `optilab doc exit-codes` — Semantic CLI exit codes and HTTP error codes

## Five Non-Negotiable Facility Invariants
1. **Units**: Lengths/positions in `mm`, angles in `rad` inside `pose` (`rx, ry, rz`) and `deg` in polarization/bend params,
   wavelength in `nm`, pixel pitch in `um`, laser power in `mW`, mechanical tilt error in `mrad`.
2. **Stage Freeze (`design` -> `align` -> `live`)**: Nominal `node.pose`, `node.fixed`, and `constraints` are mutable ONLY
   in `design`. In `align` and `live`, nominal geometry is frozen (HTTP 400 / exit 2); only `error_spec`, physical params,
   SLM phase layers, and hardware controls may change.
3. **Nominal ⊥ Perturbation**: Never encode mechanical misalignment into `node.pose`; put it in `node.error_spec`.
4. **Physical Radiometric Integrity**: Never run closed-loop optimization on saturated frames (`SaturationError`, exit 3)
   or unsynced external frames (`is_synced_to_slm=false`). Keep `auto_exposure=False` on real cameras and match dark-frame
   exposure/gain.
5. **Optimistic Concurrency**: Humans share the live session in the browser. Read `optilab digest`, pass `--expected-revision`
   on writes when co-editing, and inspect human edits with `optilab diff --since <rev>` on exit code 5.
""",
    "design": """# OptiLab Contract — Design Stage (`design`)

## Core Loop
1. Inspect current state: `optilab digest` (compact), `optilab show node <ID>` / `show beam` / `show solve` (lossless drill-down), or `optilab registry` (component kinds, ports, bounds).
2. Prefer atomic multi-step edits via Bench Transaction IR with `--dry-run` before mutating the live bench:
   `optilab apply --file plan.json --dry-run`
   Check `solve.converged`, `solve.dof_remaining`, `solve.conflicting_constraints`, `beam.escaped_rays`, and `warnings`.
3. Commit atomically:
   `optilab apply --file plan.json --expected-revision <REV>`
4. Evaluate physics without flooding context:
   - `optilab sim merit`
   - `optilab sim tolerance --trials 200`
   - `optilab sim camera --engine diffraction --out cam.png`  (metrics -> stdout, image -> file)

## Component Ports & Geometry Notes
- `laser`: `out` (+X)
- `lens` / `collimator` (`COLL`) / `collector` (`COLLECT`) / `aperture` / `polarizer` / `half_wave_plate` / `quarter_wave_plate`:
  inline `in` (-X) and `out` (+X) at local `(0,0,0)`.
- `mirror`: `normal` (-X).
- `slm`: `transmissive` (`in`/`out`) or `reflective` (`normal`). Switching `geometry_mode` is allowed ONLY in `design`.
- `beamsplitter`: `normal` (-X, split reflection & transmission handled by ray tracer).
- `camera`: `in` (-X).
- `mirror_reflection` bend convention: `bend_angle_deg = 180 - 2 * incidence_angle_deg` (e.g., 90 deg bend = 45 deg incidence).
- Polarization & coherent interference require `--engine diffraction` (Tier-3); Gaussian and Phase A tolerance are scalar.
""",
    "align": """# OptiLab Contract — Alignment & Triage (`align`)

Switch stage with `optilab stage align`. Nominal `pose` and `constraints` are frozen; all as-built offsets live in `error_spec`
(`dx_mm`, `dy_mm`, `dz_mm`, `tilt_x_mrad`, `tilt_y_mrad`, `focal_rel`, plus Zernike modes in radians).

## Commands
- `optilab triage [--target NODE_ID]`
  Partitions errors into `human_must_adjust` (aperture clipping > 2% or exceeding SLM safe Nyquist blaze budget),
  `slm_absorbable`, `twin_absorbable`, and `benign`.
- `optilab triage compensate [--slm NODE_ID] [--target NODE_ID]`
  Writes closed-form `triage_align_grating` (+ optional `triage_align_lens`) layers onto the upstream SLM within safe Nyquist budget.
- `optilab escalate raise --title "..." --reason "..." [--node NODE_ID] [--knob "..."] [--severity critical|warning|info]`
  Displays a live physical-adjustment banner in the browser UI for the human experimentalist.
- `optilab escalate clear`
  Clears the banner after re-verifying the physical postcondition.
""",
    "hardware": """# OptiLab Contract — Live Hardware Integration (`live`, Linux & Windows)

Switch stage with `optilab stage live`. Run `optilab doctor` first to probe Python/Torch, installed driver packages
(`slmsuite`, `slmsuite_hamamatsu`, `mvsdk`, `cv2`, `pylablib`, `pypylon`), and Windows `SLMdriver` USB volumes.

## Topology Selection
1. **`twin_sim` / `virtual_rig`** (no hardware required):
   `optilab hw config --mode virtual_rig --rig-seed 2026`
2. **Topology A — `local_driver` (in-process, preferred when SDK imports in OptiLab's `.venv`)**:
   - Built-in specs: `mock`, `slmsuite_hamamatsu` (Windows `device="E:"` requires Admin terminal), `slmsuite_mindvision`.
   - Custom vendor SDK/DLL/DVI screen: write a ~25-line Python module exposing factories returning
     `CallableSLMAdapter` / `CallableCameraAdapter` (see `docs/HARDWARE_ABSTRACTION_AND_WINDOWS_GUIDE.md`), then mount as
     `my_driver:create_slm` and `my_driver:create_camera`.
   - **Mandatory Verification Gate**: Run `optilab hw selftest --slm SPEC --camera SPEC [--live-smoke]` BEFORE mounting.
     It deterministically verifies `(ny, nx)` row-major shape, `auto_exposure=False`, base correction preservation,
     dark-frame exposure lock, and optional grating-tilt sync (`settle` + `flush`).
3. **Topology B — `external_stream` (cross-process / separate Windows Python 3.8–3.10 or 32-bit SDK env)**:
   - On OptiLab server: `optilab hw config --mode external_stream`
   - In the hardware Python env:
     `optilab hw worker --slm my_driver:create_slm --camera my_driver:create_camera --url http://127.0.0.1:8000`
     (or instantiate `optilab.devices.HardwareStreamWorker` directly).

## Closed-Loop Hardware Commands
- `optilab hw status`
- `optilab hw slm-correction <slm_id> --bmp CAL_xxx.bmp [--v-2pi 255]`  (persists across business phase updates)
- `optilab hw load-npz setup.npz [--slm slm1] [--sync-params]`
- `optilab hw camera-config --exposure-ms 0.03 --analog-gain 1.0 --frames 3`
- `optilab hw auto-expose --roi x0,y0,w,h`  (exits `3` on `SaturationError` -> call `optilab escalate raise` for physical ND filter)
- `optilab hw dark-frame --frames 5`
- `optilab hw capture --out live.png`
- `optilab hw calibrate-probes`  (5-frame synchronous probe sweep; requires `local_driver`/`virtual_rig`/`twin_sim`)
- `optilab hw synthesize --spec '{"kind":"spot_array","rows":3,"cols":3}'`

## Hard Physical Conventions
- `resolution` / `sensor_resolution` = `(width_px, height_px) = (nx, ny)`.
- 2D NumPy image/phase arrays MUST have `shape == (height_px, width_px) == (ny, nx)`.
- `roi_px` = `(x0, y0, width, height)`.
- Never optimize on clipped frames (`raw_peak_adu >= 99% max_adu`); escalate to human for ND attenuation.
""",
    "ir": """# OptiLab Contract — Bench Transaction IR (`POST /api/v1/session/apply` & `optilab apply`)

Submit a JSON object `{"ops": [...], "dry_run": false, "expected_revision": null}` (or a bare JSON list `[...]` to `optilab apply`).
All ops execute atomically on a draft copy; any validation or stage-freeze error rolls back the entire batch and returns
`{code, op_index, op, message}`.

## Supported Ops
- `{"op": "set_stage", "stage": "design"|"align"|"live"}`
- `{"op": "patch_bench", "widthMm": 1200, "heightMm": 900, "gridPitchMm": 25.0, "postHeightMm": 100.0, "unitSystem": "metric"}`
- `{"op": "add_node", "kind": "laser|lens|collimator|collector|mirror|slm|camera|aperture|beamsplitter|polarizer|half_wave_plate|quarter_wave_plate", "id": "l1", "pose": {"x": 100, "y": 0, "z": 100, "rz": 0}, "fixed": false, "params": {"focal_length_mm": 100}, "geometry_mode": "reflective", "auto_table_plane": true}`
- `{"op": "patch_node", "node_id": "l1", "pose": {...}, "fixed": true, "params": {...}, "error_spec": {...}, "geometry_mode": "...", "modulation_mode": "...", "phase_layers": [...]}`
- `{"op": "remove_node", "node_id": "l1"}`  (or `"node_ids": ["l1", "l2"]`)
- `{"op": "add_constraint", "type": "...", ...}` (or `{"op": "add_constraint", "constraint": {...}}`):
  - `table_plane`: `node_id`, `height_mm` (optional `snap_grid_mm`)
  - `position_pin`: `node_id`, `x_mm`, `y_mm` (optional `z_mm`)
  - `coaxial`: `node_a`, `port_a`, `node_b`, `port_b`
  - `axial_distance`: `node_a`, `port_a`, `node_b`, `port_b`, `distance_mm`
  - `mirror_reflection`: `in_node`, `in_port`, `mirror_node`, `mirror_port`, `out_node`, `out_port` (optional `bend_angle_deg`)
- `{"op": "patch_constraint", "constraint_id": "c_1", "enabled": true, "distance_mm": 150.0}`
  (pass `null` for `bend_angle_deg` on `mirror_reflection`, `snap_grid_mm` on `table_plane`, or `z_mm` on `position_pin` to clear)
- `{"op": "remove_constraint", "constraint_id": "c_1"}`
- `{"op": "align_to_target", "node_id": "m1", "target_node_id": "cam1", "mode": "aim"|"place_target", "branch_id": null}`
- `{"op": "set_slm_layers", "node_id": "slm1", "layers": [...]}`
- `{"op": "apply_slm_compensation", "slm_node_id": "slm1", "target_node_id": "cam1"}`

## Recommended Pattern
1. `optilab apply --file bench.json --dry-run`
2. Inspect `diff`, `digest.solve` (`converged`, `dof_remaining`), `digest.beam.escaped_rays`, and `digest.warnings`.
3. `optilab apply --file bench.json --expected-revision <REV>`
""",
    "eval": """# OptiLab Contract — Pluggable Read-Only Evaluators (`C_toolbox`)

Evaluators are strictly read-only diagnostics/metrics bound to `(project_id, revision, slm_phase_revision)`.
Built-ins: `bench_integrity`, `beam_merit`, `alignment_readiness`, `spot_array_uniformity`.

## Commands
- `optilab eval list`
- `optilab eval run <NAME_OR_PATH> [--params JSON] [--gate] [--out PATH]`
  (`--gate` exits `2` on failure and rejects non-deterministic/advisory evaluators)
- `optilab eval selftest <NAME_OR_PATH> [--require-selftest]`
- `optilab eval register ./my_eval.py [--overwrite]`  (runs selftest ratchet gate first)
- `optilab eval unregister <NAME>`

## `EvalContext` Fields & Output Schema
- Read-only fields on `ctx`: `project` (`nodes`, `constraints`, `bench`, `workflow_stage`), `solve_report`, `segments`,
  `escaped_rays`, `gaussian_result` (`component_reports`, `warnings`), `triage_report`, `hardware_status`,
  `human_escalation`, `provenance` (`project_id`, `revision`, `workflow_stage`, `slm_phase_revision`).
- Read-only helpers: `ctx.capture_simulated_frame(...)`, `ctx.load_image_2d(path)` (`.png`/`.bmp`/`.npy`).
- Fixture helper: `EvalContext.make_fixture(template="laser_lens_camera"|"4f_folded", project=None)`.
  Note: default `laser_lens_camera` has `laser -> lens -> camera` (no SLM); pass `project={...}` for custom topology tests.
- `findings` items: `{"severity": "info"|"warning"|"error", "code": "...", "node_id": None, "message": "..."}`.

## Minimal Custom Evaluator (~20 lines)
```python
from optilab.evals import EvalContext, Evaluator

def evaluate(ctx: EvalContext, params: dict) -> dict:
    # Read-only: inspect ctx.project, ctx.gaussian_result, ctx.capture_simulated_frame(), or ctx.load_image_2d(path)
    nodes = ctx.project.get("nodes", [])
    return {
        "passed": len(nodes) > 0,
        "summary": f"{len(nodes)} node(s) on bench",
        "metrics": {"node_count": len(nodes)},
        "findings": [],
        "artifacts": [],
    }

def selftest() -> None:
    res = evaluate(EvalContext.make_fixture(), {})
    assert res["passed"] is True

EVALUATOR = Evaluator(
    name="my_custom_check",
    version="0.1.0",
    description="Custom optical bench check",
    deterministic=True,
    evaluate_fn=evaluate,
    selftest_fn=selftest,
)
```
""",
    "exit-codes": """# OptiLab CLI Exit Codes

| Exit Code | Meaning | Typical Action |
| :--- | :--- | :--- |
| `0` | Success | Proceed |
| `1` | Generic / transport / server unreachable error | Run `optilab doctor` or `optilab up` |
| `2` | Contract / validation / schema / stage-freeze error (HTTP 400/404/422) | Fix parameters, check `workflow_stage` (`optilab digest`), or run `--dry-run` |
| `3` | Physical safety interlock (`SaturationError` / physical limit) | Do NOT continue closed-loop optimization; call `optilab escalate raise` so human adds ND attenuation or adjusts alignment |
| `4` | Hardware unavailable / unsynced / mode conflict (HTTP 409 non-saturation) | Check `optilab hw status`, driver mode, or `external_stream` frame sync |
| `5` | Optimistic concurrency conflict (`expected_revision` mismatch) | Run `optilab diff --since <REV>` to inspect human/peer edits, then retry |
""",
}


def get_topic_doc(topic: str) -> str:
    key = topic.strip().lower()
    if key in _TOPIC_DOCS:
        return _TOPIC_DOCS[key]
    raise KeyError(f"Unknown doc topic '{topic}'. Available topics: {', '.join(DOC_TOPICS)}")


def render_join_markdown(*, api_url: str | None = None, ui_url: str | None = None) -> str:
    """Return the self-hosted onboarding contract (`/JOIN.md`), preferring `docs/JOIN.md` when present."""
    banner = ""
    if api_url:
        lines = [
            f"> Live OptiLab Server: `{api_url}`",
        ]
        if ui_url:
            lines.append(f"> Live Web Workbench (for human): `{ui_url}`")
        lines.append(f"> CLI target: `export OPTILAB_URL={api_url}` (PowerShell: `$env:OPTILAB_URL = '{api_url}'`)")
        banner = "\n".join(lines) + "\n\n"

    join_md = _repo_join_md_path()
    if join_md is not None:
        return banner + join_md.read_text(encoding="utf-8")
    return banner + _TOPIC_DOCS["index"]
