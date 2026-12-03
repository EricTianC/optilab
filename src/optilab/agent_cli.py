"""Harness-agnostic CLI for OptiLab (works uniformly in omp, Antigravity, terminals, and scripts).

Uses Python stdlib HTTP (`urllib.request`) with zero extra dependencies, semantic exit codes,
compact high-signal output (raw frames/images written to files via `--out`), cross-platform
daemon lifecycle (`up`/`down`/`doctor`), atomic Bench Transaction IR (`apply --dry-run`),
and executable hardware contract verification (`hw selftest` / `hw worker`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from optilab import __version__
from optilab.api.agent_docs import DOC_TOPICS, get_topic_doc, render_join_markdown

# Semantic exit codes (documented via `optilab doc exit-codes`)
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_VALIDATION = 2
EXIT_SATURATION = 3
EXIT_HARDWARE = 4
EXIT_CONFLICT = 5


class CliExitError(RuntimeError):
    """Structured CLI failure carrying a semantic exit code."""

    def __init__(self, code: int, message: str, detail: Any = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.detail = detail


def _default_base_url() -> str:
    env_url = os.environ.get("OPTILAB_URL")
    if env_url and env_url.strip():
        return env_url.strip().rstrip("/")
    port = os.environ.get("OPTILAB_API_PORT", "8000").strip() or "8000"
    return f"http://127.0.0.1:{port}"


def _find_repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for cand in (Path.cwd(), *here.parents):
        if (cand / "pyproject.toml").is_file() and (cand / "src" / "optilab").is_dir():
            return cand
    return None


def _runtime_dir() -> Path:
    root = _find_repo_root()
    base = (root / ".optilab_runtime") if root is not None else (Path.home() / ".optilab_runtime")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _classify_http_error(status: int, detail: Any) -> int:
    code_str = str(detail.get("code", "")) if isinstance(detail, dict) else ""
    msg_lower = (
        str(detail.get("message", "")) if isinstance(detail, dict) else str(detail)
    ).lower()
    if code_str == "revision_conflict":
        return EXIT_CONFLICT
    if code_str == "saturation_error" or "saturationerror" in msg_lower or "add physical nd attenuation" in msg_lower:
        return EXIT_SATURATION
    if status == 409:
        return EXIT_HARDWARE
    if status in (400, 404, 422):
        return EXIT_VALIDATION
    return EXIT_ERROR


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> Any:
    url = base_url.rstrip("/") + path
    if query:
        filtered = {k: v for k, v in query.items() if v is not None}
        if filtered:
            url += "?" + urllib.parse.urlencode(filtered)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            if "application/json" in ctype or raw.startswith((b"{", b"[")):
                return json.loads(raw.decode("utf-8"))
            return raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        detail: Any = body_text
        try:
            parsed = json.loads(body_text)
            detail = parsed.get("detail", parsed) if isinstance(parsed, dict) else parsed
        except Exception:
            pass
        exit_code = _classify_http_error(exc.code, detail)
        msg = (
            detail.get("message")
            if isinstance(detail, dict) and detail.get("message")
            else (detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False))
        )
        if isinstance(detail, dict):
            meta_bits = []
            for k in ("code", "op_index", "op"):
                if detail.get(k) is not None:
                    meta_bits.append(f"{k}={detail[k]}")
            if meta_bits:
                msg = f"[{' '.join(meta_bits)}] {msg}"
        raise CliExitError(exit_code, f"HTTP {exc.code}: {msg}", detail=detail) from exc
    except urllib.error.URLError as exc:
        raise CliExitError(
            EXIT_ERROR,
            f"Cannot reach OptiLab server at {base_url} ({exc.reason}). Run `optilab up` or check --url.",
        ) from exc


def _http_download(base_url: str, path: str, out_path: Path, *, timeout: float = 60.0) -> Path:
    url = path if path.startswith(("http://", "https://")) else (base_url.rstrip("/") + path)
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise CliExitError(
            _classify_http_error(exc.code, exc.reason),
            f"HTTP {exc.code} downloading {path}",
        ) from exc
    except urllib.error.URLError as exc:
        raise CliExitError(EXIT_ERROR, f"Download failed for {url}: {exc.reason}") from exc
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return out_path.resolve()


def _parse_json_arg(raw: str | None, *, flag: str) -> Any:
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CliExitError(EXIT_VALIDATION, f"Invalid JSON for {flag}: {exc}") from exc


def _parse_roi_arg(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise CliExitError(EXIT_VALIDATION, f"Expected --roi as 'x0,y0,w,h', got '{raw}'.")
    try:
        return [int(p) for p in parts]
    except ValueError as exc:
        raise CliExitError(EXIT_VALIDATION, f"Invalid integer in --roi '{raw}'.") from exc


def _emit(data: Any, *, as_json: bool, formatter: Any = None) -> None:
    if as_json or formatter is None:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(formatter(data))


# ----------------------------------------------------------------------
# Compact Text Formatters (high signal per token)
# ----------------------------------------------------------------------


def _fmt_digest(d: dict[str, Any]) -> str:
    solve = d.get("solve") or {}
    beam = d.get("beam") or {}
    triage = d.get("triage") or {}
    hw = d.get("hardware") or {}
    lines = [
        f"Project: {d.get('name')} ({d.get('project_id')}) | rev={d.get('revision')} | stage={d.get('workflow_stage')} | last={d.get('last_action')}",
        (
            f"Solve: converged={solve.get('converged')} frozen={solve.get('geometry_frozen')} "
            f"max_res={solve.get('max_residual')} dof={solve.get('dof_remaining')}/{solve.get('dof_total')}"
        ),
    ]
    if solve.get("conflicting_constraints"):
        lines.append(f"  Conflicts: {solve['conflicting_constraints']}")
    lines.append(f"Nodes ({len(d.get('nodes') or [])}):")
    for n in d.get("nodes") or []:
        p = n.get("pose") or {}
        pin = " [fixed]" if n.get("fixed") else ""
        extra = ""
        if n.get("kind") == "slm":
            extra += f" {n.get('geometry_mode')}/{n.get('modulation_mode')} layers={n.get('phase_layer_count', 0)}"
        if n.get("error_spec"):
            extra += f" err={n['error_spec']}"
        lines.append(
            f"  - {n['id']} ({n['kind']}{pin}): pos=({p.get('x')},{p.get('y')},{p.get('z')})mm rz={p.get('rz_deg')}deg params={n.get('params')}{extra}"
        )
    lines.append(f"Constraints ({len(d.get('constraints') or [])}):")
    for c in d.get("constraints") or []:
        dis = " [off]" if not c.get("enabled", True) else ""
        lines.append(f"  - {c.get('id')} ({c.get('type')}{dis}): {c.get('summary')}")
    if beam.get("has_beam"):
        seg_str = ", ".join(f"{s['from']}->{s['to']}({s['length_mm']}mm)" for s in (beam.get("segments") or []))
        lines.append(f"Beam ({beam.get('segment_count')} segs): {seg_str}")
        tgt = beam.get("target")
        if tgt:
            lines.append(
                f"  Target {tgt.get('node_id')}: wx={tgt.get('wx_mm')}mm wy={tgt.get('wy_mm')}mm "
                f"P={tgt.get('power_mw')}mW T={tgt.get('transmission')} "
                f"waist_off=({tgt.get('waist_offset_x_mm')},{tgt.get('waist_offset_y_mm')})mm"
            )
    else:
        lines.append("Beam: none")
    if beam.get("escaped_ray_count"):
        lines.append(f"  Escaped rays ({beam['escaped_ray_count']}): {beam.get('escaped_rays')}")
    lines.append(
        f"Triage: status={triage.get('overall_status')} summary={triage.get('summary')}"
        + (f" max_clip={triage['max_clipping']}" if triage.get("max_clipping") else "")
    )
    if triage.get("slm_budget"):
        sb = triage["slm_budget"]
        lines.append(
            f"  SLM budget ({sb.get('slm_node_id')}): {sb.get('budget_pct')}% "
            f"(tx={sb.get('tx_mrad')}mrad, ty={sb.get('ty_mrad')}mrad)"
        )
    lines.append(
        f"Hardware: mode={hw.get('mode')} slm_rev={hw.get('slm_phase_revision')} "
        f"cal={hw.get('has_calibration')} local_slms={list((hw.get('local_slms') or {}).keys())} "
        f"local_cams={list((hw.get('local_cameras') or {}).keys())}"
    )
    if hw.get("external_cameras"):
        lines.append(f"  External cameras: {hw['external_cameras']}")
    if d.get("human_escalation"):
        esc = d["human_escalation"]
        lines.append(f"ESCALATION [{esc.get('severity')}]: {esc.get('title')} — {esc.get('reason')} ({esc.get('knob_instruction')})")
    if d.get("warnings"):
        lines.append("Warnings:")
        for w in d["warnings"]:
            lines.append(f"  ! {w}")
    return "\n".join(lines)


def _fmt_diff(d: dict[str, Any]) -> str:
    if not d.get("has_changes"):
        return f"No changes (rev {d.get('from_revision')} -> {d.get('to_revision')}, project={d.get('project_id')})."
    lines = [
        f"Diff rev {d.get('from_revision')} -> {d.get('to_revision')} (project={d.get('project_id')}, truncated={d.get('truncated')}):"
    ]
    if d.get("project_switched"):
        lines.append("  * Active project switched")
    if d.get("stage_change"):
        sc = d["stage_change"]
        lines.append(f"  * Stage: {sc['before']} -> {sc['after']}")
    if d.get("name_change"):
        nc = d["name_change"]
        lines.append(f"  * Name: {nc['before']} -> {nc['after']}")
    if d.get("bench_changes"):
        lines.append(f"  * Bench: {d['bench_changes']}")
    if d.get("nodes_added"):
        lines.append(f"  + Nodes added: {d['nodes_added']}")
    if d.get("nodes_removed"):
        lines.append(f"  - Nodes removed: {d['nodes_removed']}")
    for mn in d.get("nodes_modified") or []:
        lines.append(f"  ~ Node {mn['id']} ({mn['kind']}): {mn['changes']}")
    if d.get("constraints_added"):
        lines.append(f"  + Constraints added: {d['constraints_added']}")
    if d.get("constraints_removed"):
        lines.append(f"  - Constraints removed: {d['constraints_removed']}")
    for mc in d.get("constraints_modified") or []:
        lines.append(f"  ~ Constraint {mc['id']} ({mc['type']}): {mc['changes']}")
    if d.get("escalation_changed"):
        lines.append(f"  * Human escalation: {d.get('human_escalation')}")
    if d.get("actions"):
        act_str = ", ".join(f"r{a['revision']}:{a['action']}" for a in d["actions"][-10:])
        lines.append(f"  Actions: {act_str}")
    return "\n".join(lines)


def _fmt_selftest(res: dict[str, Any]) -> str:
    lines = [f"Hardware Selftest: {res.get('summary')}"]
    for c in res.get("checks") or []:
        tag = "PASS" if c["passed"] else "FAIL"
        if c["passed"] and c.get("severity") == "warning":
            tag = "WARN"
        lines.append(f"  [{tag}] {c['name']} ({c['category']}): {c['detail']}")
    return "\n".join(lines)


def _fmt_eval_list(res: dict[str, Any]) -> str:
    items = res.get("evaluators") or []
    lines = [f"Evaluators ({len(items)}) | eval_dir={res.get('eval_dir')}:"]
    for ev in items:
        mode = "det" if ev.get("deterministic") else "advisory"
        lines.append(f"  - {ev['name']} v{ev.get('version')} [{mode}, {ev.get('source')}]: {ev.get('description')}")
    return "\n".join(lines)


def _fmt_eval_result(res: dict[str, Any]) -> str:
    prov = res.get("provenance") or {}
    tag = "PASS" if res.get("passed") is True else ("FAIL" if res.get("passed") is False else "INFO")
    mode = "advisory" if res.get("advisory_only") else "det"
    lines = [
        f"Eval [{tag}] {res.get('evaluator')} v{res.get('version')} ({mode}) | "
        f"project={prov.get('project_id')} rev={prov.get('revision')} slm_rev={prov.get('slm_phase_revision')}",
        f"  Summary: {res.get('summary')}",
        f"  Metrics: {json.dumps(res.get('metrics') or {}, ensure_ascii=False)}",
    ]
    for f in res.get("findings") or []:
        node_s = f" [{f['node_id']}]" if f.get("node_id") else ""
        lines.append(f"  ! ({f.get('severity')}) {f.get('code')}{node_s}: {f.get('message')}")
    if res.get("artifacts"):
        lines.append(f"  Artifacts: {res['artifacts']}")
    return "\n".join(lines)


def _fmt_eval_selftest(res: dict[str, Any]) -> str:
    lines = [f"Evaluator Selftest: {res.get('summary')}"]
    for c in res.get("checks") or []:
        tag = "PASS" if c["passed"] else "FAIL"
        if c["passed"] and c.get("severity") == "warning":
            tag = "WARN"
        lines.append(f"  [{tag}] {c['name']}: {c['detail']}")
    return "\n".join(lines)


def _fmt_camera_compact(res: dict[str, Any], *, saved_png: str | None = None, saved_raw: str | None = None) -> str:
    if not res.get("has_beam"):
        return f"Camera ({res.get('target_node_id')}): no active beam."
    meas = res.get("measured") or {}
    sens = res.get("sensor") or {}
    lines = [
        f"Camera {res.get('target_node_id')} | engine={res.get('physics_engine')} | mode={res.get('view_mode')} | source={res.get('source_mode', 'sim')}",
        (
            f"  ADU: peak={meas.get('peak_adu')}/{sens.get('max_adu')} "
            f"saturated={meas.get('is_saturated')} ({meas.get('saturated_pixels', 0)} px) "
            f"power_est={meas.get('measured_power_mw')}mW"
        ),
        (
            f"  Spot: cx={meas.get('cx_mm')}mm cy={meas.get('cy_mm')}mm "
            f"wx={meas.get('wx_mm')}mm wy={meas.get('wy_mm')}mm frame_id={res.get('frame_id')}"
        ),
    ]
    if res.get("stokes"):
        lines.append(f"  Stokes: {res['stokes']}")
    if res.get("warnings"):
        lines.append(f"  Warnings: {res['warnings']}")
    if saved_png:
        lines.append(f"  Saved PNG: {saved_png}")
    if saved_raw:
        lines.append(f"  Saved Raw: {saved_raw}")
    return "\n".join(lines)


def _strip_heavy_camera_arrays(res: dict[str, Any]) -> dict[str, Any]:
    """Remove giant 2D pixel grids before printing JSON to stdout."""
    out = dict(res)
    for k in ("adu", "overview_adu", "intensity", "image"):
        if k in out and isinstance(out[k], list):
            out[k] = f"<omitted {len(out[k])}x{len(out[k][0]) if out[k] else 0} grid; use --out PNG or --raw-out>"
    return out


# ----------------------------------------------------------------------
# Lifecycle Commands: up / down / doctor
# ----------------------------------------------------------------------


def _detect_windows_slm_volumes() -> list[dict[str, str]]:
    if os.name != "nt":
        return []
    found: list[dict[str, str]] = []
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
            root = f"{letter}:\\"
            if not os.path.exists(root):
                continue
            vol_buf = ctypes.create_unicode_buffer(256)
            fs_buf = ctypes.create_unicode_buffer(256)
            ok = kernel32.GetVolumeInformationW(
                ctypes.c_wchar_p(root),
                vol_buf,
                len(vol_buf),
                None,
                None,
                None,
                fs_buf,
                len(fs_buf),
            )
            if ok:
                label = vol_buf.value
                if "slm" in label.lower():
                    found.append({"drive": f"{letter}:", "label": label, "fs": fs_buf.value})
    except Exception:
        pass
    return found


def _state_file_for_port(port: int) -> Path:
    return _runtime_dir() / f"server_{int(port)}.json"


def _health_probe(base_url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        res = _http_json(base_url, "GET", "/api/v1/health", timeout=timeout)
        return res if isinstance(res, dict) and res.get("status") == "ok" else None
    except CliExitError:
        return None


def _cmd_up(args: argparse.Namespace) -> None:
    host = args.host
    port = int(args.port)
    api_url = f"http://{host}:{port}"

    existing = _health_probe(api_url, timeout=1.5)
    if existing is not None:
        if args.data_dir:
            req_dir = str(Path(args.data_dir).expanduser().resolve())
            cur_dir = str(Path(str(existing.get("storage_dir") or "")).expanduser().resolve())
            if cur_dir != req_dir:
                raise CliExitError(
                    EXIT_HARDWARE,
                    f"OptiLab is already running at {api_url} with different data_dir='{cur_dir}' "
                    f"(requested '{req_dir}'). Use another --port or stop it with `optilab down --port {port}`.",
                )
        ui_url = api_url if existing.get("ui_served") else None
        receipt = {
            "ok": True,
            "already_running": True,
            "api_url": api_url,
            "ui_url": ui_url,
            "ui_served": bool(existing.get("ui_served")),
            "storage_dir": existing.get("storage_dir"),
            "health": existing,
        }
        _emit(
            receipt,
            as_json=args.json,
            formatter=lambda r: (
                f"OptiLab already running at {r['api_url']} "
                f"(ui_served={r['ui_served']}, data_dir={r['storage_dir']})"
            ),
        )
        return

    repo_root = _find_repo_root()
    if args.build_ui:
        if repo_root is None or not (repo_root / "frontend" / "package.json").is_file():
            raise CliExitError(EXIT_ERROR, "Cannot build UI: frontend/package.json not found.")
        npm_cmd = shutil.which("npm.cmd") if os.name == "nt" else shutil.which("npm")
        if not npm_cmd:
            npm_cmd = shutil.which("npm")
        if not npm_cmd:
            raise CliExitError(EXIT_ERROR, "npm not found on PATH; cannot build frontend UI.")
        if not (repo_root / "frontend" / "node_modules").is_dir():
            r_ci = subprocess.run(
                [npm_cmd, "--prefix", str(repo_root / "frontend"), "ci"],
                check=False,
                stdout=sys.stderr,
            )
            if r_ci.returncode != 0:
                raise CliExitError(EXIT_ERROR, "frontend `npm ci` failed.")
        r_build = subprocess.run(
            [npm_cmd, "--prefix", str(repo_root / "frontend"), "run", "build"],
            check=False,
            stdout=sys.stderr,
        )
        if r_build.returncode != 0:
            raise CliExitError(EXIT_ERROR, "frontend `npm run build` failed.")

    env = os.environ.copy()
    if args.data_dir:
        env["OPTILAB_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    if args.no_ui:
        env["OPTILAB_SERVE_UI"] = "0"
    if args.cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if os.name == "posix" and Path("/run/opengl-driver/lib").is_dir():
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if "/run/opengl-driver/lib" not in cur_ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"/run/opengl-driver/lib:{cur_ld}" if cur_ld else "/run/opengl-driver/lib"

    rt_dir = _runtime_dir()
    log_path = rt_dir / f"server_{port}.log"
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "optilab.api.server:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    popen_kwargs: dict[str, Any] = {
        "cwd": str(repo_root or Path.cwd()),
        "env": env,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        new_grp = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        popen_kwargs["creationflags"] = detached | new_grp
    else:
        popen_kwargs["start_new_session"] = True

    with log_path.open("wb") as log_f:
        popen_kwargs["stdout"] = log_f
        popen_kwargs["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(cmd, **popen_kwargs)

    deadline = time.monotonic() + max(2.0, float(args.wait_sec))
    health: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            raise CliExitError(
                EXIT_ERROR,
                f"OptiLab server exited early (code={proc.returncode}). Log ({log_path}):\n" + "\n".join(tail),
            )
        health = _health_probe(api_url, timeout=1.0)
        if health is not None:
            break
        time.sleep(0.25)

    if health is None:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        raise CliExitError(
            EXIT_ERROR,
            f"Timed out waiting for OptiLab at {api_url}. Log ({log_path}):\n" + "\n".join(tail),
        )

    ui_served = bool(health.get("ui_served"))
    ui_url = api_url if ui_served else None
    state = {
        "pid": proc.pid,
        "host": host,
        "port": port,
        "api_url": api_url,
        "ui_url": ui_url,
        "ui_served": ui_served,
        "storage_dir": health.get("storage_dir"),
        "log_file": str(log_path),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _state_file_for_port(port).write_text(json.dumps(state, indent=2), encoding="utf-8")

    receipt = {"ok": True, "already_running": False, **state, "health": health}

    def _fmt_up(r: dict[str, Any]) -> str:
        ui_msg = f"UI: {r['ui_url']}" if r["ui_served"] else "UI: not built (run `optilab up --build-ui` or Vite dev)"
        hint = f" | set OPTILAB_URL={r['api_url']} or pass --url" if r.get("port") != 8000 else ""
        return (
            f"OptiLab started (pid={r['pid']}) | API: {r['api_url']} | {ui_msg} | "
            f"data_dir={r['storage_dir']} | log={r['log_file']}{hint}"
        )

    _emit(receipt, as_json=args.json, formatter=_fmt_up)


def _cmd_down(args: argparse.Namespace) -> None:
    port = int(args.port)
    sf = _state_file_for_port(port)
    if not sf.is_file():
        probe = _health_probe(f"http://127.0.0.1:{port}", timeout=1.0)
        if probe is None:
            _emit(
                {"ok": True, "already_stopped": True, "port": port, "pid": None},
                as_json=args.json,
                formatter=lambda r: f"OptiLab on port {r['port']} is already stopped.",
            )
            return
        raise CliExitError(
            EXIT_ERROR,
            f"Unmanaged OptiLab server is listening on port {port} (no runtime file {sf}); stop it manually.",
        )
    state = json.loads(sf.read_text(encoding="utf-8"))
    pid = int(state["pid"])
    api_url = str(state.get("api_url") or f"http://127.0.0.1:{port}")
    stopped = False
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False, capture_output=True)
        else:
            os.kill(pid, signal.SIGTERM)
        # Wait briefly for graceful port release so immediate `down`/`up` calls do not race
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if _health_probe(api_url, timeout=0.3) is None:
                break
            time.sleep(0.05)
        stopped = True
    except ProcessLookupError:
        stopped = True
    except Exception as exc:
        raise CliExitError(EXIT_ERROR, f"Failed to stop pid {pid}: {exc}") from exc
    finally:
        sf.unlink(missing_ok=True)

    _emit(
        {"ok": stopped, "port": port, "pid": pid},
        as_json=args.json,
        formatter=lambda r: f"Stopped OptiLab on port {r['port']} (pid={r['pid']}).",
    )


def _cmd_doctor(args: argparse.Namespace) -> None:
    base_url = args.url
    repo_root = _find_repo_root()
    torch_info: dict[str, Any] = {"installed": False}
    try:
        import torch

        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        }
    except Exception as exc:
        torch_info = {"installed": False, "error": str(exc)}

    hw_pkgs = {}
    for pkg in ("slmsuite", "slmsuite_hamamatsu", "slmsuite_hamamatsu_linux", "mvsdk", "cv2", "pylablib", "pypylon", "harvesters"):
        hw_pkgs[pkg] = importlib.util.find_spec(pkg) is not None

    dist_index = (repo_root / "frontend" / "dist" / "index.html") if repo_root is not None else None
    health = _health_probe(base_url, timeout=1.5)
    hw_status = None
    if health is not None:
        try:
            hw_status = _http_json(base_url, "GET", "/api/v1/hardware/status", timeout=3.0)
        except CliExitError:
            hw_status = None

    report = {
        "optilab_version": __version__,
        "platform": platform.platform(),
        "os_name": os.name,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "repo_root": str(repo_root) if repo_root else None,
        "node_path": shutil.which("node"),
        "npm_path": shutil.which("npm.cmd" if os.name == "nt" else "npm") or shutil.which("npm"),
        "frontend_dist_built": bool(dist_index and dist_index.is_file()),
        "torch": torch_info,
        "server_url": base_url,
        "server_reachable": health is not None,
        "server_health": health,
        "hardware_status": hw_status,
        "hardware_packages": hw_pkgs,
        "windows_slm_volumes": _detect_windows_slm_volumes(),
    }

    def _fmt_doc(r: dict[str, Any]) -> str:
        installed_hw = [k for k, v in r["hardware_packages"].items() if v]
        lines = [
            f"OptiLab Doctor v{r['optilab_version']} | {r['platform']} | Python {r['python_version']}",
            f"  Torch: {r['torch']} | node={bool(r['node_path'])} | frontend_dist={r['frontend_dist_built']}",
            f"  Server ({r['server_url']}): reachable={r['server_reachable']}"
            + (
                f" ui_served={r['server_health'].get('ui_served')} data_dir={r['server_health'].get('storage_dir')}"
                if r["server_health"]
                else " (run `optilab up` to start)"
            ),
            f"  Hardware SDK packages detected: {installed_hw or 'none (use mock, Callable* adapter, or external_stream)'}",
        ]
        if r["windows_slm_volumes"]:
            lines.append(f"  Windows SLMdriver volumes: {r['windows_slm_volumes']}")
        if r["hardware_status"]:
            lines.append(
                f"  Active bridge: mode={r['hardware_status'].get('mode')} "
                f"slm_rev={r['hardware_status'].get('slm_phase_revision')}"
            )
        return "\n".join(lines)

    _emit(report, as_json=args.json, formatter=_fmt_doc)


# ----------------------------------------------------------------------
# Parser & Dispatch
# ----------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default=argparse.SUPPRESS, help="OptiLab server base URL (default: $OPTILAB_URL or http://127.0.0.1:8000)")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Output structured JSON")
    common.add_argument("--timeout", type=float, default=argparse.SUPPRESS, help="HTTP request timeout in seconds")

    parser = argparse.ArgumentParser(
        prog="optilab",
        description="Harness-agnostic CLI for OptiLab optical CAD, differentiable physics twin, and live hardware.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # doc
    p_doc = sub.add_parser("doc", help="Print concise offline facility contract docs", parents=[common])
    p_doc.add_argument("topic", nargs="?", default="index", help=f"Topic: {', '.join(DOC_TOPICS)} | join | topics")

    # up / down / doctor
    p_up = sub.add_parser("up", help="Start OptiLab server in background and wait until healthy", parents=[common])
    p_up.add_argument("--host", default="127.0.0.1")
    p_up.add_argument("--port", type=int, default=int(os.environ.get("OPTILAB_API_PORT", "8000")))
    p_up.add_argument("--data-dir", default=None, help="Isolated project storage directory (sets OPTILAB_DATA_DIR)")
    p_up.add_argument("--build-ui", action="store_true", help="Build frontend/dist before starting for single-port UI")
    p_up.add_argument("--no-ui", action="store_true", help="Disable static UI serving")
    p_up.add_argument("--cpu", action="store_true", help="Force CPU torch execution (CUDA_VISIBLE_DEVICES='')")
    p_up.add_argument("--wait-sec", type=float, default=45.0)

    p_down = sub.add_parser("down", help="Stop a background OptiLab server started by `optilab up`", parents=[common])
    p_down.add_argument("--port", type=int, default=int(os.environ.get("OPTILAB_API_PORT", "8000")))

    sub.add_parser("doctor", help="Probe Python/Torch, server health, UI build, and lab hardware SDKs", parents=[common])

    # digest / diff / registry
    p_dig = sub.add_parser("digest", help="Print compact stage-aware optical bench digest", parents=[common])
    p_dig.add_argument("--target", default=None, help="Optional target node_id for beam summary")

    p_diff = sub.add_parser("diff", help="Show semantic bench changes since a revision", parents=[common])
    p_diff.add_argument("--since", type=int, required=True, help="Base revision integer")

    p_reg = sub.add_parser("registry", help="List supported optical component kinds, ports, and bounds", parents=[common])
    p_reg.add_argument("--kind", default=None, help="Filter by component kind")

    # show (O3 read-open drill-down)
    p_show = sub.add_parser("show", help="Read-only lossless drill-down into raw nodes, constraints, beam, solve, or project", parents=[common])
    show_sub = p_show.add_subparsers(dest="show_cmd", required=True)
    p_snode = show_sub.add_parser("node", help="Inspect full raw node JSON (pose in rad, params, error_spec, phase_layers)", parents=[common])
    p_snode.add_argument("node_id")
    p_scons = show_sub.add_parser("constraint", help="Inspect full raw constraint JSON", parents=[common])
    p_scons.add_argument("constraint_id")
    show_sub.add_parser("beam", help="Inspect full per-component Gaussian beam table, segments, and escaped rays", parents=[common])
    show_sub.add_parser("solve", help="Inspect full SE(3)/SVD constraint solver report", parents=[common])
    p_sproj = show_sub.add_parser("project", help="Inspect or export full raw session snapshot JSON", parents=[common])
    p_sproj.add_argument("--out", default=None, help="Write full snapshot JSON to file instead of stdout")
    show_sub.add_parser("hardware", help="Inspect full hardware bridge status and calibration metadata", parents=[common])

    # project
    p_proj = sub.add_parser("project", help="Manage saved optical bench projects", parents=[common])
    proj_sub = p_proj.add_subparsers(dest="project_cmd", required=True)
    proj_sub.add_parser("list", help="List saved projects", parents=[common])
    p_pnew = proj_sub.add_parser("new", help="Create a new project from template", parents=[common])
    p_pnew.add_argument("name")
    p_pnew.add_argument("--template", choices=("empty", "laser_lens_camera", "4f_folded"), default="empty")
    p_popen = proj_sub.add_parser("open", help="Open a saved project by ID", parents=[common])
    p_popen.add_argument("project_id")
    p_pfork = proj_sub.add_parser("fork", help="Duplicate current project as an exploration copy", parents=[common])
    p_pfork.add_argument("name", nargs="?", default=None)
    p_pren = proj_sub.add_parser("rename", help="Rename active project", parents=[common])
    p_pren.add_argument("name")
    p_pdel = proj_sub.add_parser("delete", help="Delete an inactive saved project", parents=[common])
    p_pdel.add_argument("project_id")

    # stage / undo / redo
    p_stage = sub.add_parser("stage", help="Switch Lightroom workflow stage (design|align|live)", parents=[common])
    p_stage.add_argument("stage", choices=("design", "align", "live"))
    p_stage.add_argument("--expected-revision", type=int, default=None, help="Optimistic concurrency lock")
    sub.add_parser("undo", help="Undo last bench mutation", parents=[common])
    sub.add_parser("redo", help="Redo undone bench mutation", parents=[common])

    # apply (atomic Bench Transaction IR)
    p_apply = sub.add_parser("apply", help="Validate (--dry-run) or commit atomic Bench Transaction IR ops", parents=[common])
    src_grp = p_apply.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--file", help="Path to JSON file containing {'ops': [...]} or [...]")
    src_grp.add_argument("--stdin", action="store_true", help="Read transaction JSON from stdin")
    src_grp.add_argument("--ops", help="Inline JSON string containing ops list or {'ops': [...]}")
    p_apply.add_argument("--dry-run", action="store_true", help="Simulate and validate without mutating session")
    p_apply.add_argument("--expected-revision", type=int, default=None, help="Optimistic concurrency lock")
    p_apply.add_argument("--expected-project-id", default=None)
    p_apply.add_argument("--label", default=None, help="Action label recorded in history")

    # sim
    p_sim = sub.add_parser("sim", help="Run optical simulations (merit, tolerance, camera, slm-export)", parents=[common])
    sim_sub = p_sim.add_subparsers(dest="sim_cmd", required=True)
    p_smerit = sim_sub.add_parser("merit", help="Evaluate spot metrics & first-order sensitivities", parents=[common])
    p_smerit.add_argument("--target", default=None)
    p_stol = sim_sub.add_parser("tolerance", help="Run Phase A Tornado + Monte Carlo tolerance analysis", parents=[common])
    p_stol.add_argument("--trials", type=int, default=200)
    p_stol.add_argument("--seed", type=int, default=42)
    p_stol.add_argument("--out", default=None, help="Write full tolerance payload (incl. scatter samples) to file")
    p_scam = sim_sub.add_parser("camera", help="Simulate camera frame (metrics to stdout, image to --out)", parents=[common])
    p_scam.add_argument("--engine", choices=("gaussian", "diffraction"), default="gaussian")
    p_scam.add_argument("--view-mode", choices=("auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi"), default="auto_roi")
    p_scam.add_argument("--grid", type=int, default=80)
    p_scam.add_argument("--seed", type=int, default=42)
    p_scam.add_argument("--target", default=None)
    p_scam.add_argument("--fov-mm", type=float, default=None)
    p_scam.add_argument("--out", default=None, help="Save 1:1 grayscale PNG to file path")
    p_scam.add_argument("--raw-out", default=None, help="Save gzipped <u2 raw ADU buffer to file path")
    p_sslm = sim_sub.add_parser("slm-export", help="Export 1:1 8-bit grayscale SLM PNG or BMP", parents=[common])
    p_sslm.add_argument("node_id")
    p_sslm.add_argument("--out", required=True)
    p_sslm.add_argument("--format", choices=("png", "bmp"), default="png")

    # triage
    p_tri = sub.add_parser("triage", help="Run 4-tier physical alignment triage or apply SLM compensation", parents=[common])
    p_tri.add_argument("action", nargs="?", choices=("report", "compensate"), default="report")
    p_tri.add_argument("--slm", default=None, help="SLM node_id (for compensate)")
    p_tri.add_argument("--target", default=None, help="Target node_id")
    p_tri.add_argument("--expected-revision", type=int, default=None, help="Optimistic concurrency lock (for compensate)")

    # eval (C_toolbox pluggable read-only evaluators, T1-T4)
    p_eval = sub.add_parser("eval", help="Pluggable read-only evaluator toolbox (list, run, selftest, register, unregister)", parents=[common])
    eval_sub = p_eval.add_subparsers(dest="eval_cmd", required=True)
    eval_sub.add_parser("list", help="List built-in and registered pluggable evaluators", parents=[common])
    p_erun = eval_sub.add_parser("run", help="Run a read-only evaluator against active bench snapshot", parents=[common])
    p_erun.add_argument("evaluator", help="Built-in name, registered name, `.py` file path, or `module:attr`")
    p_erun.add_argument("--params", default=None, help="JSON object of evaluator parameters")
    p_erun.add_argument("--gate", action="store_true", help="Exit 2 if passed is not True (rejects non-deterministic evaluators)")
    p_erun.add_argument("--out", default=None, help="Save full JSON evaluation envelope to file")
    p_est = eval_sub.add_parser("selftest", help="Verify evaluator read-only isolation, schema, and determinism", parents=[common])
    p_est.add_argument("evaluator", help="Evaluator name, `.py` file path, or `module:attr`")
    p_est.add_argument("--require-selftest", action="store_true", help="Fail if custom selftest_fn is missing")
    p_est.add_argument("--remote", action="store_true", help="Run selftest on the running OptiLab server")
    p_ereg = eval_sub.add_parser("register", help="Selftest and install a custom `.py` evaluator into project toolbox", parents=[common])
    p_ereg.add_argument("file", help="Path to Python evaluator file exposing `EVALUATOR` or `get_evaluator()`")
    p_ereg.add_argument("--overwrite", action="store_true", help="Overwrite an existing registered evaluator")
    p_eunreg = eval_sub.add_parser("unregister", help="Remove a registered evaluator from project toolbox", parents=[common])
    p_eunreg.add_argument("name", help="Registered evaluator name")

    # escalate
    p_esc = sub.add_parser("escalate", help="Manage human-in-the-loop physical adjustment banner", parents=[common])
    esc_sub = p_esc.add_subparsers(dest="esc_cmd", required=True)
    p_eraise = esc_sub.add_parser("raise", help="Show human intervention banner in browser UI", parents=[common])
    p_eraise.add_argument("--title", required=True)
    p_eraise.add_argument("--reason", required=True)
    p_eraise.add_argument("--node", default=None)
    p_eraise.add_argument("--knob", default="")
    p_eraise.add_argument("--severity", choices=("critical", "warning", "info"), default="critical")
    esc_sub.add_parser("clear", help="Clear active human intervention banner", parents=[common])
    esc_sub.add_parser("status", help="Show active human intervention banner", parents=[common])

    # hw (live hardware integration & selftest)
    p_hw = sub.add_parser("hw", help="Hardware bridge, contract selftest, closed-loop capture/calibration, and worker", parents=[common])
    hw_sub = p_hw.add_subparsers(dest="hw_cmd", required=True)
    hw_sub.add_parser("status", help="Show hardware bridge, local drivers, corrections, and sync state", parents=[common])

    p_hcfg = hw_sub.add_parser("config", help="Configure hardware mode and optional local drivers", parents=[common])
    p_hcfg.add_argument("--mode", choices=("twin_sim", "virtual_rig", "local_driver", "external_stream"), required=True)
    p_hcfg.add_argument("--rig-seed", type=int, default=2026)
    p_hcfg.add_argument("--slm-driver", default=None)
    p_hcfg.add_argument("--camera-driver", default=None)
    p_hcfg.add_argument("--slm-kwargs", default=None, help="JSON object")
    p_hcfg.add_argument("--camera-kwargs", default=None, help="JSON object")

    p_hst = hw_sub.add_parser("selftest", help="Run executable SLM/Camera hardware contract verifier", parents=[common])
    p_hst.add_argument("--slm", default=None, help="SLM driver spec (e.g. mock, slmsuite_hamamatsu, mod:factory)")
    p_hst.add_argument("--camera", default=None, help="Camera driver spec (e.g. mock, slmsuite_mindvision, mod:factory)")
    p_hst.add_argument("--slm-kwargs", default=None, help="JSON object")
    p_hst.add_argument("--camera-kwargs", default=None, help="JSON object")
    p_hst.add_argument("--live-smoke", action="store_true", help="Run coupled SLM grating tilt -> camera sync smoke test")
    p_hst.add_argument("--tilt-mrad", type=float, default=2.0)
    p_hst.add_argument("--roi", default=None, help="Signal ROI 'x0,y0,w,h' for live smoke test")
    p_hst.add_argument("--remote", action="store_true", help="Execute selftest on the running server via HTTP")

    p_hcorr = hw_sub.add_parser("slm-correction", help="Load or clear SLM static base correction BMP / v_2pi", parents=[common])
    p_hcorr.add_argument("node_id")
    p_hcorr.add_argument("--bmp", default=None)
    p_hcorr.add_argument("--v-2pi", type=int, default=None)
    p_hcorr.add_argument("--label", default=None)
    p_hcorr.add_argument("--clear", action="store_true")

    p_hcam = hw_sub.add_parser("camera-config", help="Configure local_driver camera exposure/gain/ROI/frames", parents=[common])
    p_hcam.add_argument("--node", default=None)
    p_hcam.add_argument("--exposure-ms", type=float, default=None)
    p_hcam.add_argument("--analog-gain", type=float, default=None)
    p_hcam.add_argument("--digital-gain", type=float, default=None)
    p_hcam.add_argument("--roi", default=None, help="x0,y0,w,h")
    p_hcam.add_argument("--clear-roi", action="store_true")
    p_hcam.add_argument("--frames", type=int, default=None)

    p_hae = hw_sub.add_parser("auto-expose", help="Run ROI-aware safe auto-exposure (exits 3 on SaturationError)", parents=[common])
    p_hae.add_argument("--node", default=None)
    p_hae.add_argument("--roi", default=None, help="Signal ROI 'x0,y0,w,h'")
    p_hae.add_argument("--initial-ms", type=float, default=None)
    p_hae.add_argument("--min-ms", type=float, default=0.001)
    p_hae.add_argument("--max-ms", type=float, default=100.0)
    p_hae.add_argument("--frames", type=int, default=2)

    p_hdk = hw_sub.add_parser("dark-frame", help="Capture or clear dark frame at current exposure/gain", parents=[common])
    p_hdk.add_argument("--node", default=None)
    p_hdk.add_argument("--frames", type=int, default=5)
    p_hdk.add_argument("--clear", action="store_true")

    p_hnpz = hw_sub.add_parser("load-npz", help="Load setup.npz Fourier & wavefront calibration archive", parents=[common])
    p_hnpz.add_argument("path")
    p_hnpz.add_argument("--slm", default=None)
    p_hnpz.add_argument("--sync-params", action="store_true")

    p_hcap = hw_sub.add_parser("capture", help="Capture frame from active hardware bridge", parents=[common])
    p_hcap.add_argument("--engine", choices=("gaussian", "diffraction"), default="gaussian")
    p_hcap.add_argument("--view-mode", choices=("auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi"), default="auto_roi")
    p_hcap.add_argument("--grid", type=int, default=80)
    p_hcap.add_argument("--target", default=None)
    p_hcap.add_argument("--out", default=None, help="Save PNG frame to file path")
    p_hcap.add_argument("--raw-out", default=None, help="Save gzipped <u2 raw ADU buffer to file path")

    p_hcal = hw_sub.add_parser("calibrate-probes", help="Run 5-frame SLM-Cam phase diversity probe calibration", parents=[common])
    p_hcal.add_argument("--slm", default=None)
    p_hcal.add_argument("--camera", default=None)
    p_hcal.add_argument("--infer", default=None)
    p_hcal.add_argument("--tilt-mrad", type=float, default=1.5)
    p_hcal.add_argument("--defocus-diopter", type=float, default=0.0015)
    p_hcal.add_argument("--no-commit", action="store_true")

    p_hsyn = hw_sub.add_parser("synthesize", help="Optimize SLM phase for target intensity on calibrated twin", parents=[common])
    p_hsyn.add_argument("--spec", default='{"kind":"diffraction_limited_spot"}', help="Target spec JSON")
    p_hsyn.add_argument("--slm", default=None)
    p_hsyn.add_argument("--camera", default=None)
    p_hsyn.add_argument("--steps", type=int, default=45)
    p_hsyn.add_argument("--lr", type=float, default=0.32)
    p_hsyn.add_argument("--grid", type=int, default=96)
    p_hsyn.add_argument("--no-commit", action="store_true")

    p_hwrk = hw_sub.add_parser("worker", help="Run out-of-process HardwareStreamWorker for external_stream mode", parents=[common])
    p_hwrk.add_argument("--slm", required=True, help="SLM driver spec (e.g. mock, windows_rig_driver:create_slm)")
    p_hwrk.add_argument("--camera", required=True, help="Camera driver spec (e.g. mock, windows_rig_driver:create_cam)")
    p_hwrk.add_argument("--slm-kwargs", default=None)
    p_hwrk.add_argument("--camera-kwargs", default=None)
    p_hwrk.add_argument("--slm-node", default="slm1")
    p_hwrk.add_argument("--camera-node", default="cam1")
    p_hwrk.add_argument("--frames", type=int, default=3)
    p_hwrk.add_argument("--subtract-dark", action="store_true")
    p_hwrk.add_argument("--verify-readback", action="store_true")
    p_hwrk.add_argument("--poll-interval", type=float, default=0.05)
    p_hwrk.add_argument("--once", action="store_true", help="Run one sync step and exit with receipt")

    return parser


def _dispatch(args: argparse.Namespace) -> None:
    cmd = args.command
    base_url = args.url
    as_json = bool(args.json)
    timeout = float(args.timeout)

    if cmd == "doc":
        topic = args.topic.strip().lower()
        if topic == "topics":
            _emit({"topics": list(DOC_TOPICS)}, as_json=as_json, formatter=lambda r: "\n".join(r["topics"]))
            return
        if topic == "join":
            content = render_join_markdown()
            _emit({"topic": "join", "content": content}, as_json=as_json, formatter=lambda r: r["content"])
            return
        try:
            content = get_topic_doc(topic)
        except KeyError as exc:
            raise CliExitError(EXIT_VALIDATION, str(exc)) from exc
        _emit({"topic": topic, "content": content}, as_json=as_json, formatter=lambda r: r["content"])
        return

    if cmd == "up":
        _cmd_up(args)
        return
    if cmd == "down":
        _cmd_down(args)
        return
    if cmd == "doctor":
        _cmd_doctor(args)
        return

    if cmd == "digest":
        res = _http_json(base_url, "GET", "/api/v1/session/digest", query={"target_node_id": args.target}, timeout=timeout)
        _emit(res, as_json=as_json, formatter=_fmt_digest)
        return

    if cmd == "diff":
        res = _http_json(base_url, "GET", "/api/v1/session/diff", query={"since_revision": args.since}, timeout=timeout)
        _emit(res, as_json=as_json, formatter=_fmt_diff)
        return

    if cmd == "registry":
        res = _http_json(base_url, "GET", "/api/v1/registry", timeout=timeout)
        comps = res.get("components") or []
        if args.kind:
            comps = [c for c in comps if c.get("kind") == args.kind]
            if not comps:
                raise CliExitError(EXIT_VALIDATION, f"Unknown component kind '{args.kind}'.")
        payload = {"components": comps}

        def _fmt_reg(r: dict[str, Any]) -> str:
            lines = []
            for c in r["components"]:
                ports = ",".join(p["name"] for p in (c.get("ports") or []))
                lines.append(f"- {c['kind']} [{c.get('short_tag')}]: ports=({ports}) defaults={c.get('default_params')}")
            return "\n".join(lines)

        _emit(payload, as_json=as_json, formatter=_fmt_reg)
        return

    if cmd == "show":
        scmd = args.show_cmd
        snap = _http_json(base_url, "GET", "/api/v1/session", timeout=timeout)
        proj = snap.get("project") or {}
        prov = {
            "project_id": snap.get("project_id"),
            "revision": snap.get("revision"),
            "workflow_stage": proj.get("workflow_stage"),
        }
        if scmd == "node":
            node = next((n for n in (proj.get("nodes") or []) if n.get("id") == args.node_id), None)
            if node is None:
                raise CliExitError(EXIT_VALIDATION, f"Unknown node_id '{args.node_id}'.")
            g_reports = (snap.get("gaussian_result") or {}).get("component_reports") or []
            beam_rep = next((r for r in g_reports if r.get("node_id") == args.node_id), None)
            _emit({"provenance": prov, "node": node, "beam_report": beam_rep}, as_json=True)
            return
        if scmd == "constraint":
            cons = next((c for c in (proj.get("constraints") or []) if c.get("id") == args.constraint_id), None)
            if cons is None:
                raise CliExitError(EXIT_VALIDATION, f"Unknown constraint_id '{args.constraint_id}'.")
            _emit({"provenance": prov, "constraint": cons}, as_json=True)
            return
        if scmd == "beam":
            gauss = snap.get("gaussian_result") or {}
            payload = {
                "provenance": prov,
                "segments": snap.get("segments") or [],
                "escaped_rays": snap.get("escaped_rays") or [],
                "component_reports": gauss.get("component_reports") or [],
                "warnings": gauss.get("warnings") or [],
            }
            _emit(payload, as_json=True)
            return
        if scmd == "solve":
            _emit({"provenance": prov, "solve_report": snap.get("solve_report")}, as_json=True)
            return
        if scmd == "hardware":
            _emit({"provenance": prov, "hardware_status": snap.get("hardware_status")}, as_json=True)
            return
        if scmd == "project":
            if args.out:
                out_p = Path(args.out).expanduser()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                raw_json = json.dumps(snap, ensure_ascii=False, indent=2)
                out_p.write_text(raw_json, encoding="utf-8")
                receipt = {
                    "ok": True,
                    "project_id": snap.get("project_id"),
                    "revision": snap.get("revision"),
                    "path": str(out_p.resolve()),
                    "bytes": len(raw_json.encode("utf-8")),
                }
                _emit(
                    receipt,
                    as_json=as_json,
                    formatter=lambda r: f"Exported snapshot {r['project_id']} rev={r['revision']} -> {r['path']} ({r['bytes']} bytes)",
                )
            else:
                _emit(snap, as_json=True)
            return

    if cmd == "project":
        pcmd = args.project_cmd
        if pcmd == "list":
            res = _http_json(base_url, "GET", "/api/v1/projects", timeout=timeout)
            _emit(
                res,
                as_json=as_json,
                formatter=lambda r: "\n".join(
                    f"{'*' if p.get('is_active') else ' '} {p['project_id']} — {p['name']} "
                    f"(nodes={p['node_count']}, constraints={p['constraint_count']})"
                    for p in (r.get("projects") or [])
                )
                or "(no saved projects)",
            )
            return
        if pcmd == "new":
            snap = _http_json(
                base_url, "POST", "/api/v1/projects/new", payload={"name": args.name, "template": args.template}, timeout=timeout
            )
        elif pcmd == "open":
            snap = _http_json(
                base_url, "POST", f"/api/v1/projects/{urllib.parse.quote(args.project_id)}/open", timeout=timeout
            )
        elif pcmd == "fork":
            snap = _http_json(
                base_url, "POST", "/api/v1/projects/duplicate", payload={"name": args.name}, timeout=timeout
            )
        elif pcmd == "rename":
            snap = _http_json(
                base_url, "PATCH", "/api/v1/session/project/rename", payload={"name": args.name}, timeout=timeout
            )
        elif pcmd == "delete":
            snap = _http_json(
                base_url, "DELETE", f"/api/v1/projects/{urllib.parse.quote(args.project_id)}", timeout=timeout
            )
        else:
            raise CliExitError(EXIT_VALIDATION, f"Unknown project subcommand '{pcmd}'.")
        summary = {
            "project_id": snap.get("project_id"),
            "name": (snap.get("project") or {}).get("name"),
            "revision": snap.get("revision"),
            "workflow_stage": (snap.get("project") or {}).get("workflow_stage"),
            "last_action": snap.get("last_action"),
        }
        _emit(
            summary,
            as_json=as_json,
            formatter=lambda r: f"Project {r['project_id']} ('{r['name']}') | rev={r['revision']} | stage={r['workflow_stage']} | {r['last_action']}",
        )
        return

    if cmd == "stage":
        if args.expected_revision is not None:
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/session/apply",
                payload={
                    "ops": [{"op": "set_stage", "stage": args.stage}],
                    "dry_run": False,
                    "expected_revision": args.expected_revision,
                    "include_snapshot": False,
                },
                timeout=timeout,
            )
            dig = res.get("digest") or {}
            summary = {
                "project_id": dig.get("project_id"),
                "revision": res.get("revision"),
                "workflow_stage": args.stage,
            }
        else:
            snap = _http_json(base_url, "PATCH", "/api/v1/session/stage", payload={"stage": args.stage}, timeout=timeout)
            summary = {"project_id": snap.get("project_id"), "revision": snap.get("revision"), "workflow_stage": args.stage}
        _emit(summary, as_json=as_json, formatter=lambda r: f"Stage switched to '{r['workflow_stage']}' (rev={r['revision']}).")
        return

    if cmd in ("undo", "redo"):
        snap = _http_json(base_url, "POST", f"/api/v1/session/{cmd}", timeout=timeout)
        summary = {
            "project_id": snap.get("project_id"),
            "revision": snap.get("revision"),
            "last_action": snap.get("last_action"),
            "can_undo": snap.get("can_undo"),
            "can_redo": snap.get("can_redo"),
        }
        _emit(summary, as_json=as_json, formatter=lambda r: f"{r['last_action']} (rev={r['revision']}).")
        return

    if cmd == "apply":
        if args.file:
            try:
                raw_text = Path(args.file).read_text(encoding="utf-8")
            except OSError as exc:
                raise CliExitError(EXIT_VALIDATION, f"Cannot read transaction file '{args.file}': {exc}") from exc
        elif args.stdin:
            raw_text = sys.stdin.read()
        else:
            raw_text = args.ops
        parsed = _parse_json_arg(raw_text, flag="--file/--stdin/--ops")
        if isinstance(parsed, list):
            body: dict[str, Any] = {"ops": parsed}
        elif isinstance(parsed, dict) and isinstance(parsed.get("ops"), list):
            body = dict(parsed)
        else:
            raise CliExitError(EXIT_VALIDATION, "Transaction input must be a JSON list of ops or {'ops': [...]}.")
        if args.dry_run:
            body["dry_run"] = True
        if args.expected_revision is not None:
            body["expected_revision"] = args.expected_revision
        if args.expected_project_id is not None:
            body["expected_project_id"] = args.expected_project_id
        if args.label is not None:
            body["action_label"] = args.label
        body["include_snapshot"] = False
        res = _http_json(base_url, "POST", "/api/v1/session/apply", payload=body, timeout=timeout)

        def _fmt_apply(r: dict[str, Any]) -> str:
            mode = "DRY-RUN (no state mutated)" if r.get("dry_run") else f"COMMITTED rev {r.get('base_revision')} -> {r.get('revision')}"
            parts = [f"{mode} | ops={r.get('ops_count')}"]
            if r.get("diff"):
                parts.append(_fmt_diff(r["diff"]))
            parts.append(_fmt_digest(r.get("digest") or {}))
            return "\n".join(parts)

        _emit(res, as_json=as_json, formatter=_fmt_apply)
        return

    if cmd == "sim":
        scmd = args.sim_cmd
        if scmd == "merit":
            res = _http_json(base_url, "GET", "/api/v1/session/evaluate", query={"target_node_id": args.target}, timeout=timeout)
            _emit(res, as_json=True)
            return
        if scmd == "tolerance":
            res = _http_json(
                base_url, "GET", "/api/v1/session/tolerance", query={"num_trials": args.trials, "seed": args.seed}, timeout=timeout
            )
            saved_out = None
            if args.out:
                out_p = Path(args.out).expanduser()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                saved_out = str(out_p.resolve())
            if not as_json or saved_out is not None:
                # Omit dense scatter samples for compact output
                mc = dict(res.get("monte_carlo") or {})
                mc.pop("samples", None)
                compact: dict[str, Any] = {
                    "has_beam": res.get("has_beam"),
                    "target_node_id": res.get("target_node_id"),
                    "monte_carlo": mc,
                    "top_tornado": (res.get("tornado") or [])[:5],
                }
                if saved_out is not None:
                    compact["saved_json"] = saved_out
                _emit(compact, as_json=True)
            else:
                _emit(res, as_json=True)
            return
        if scmd == "camera":
            res = _http_json(
                base_url,
                "GET",
                "/api/v1/session/camera-sim",
                query={
                    "grid_size": args.grid,
                    "seed": args.seed,
                    "view_mode": args.view_mode,
                    "custom_fov_mm": args.fov_mm,
                    "physics_engine": args.engine,
                    "target_node_id": args.target,
                },
                timeout=timeout,
            )
            saved_png = None
            saved_raw = None
            if args.out and res.get("png_url"):
                saved_png = str(_http_download(base_url, res["png_url"], Path(args.out), timeout=timeout))
            if args.raw_out and res.get("raw_url"):
                saved_raw = str(_http_download(base_url, res["raw_url"], Path(args.raw_out), timeout=timeout))
            clean = _strip_heavy_camera_arrays(res)
            if saved_png:
                clean["saved_png"] = saved_png
            if saved_raw:
                clean["saved_raw"] = saved_raw
            _emit(
                clean,
                as_json=as_json,
                formatter=lambda r: _fmt_camera_compact(r, saved_png=saved_png, saved_raw=saved_raw),
            )
            return
        if scmd == "slm-export":
            ext = args.format
            out_p = _http_download(
                base_url,
                f"/api/v1/session/slm/{urllib.parse.quote(args.node_id)}/export.{ext}",
                Path(args.out),
                timeout=timeout,
            )
            _emit({"ok": True, "node_id": args.node_id, "path": str(out_p)}, as_json=as_json, formatter=lambda r: f"Exported {r['node_id']} -> {r['path']}")
            return

    if cmd == "triage":
        if args.action == "compensate":
            if args.expected_revision is not None:
                tx_res = _http_json(
                    base_url,
                    "POST",
                    "/api/v1/session/apply",
                    payload={
                        "ops": [
                            {
                                "op": "apply_slm_compensation",
                                "slm_node_id": args.slm,
                                "target_node_id": args.target,
                            }
                        ],
                        "dry_run": False,
                        "expected_revision": args.expected_revision,
                        "include_snapshot": False,
                    },
                    timeout=timeout,
                )
                res = {
                    "applied": True,
                    "revision": tx_res.get("revision"),
                    "triage": (tx_res.get("digest") or {}).get("triage"),
                }
            else:
                snap = _http_json(
                    base_url,
                    "POST",
                    "/api/v1/session/triage/compensate",
                    payload={"slm_node_id": args.slm, "target_node_id": args.target},
                    timeout=timeout,
                )
                res = {
                    "applied": True,
                    "revision": snap.get("revision"),
                    "triage": snap.get("triage_report"),
                }
            _emit(res, as_json=True)
        else:
            res = _http_json(base_url, "GET", "/api/v1/session/triage", query={"target_node_id": args.target}, timeout=timeout)
            _emit(res, as_json=True)
        return

    if cmd == "eval":
        ecmd = args.eval_cmd
        if ecmd == "list":
            res = _http_json(base_url, "GET", "/api/v1/evals", timeout=timeout)
            _emit(res, as_json=as_json, formatter=_fmt_eval_list)
            return
        if ecmd == "run":
            params = _parse_json_arg(args.params, flag="--params") or {}
            if not isinstance(params, dict):
                raise CliExitError(EXIT_VALIDATION, "--params must be a JSON object.")
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/evals/run",
                payload={"evaluator": args.evaluator, "params": params, "as_gate": bool(args.gate)},
                timeout=timeout,
            )
            if args.out:
                out_p = Path(args.out).expanduser()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                res = dict(res, saved_json=str(out_p.resolve()))
            _emit(res, as_json=as_json, formatter=_fmt_eval_result)
            if args.gate and res.get("passed") is not True:
                raise CliExitError(
                    EXIT_VALIDATION,
                    f"Evaluator gate '{res.get('evaluator')}' failed: {res.get('summary')}",
                    detail=res,
                )
            return
        if ecmd == "selftest":
            if args.remote:
                res = _http_json(
                    base_url,
                    "POST",
                    "/api/v1/evals/selftest",
                    payload={"evaluator": args.evaluator, "require_selftest": bool(args.require_selftest)},
                    timeout=timeout,
                )
            else:
                from optilab.evals import resolve_eval_dir, selftest_evaluator

                res = selftest_evaluator(
                    args.evaluator,
                    eval_dir=resolve_eval_dir(),
                    require_selftest=bool(args.require_selftest),
                )
            _emit(res, as_json=as_json, formatter=_fmt_eval_selftest)
            if not res.get("ok"):
                raise CliExitError(EXIT_VALIDATION, res.get("summary", "Evaluator selftest failed."), detail=res)
            return
        if ecmd == "register":
            try:
                src = Path(args.file).expanduser().read_text(encoding="utf-8")
            except OSError as exc:
                raise CliExitError(EXIT_VALIDATION, f"Cannot read evaluator file '{args.file}': {exc}") from exc
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/evals/register",
                payload={"source_code": src, "overwrite": bool(args.overwrite)},
                timeout=timeout,
            )
            _emit(
                res,
                as_json=as_json,
                formatter=lambda r: (
                    f"Registered evaluator '{r['evaluator']['name']}' v{r['evaluator']['version']} "
                    f"({r['path']}) | {r['selftest']['summary']}"
                ),
            )
            return
        if ecmd == "unregister":
            res = _http_json(
                base_url,
                "DELETE",
                f"/api/v1/evals/{urllib.parse.quote(args.name)}",
                timeout=timeout,
            )
            _emit(res, as_json=as_json, formatter=lambda r: f"Unregistered evaluator '{r['name']}'.")
            return

    if cmd == "escalate":
        ecmd = args.esc_cmd
        if ecmd == "raise":
            snap = _http_json(
                base_url,
                "POST",
                "/api/v1/session/escalation",
                payload={
                    "title": args.title,
                    "reason": args.reason,
                    "node_id": args.node,
                    "knob_instruction": args.knob,
                    "severity": args.severity,
                },
                timeout=timeout,
            )
            esc = dict(snap.get("human_escalation") or {})
            esc["revision"] = snap.get("revision")
            _emit(
                esc,
                as_json=as_json,
                formatter=lambda e: (
                    f"Escalation raised [{e.get('severity')}] (rev={e.get('revision')}): "
                    f"{e.get('title')} — {e.get('knob_instruction')}"
                ),
            )
            return
        if ecmd == "clear":
            snap = _http_json(base_url, "DELETE", "/api/v1/session/escalation", timeout=timeout)
            _emit({"cleared": True, "revision": snap.get("revision")}, as_json=as_json, formatter=lambda r: f"Escalation cleared (rev={r['revision']}).")
            return
        if ecmd == "status":
            dig = _http_json(base_url, "GET", "/api/v1/session/digest", timeout=timeout)
            esc = dig.get("human_escalation")
            _emit(
                {"active": esc is not None, "escalation": esc},
                as_json=as_json,
                formatter=lambda r: (
                    f"Active escalation [{r['escalation'].get('severity')}]: {r['escalation'].get('title')}"
                    if r["active"]
                    else "No active human escalation."
                ),
            )
            return

    if cmd == "hw":
        hcmd = args.hw_cmd
        if hcmd == "status":
            res = _http_json(base_url, "GET", "/api/v1/hardware/status", timeout=timeout)
            _emit(res, as_json=True)
            return
        if hcmd == "config":
            payload = {
                "mode": args.mode,
                "rig_seed": args.rig_seed,
                "slm_driver_spec": args.slm_driver,
                "camera_driver_spec": args.camera_driver,
                "slm_driver_kwargs": _parse_json_arg(args.slm_kwargs, flag="--slm-kwargs"),
                "camera_driver_kwargs": _parse_json_arg(args.camera_kwargs, flag="--camera-kwargs"),
            }
            snap = _http_json(base_url, "POST", "/api/v1/hardware/config", payload=payload, timeout=timeout)
            hw_out = dict(snap.get("hardware_status") or {})
            hw_out["revision"] = snap.get("revision")
            _emit(hw_out, as_json=True)
            return
        if hcmd == "selftest":
            slm_kw = _parse_json_arg(args.slm_kwargs, flag="--slm-kwargs")
            cam_kw = _parse_json_arg(args.camera_kwargs, flag="--camera-kwargs")
            roi = _parse_roi_arg(args.roi)
            if args.remote or (not args.slm and not args.camera):
                res = _http_json(
                    base_url,
                    "POST",
                    "/api/v1/hardware/selftest",
                    payload={
                        "slm_driver_spec": args.slm,
                        "camera_driver_spec": args.camera,
                        "slm_driver_kwargs": slm_kw,
                        "camera_driver_kwargs": cam_kw,
                        "live_smoke": bool(args.live_smoke),
                        "smoke_tilt_mrad": float(args.tilt_mrad),
                        "smoke_roi_px": roi,
                    },
                    timeout=timeout,
                )
            else:
                from optilab.devices.selftest import selftest_from_specs

                try:
                    res = selftest_from_specs(
                        slm_spec=args.slm,
                        camera_spec=args.camera,
                        slm_kwargs=slm_kw,
                        camera_kwargs=cam_kw,
                        live_smoke=bool(args.live_smoke),
                        smoke_tilt_mrad=float(args.tilt_mrad),
                        smoke_roi_px=tuple(roi) if roi is not None else None,  # type: ignore[arg-type]
                    )
                except (ValueError, ImportError) as exc:
                    raise CliExitError(EXIT_VALIDATION, str(exc)) from exc
            _emit(res, as_json=as_json, formatter=_fmt_selftest)
            if not res.get("ok"):
                raise CliExitError(EXIT_HARDWARE, res.get("summary", "Hardware selftest failed."))
            return
        if hcmd == "slm-correction":
            snap = _http_json(
                base_url,
                "POST",
                f"/api/v1/hardware/slm/{urllib.parse.quote(args.node_id)}/correction",
                payload={
                    "bmp_path": args.bmp,
                    "v_2pi": args.v_2pi,
                    "label": args.label,
                    "clear": bool(args.clear),
                },
                timeout=timeout,
            )
            _emit(snap.get("hardware_status"), as_json=True)
            return
        if hcmd == "camera-config":
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/hardware/camera/configure",
                payload={
                    "node_id": args.node,
                    "exposure_ms": args.exposure_ms,
                    "analog_gain": args.analog_gain,
                    "digital_gain": args.digital_gain,
                    "auto_exposure": False,
                    "roi_px": _parse_roi_arg(args.roi),
                    "clear_roi": bool(args.clear_roi),
                    "frames_to_average": args.frames,
                },
                timeout=timeout,
            )
            res.pop("snapshot", None)
            _emit(res, as_json=True)
            return
        if hcmd == "auto-expose":
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/hardware/camera/auto-expose",
                payload={
                    "node_id": args.node,
                    "roi_px": _parse_roi_arg(args.roi),
                    "initial_ms": args.initial_ms,
                    "min_ms": args.min_ms,
                    "max_ms": args.max_ms,
                    "frames": args.frames,
                },
                timeout=timeout,
            )
            res.pop("snapshot", None)
            _emit(res, as_json=True)
            return
        if hcmd == "dark-frame":
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/hardware/camera/dark-frame",
                payload={"node_id": args.node, "frames": args.frames, "clear": bool(args.clear)},
                timeout=timeout,
            )
            res.pop("snapshot", None)
            _emit(res, as_json=True)
            return
        if hcmd == "load-npz":
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/hardware/calibration/load-npz",
                payload={"path": args.path, "slm_node_id": args.slm, "sync_project_params": bool(args.sync_params)},
                timeout=timeout,
            )
            res.pop("snapshot", None)
            _emit(res, as_json=True)
            return
        if hcmd == "capture":
            res = _http_json(
                base_url,
                "GET",
                "/api/v1/hardware/capture",
                query={
                    "grid_size": args.grid,
                    "view_mode": args.view_mode,
                    "physics_engine": args.engine,
                    "target_node_id": args.target,
                },
                timeout=timeout,
            )
            saved_png = None
            saved_raw = None
            if args.out and res.get("png_url"):
                saved_png = str(_http_download(base_url, res["png_url"], Path(args.out), timeout=timeout))
            if args.raw_out and res.get("raw_url"):
                saved_raw = str(_http_download(base_url, res["raw_url"], Path(args.raw_out), timeout=timeout))
            clean = _strip_heavy_camera_arrays(res)
            if saved_png:
                clean["saved_png"] = saved_png
            if saved_raw:
                clean["saved_raw"] = saved_raw
            _emit(
                clean,
                as_json=as_json,
                formatter=lambda r: _fmt_camera_compact(r, saved_png=saved_png, saved_raw=saved_raw),
            )
            return
        if hcmd == "calibrate-probes":
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/session/calibrate-probes",
                payload={
                    "slm_node_id": args.slm,
                    "camera_node_id": args.camera,
                    "infer_node_id": args.infer,
                    "probe_tilt_mrad": args.tilt_mrad,
                    "probe_defocus_diopter": args.defocus_diopter,
                    "commit": not bool(args.no_commit),
                },
                timeout=max(timeout, 120.0),
            )
            res.pop("snapshot", None)
            _emit(res, as_json=True)
            return
        if hcmd == "synthesize":
            spec = _parse_json_arg(args.spec, flag="--spec")
            if not isinstance(spec, dict):
                raise CliExitError(EXIT_VALIDATION, "--spec must be a JSON object.")
            res = _http_json(
                base_url,
                "POST",
                "/api/v1/session/synthesize-target",
                payload={
                    "target_spec": spec,
                    "slm_node_id": args.slm,
                    "camera_node_id": args.camera,
                    "steps": args.steps,
                    "lr": args.lr,
                    "grid_size": args.grid,
                    "commit": not bool(args.no_commit),
                },
                timeout=max(timeout, 180.0),
            )
            res.pop("snapshot", None)
            _emit(res, as_json=True)
            return
        if hcmd == "worker":
            from optilab.devices.adapters import (
                InMemoryMockSLMAdapter,
                create_camera_adapter,
                create_slm_adapter,
            )
            from optilab.devices.worker import HardwareStreamWorker

            slm_kw = _parse_json_arg(args.slm_kwargs, flag="--slm-kwargs") or {}
            cam_kw = _parse_json_arg(args.camera_kwargs, flag="--camera-kwargs") or {}
            try:
                slm_ad = create_slm_adapter(args.slm, **slm_kw)
                if (
                    args.camera.strip().lower() == "mock"
                    and isinstance(slm_ad, InMemoryMockSLMAdapter)
                    and "coupled_slm" not in cam_kw
                ):
                    cam_kw["coupled_slm"] = slm_ad
                cam_ad = create_camera_adapter(args.camera, **cam_kw)
            except (ValueError, ImportError) as exc:
                raise CliExitError(EXIT_VALIDATION, str(exc)) from exc

            with HardwareStreamWorker(
                slm=slm_ad,
                camera=cam_ad,
                server_url=base_url,
                slm_node_id=args.slm_node,
                camera_node_id=args.camera_node,
                frames_to_average=args.frames,
                subtract_dark=bool(args.subtract_dark),
                verify_readback=bool(args.verify_readback),
            ) as worker:
                if args.once:
                    receipt = worker.step_once(force_slm=True)
                    _emit(receipt, as_json=True)
                else:
                    worker.run_forever(poll_interval_s=args.poll_interval)
            return


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    # Apply defaults for SUPPRESSed common flags
    if not hasattr(args, "url"):
        args.url = _default_base_url()
    if not hasattr(args, "json"):
        args.json = False
    if not hasattr(args, "timeout"):
        args.timeout = 60.0

    try:
        _dispatch(args)
        return EXIT_OK
    except CliExitError as exc:
        if args.json:
            err_obj = {"ok": False, "exit_code": exc.code, "error": str(exc), "detail": exc.detail}
            print(json.dumps(err_obj, ensure_ascii=False), file=sys.stderr)
        else:
            print(f"error[{exc.code}]: {exc}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        return 130


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
