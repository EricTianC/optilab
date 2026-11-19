"""SLM device abstraction: PhaseLayer stack, programmable set_phase(), synthesis, and PNG export."""

from __future__ import annotations

import copy
import math
import struct
from typing import Any, Callable, Literal
import uuid
import zlib
import numpy as np

from optilab.devices.contracts import decode_grayscale_bmp, encode_grayscale_bmp


SLMGeometryMode = Literal["transmissive", "reflective"]
SLMModulationMode = Literal["phase", "amplitude"]
PhaseLayerKind = Literal["grating", "lens", "zernike", "vortex", "custom"]


def _default_layer_params(kind: PhaseLayerKind) -> dict[str, Any]:
    if kind == "grating":
        return {"tx_mrad": 2.0, "ty_mrad": 0.0}
    if kind == "lens":
        return {"focal_length_mm": 500.0}
    if kind == "zernike":
        return {"radius_mm": 4.0, "coeffs_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
    if kind == "vortex":
        return {"charge": 1, "center_x_mm": 0.0, "center_y_mm": 0.0}
    return {"label": "custom_array", "phase_grid": [[0.0]]}


def make_phase_layer(
    kind: PhaseLayerKind,
    params: dict[str, Any] | None = None,
    layer_id: str | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    merged = _default_layer_params(kind)
    if params:
        merged.update(params)
    return {
        "id": layer_id or f"{kind}_{uuid.uuid4().hex[:6]}",
        "kind": kind,
        "enabled": bool(enabled),
        "params": merged,
    }


def _resize_2d_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.astype(np.float64, copy=False)
    if in_h == 1 and in_w == 1:
        return np.full((out_h, out_w), float(arr[0, 0]), dtype=np.float64)
    ys = np.linspace(0.0, max(in_h - 1, 0), out_h)
    xs = np.linspace(0.0, max(in_w - 1, 0), out_w)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    return (
        (1.0 - wy) * (1.0 - wx) * arr[y0[:, None], x0[None, :]]
        + (1.0 - wy) * wx * arr[y0[:, None], x1[None, :]]
        + wy * (1.0 - wx) * arr[y1[:, None], x0[None, :]]
        + wy * wx * arr[y1[:, None], x1[None, :]]
    )


def _evaluate_zernike_map(
    X: np.ndarray, Y: np.ndarray, coeffs_rad: list[float], radius_mm: float
) -> np.ndarray:
    r_norm = np.sqrt(X**2 + Y**2) / max(radius_mm, 1e-6)
    theta = np.arctan2(Y, X)
    r2 = r_norm**2
    r3 = r_norm**3
    r4 = r_norm**4
    basis = [
        np.ones_like(r_norm),
        2.0 * r_norm * np.sin(theta),
        2.0 * r_norm * np.cos(theta),
        math.sqrt(6.0) * r2 * np.sin(2.0 * theta),
        math.sqrt(3.0) * (2.0 * r2 - 1.0),
        math.sqrt(6.0) * r2 * np.cos(2.0 * theta),
        math.sqrt(8.0) * r3 * np.sin(3.0 * theta),
        math.sqrt(8.0) * (3.0 * r3 - 2.0 * r_norm) * np.sin(theta),
        math.sqrt(8.0) * (3.0 * r3 - 2.0 * r_norm) * np.cos(theta),
        math.sqrt(8.0) * r3 * np.cos(3.0 * theta),
        math.sqrt(10.0) * r4 * np.sin(4.0 * theta),
        math.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.sin(2.0 * theta),
        math.sqrt(5.0) * (6.0 * r4 - 6.0 * r2 + 1.0),
        math.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.cos(2.0 * theta),
        math.sqrt(10.0) * r4 * np.cos(4.0 * theta),
    ]
    out = np.zeros_like(X, dtype=np.float64)
    for idx, c in enumerate(coeffs_rad[: len(basis)]):
        if abs(float(c)) > 0.0:
            out += float(c) * basis[idx]
    return out


def synthesize_slm_pattern(
    layers: list[dict[str, Any]],
    *,
    nx: int = 128,
    ny: int = 128,
    pixel_pitch_um: float = 8.0,
    wavelength_nm: float = 632.8,
    bit_depth: int = 8,
    max_phase_rad: float = 2.0 * math.pi,
    v_2pi: int | None = None,
    base_correction_rad: np.ndarray | None = None,
    modulation_mode: SLMModulationMode = "phase",
    geometry_mode: SLMGeometryMode = "transmissive",
    incidence_angle_rad: float = 0.0,
    include_arrays: bool = True,
    return_numpy: bool = False,
) -> dict[str, Any]:
    """Synthesize continuous PhaseLayer stack into wrapped phase/amplitude & hardware gray levels."""
    pitch_mm = max(pixel_pitch_um, 0.5) * 1e-3
    wavelength_mm = max(wavelength_nm, 1.0) * 1e-6
    k = 2.0 * math.pi / wavelength_mm
    cos_inc = max(0.2, abs(math.cos(incidence_angle_rad))) if geometry_mode == "reflective" else 1.0

    xs = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * pitch_mm * cos_inc
    ys = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * pitch_mm
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    total_field = np.zeros((ny, nx), dtype=np.float64)
    if base_correction_rad is not None:
        corr = np.asarray(base_correction_rad, dtype=np.float64)
        if corr.ndim == 2 and corr.size > 0:
            total_field += _resize_2d_bilinear(corr, ny, nx)

    effective_tx_mrad = 0.0
    effective_ty_mrad = 0.0
    effective_diopter = 0.0  # 1/f_eff in mm^-1

    for layer in layers:
        if not layer.get("enabled", True):
            continue
        kind = layer.get("kind")
        p = layer.get("params", {})
        if kind == "grating":
            tx = float(p.get("tx_mrad", 0.0))
            ty = float(p.get("ty_mrad", 0.0))
            effective_tx_mrad += tx
            effective_ty_mrad += ty
            total_field += k * ((tx * 1e-3) * X + (ty * 1e-3) * Y)
        elif kind == "lens":
            f_mm = float(p.get("focal_length_mm", 500.0))
            if abs(f_mm) >= 1e-3:
                effective_diopter += 1.0 / f_mm
                total_field += -(math.pi / (wavelength_mm * f_mm)) * (X**2 + Y**2)
        elif kind == "vortex":
            charge = float(p.get("charge", 1.0))
            cx = float(p.get("center_x_mm", 0.0))
            cy = float(p.get("center_y_mm", 0.0))
            total_field += charge * np.arctan2(Y - cy, X - cx)
        elif kind == "zernike":
            r_mm = float(p.get("radius_mm", 4.0))
            coeffs = [float(v) for v in p.get("coeffs_rad", [])]
            total_field += _evaluate_zernike_map(X, Y, coeffs, r_mm)
        elif kind == "custom":
            raw_grid = p.get("phase_grid")
            if isinstance(raw_grid, np.ndarray):
                if raw_grid.ndim == 2 and raw_grid.size > 0:
                    total_field += _resize_2d_bilinear(raw_grid.astype(np.float64, copy=False), ny, nx)
            elif isinstance(raw_grid, list) and len(raw_grid) > 0:
                arr = np.asarray(raw_grid, dtype=np.float64)
                if arr.ndim == 2 and arr.size > 0:
                    total_field += _resize_2d_bilinear(arr, ny, nx)

    b = max(2, min(16, int(round(bit_depth))))
    max_level = (1 << b) - 1
    eff_v2pi = min(int(v_2pi), max_level) if (v_2pi is not None and v_2pi > 0) else max_level

    if modulation_mode == "amplitude":
        # Map scalar field smoothly to [0, 1] transmittance/reflectance via 0.5*(1+cos) or clamp
        amp = np.clip(0.5 * (1.0 + np.cos(total_field)), 0.0, 1.0)
        wrapped = amp
        quantized = np.clip(np.round(amp * max_level), 0, max_level).astype(np.int32)
    else:
        span = max(float(max_phase_rad), 1e-4)
        wrapped = np.mod(total_field, 2.0 * math.pi)
        scaled = np.clip(wrapped / span, 0.0, 1.0)
        quantized = np.clip(np.round(scaled * eff_v2pi), 0, max_level).astype(np.int32)

    mid_row = ny // 2
    out: dict[str, Any] = {
        "nx": nx,
        "ny": ny,
        "pixel_pitch_um": float(pixel_pitch_um),
        "fov_x_mm": round(nx * pitch_mm, 4),
        "fov_y_mm": round(ny * pitch_mm, 4),
        "bit_depth": b,
        "max_level": max_level,
        "v_2pi": eff_v2pi,
        "max_phase_rad": float(max_phase_rad),
        "has_base_correction": base_correction_rad is not None,
        "modulation_mode": modulation_mode,
        "geometry_mode": geometry_mode,
        "effective_tilt_mrad": [round(effective_tx_mrad, 4), round(effective_ty_mrad, 4)],
        "effective_focal_mm": None if abs(effective_diopter) < 1e-9 else round(1.0 / effective_diopter, 3),
        "wrapped_rad": np.round(wrapped, 4).tolist() if include_arrays else None,
        "quantized_levels": quantized.tolist() if include_arrays else None,
        "slice_x": {
            "coords_mm": np.round(xs, 4).tolist(),
            "wrapped_rad": np.round(wrapped[mid_row, :], 4).tolist(),
            "unwrapped_rad": np.round(total_field[mid_row, :], 4).tolist(),
        },
    }
    if return_numpy:
        out["_unwrapped_rad"] = total_field
        out["_wrapped_rad"] = wrapped
        out["_quantized_levels"] = quantized
    return out


def encode_grayscale_png(levels: np.ndarray, bit_depth: int = 8) -> bytes:
    """Encode a 2D integer array into a standard 8-bit grayscale PNG using stdlib zlib."""
    arr = np.asarray(levels, dtype=np.float64)
    if bit_depth != 8:
        max_in = float((1 << max(2, min(16, int(bit_depth)))) - 1)
        arr = np.round((arr / max(max_in, 1.0)) * 255.0)
    u8 = np.clip(arr, 0, 255).astype(np.uint8)
    h, w = u8.shape
    raw_rows = b"".join(b"\x00" + u8[r].tobytes() for r in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class SLMDevice:
    """Programmable SLM handle for scripts, optimization loops, and Agent automation."""

    def __init__(
        self,
        node_id: str,
        node_getter: Callable[[], dict[str, Any]],
        layers_committer: Callable[[list[dict[str, Any]], str], dict[str, Any]],
        wavelength_getter: Callable[[], float] | None = None,
    ) -> None:
        self.node_id = node_id
        self._get_node = node_getter
        self._commit_layers = layers_committer
        self._get_wavelength = wavelength_getter or (lambda: 632.8)

    @property
    def layers(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._get_node().get("phase_layers", []))

    @property
    def geometry_mode(self) -> SLMGeometryMode:
        return str(self._get_node().get("geometry_mode", "transmissive"))  # type: ignore[return-value]

    @property
    def modulation_mode(self) -> SLMModulationMode:
        return str(self._get_node().get("modulation_mode", "phase"))  # type: ignore[return-value]

    def set_phase(
        self,
        phase_array: Any,
        *,
        wrap: bool = True,
        layer_id: str = "custom",
        replace: bool = True,
        label: str = "set_phase",
    ) -> np.ndarray:
        """Load a 2D NumPy array or PyTorch Tensor directly onto the SLM and sync the session."""
        if hasattr(phase_array, "detach"):
            arr = phase_array.detach().cpu().numpy()
        else:
            arr = np.asarray(phase_array, dtype=np.float64)
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError(f"phase_array must be a non-empty 2D array (got shape {arr.shape}).")
        if wrap:
            arr = np.mod(arr, 2.0 * math.pi)

        new_layer = make_phase_layer(
            "custom",
            params={"label": label, "phase_grid": np.round(arr, 5).tolist()},
            layer_id=layer_id,
            enabled=True,
        )
        if replace:
            next_layers = [new_layer]
        else:
            curr = [l for l in self.layers if l.get("id") != layer_id]
            curr.append(new_layer)
            next_layers = curr

        self._commit_layers(next_layers, f"slm.set_phase:{self.node_id}")
        return arr

    def add_layer(
        self,
        kind: PhaseLayerKind,
        params: dict[str, Any] | None = None,
        *,
        layer_id: str | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        layer = make_phase_layer(kind, params=params, layer_id=layer_id, enabled=enabled)
        curr = self.layers
        if any(l.get("id") == layer["id"] for l in curr):
            raise ValueError(f"Duplicate phase layer id '{layer['id']}'.")
        curr.append(layer)
        self._commit_layers(curr, f"slm.add_layer:{self.node_id}:{kind}")
        return layer

    def clear_layers(self) -> None:
        self._commit_layers([], f"slm.clear_layers:{self.node_id}")

    def set_layers(self, layers: list[dict[str, Any]]) -> None:
        self._commit_layers(copy.deepcopy(layers), f"slm.set_layers:{self.node_id}")

    def synthesize(
        self,
        nx: int = 128,
        ny: int = 128,
        *,
        base_correction_rad: np.ndarray | None = None,
        v_2pi: int | None = None,
        include_arrays: bool = True,
        return_numpy: bool = False,
    ) -> dict[str, Any]:
        node = self._get_node()
        p = node.get("params", {})
        return synthesize_slm_pattern(
            node.get("phase_layers", []),
            nx=nx,
            ny=ny,
            pixel_pitch_um=float(p.get("pixel_pitch_um", 8.0)),
            wavelength_nm=self._get_wavelength(),
            bit_depth=int(round(float(p.get("bit_depth", 8.0)))),
            max_phase_rad=float(p.get("max_phase_rad", 2.0 * math.pi)),
            v_2pi=v_2pi,
            base_correction_rad=base_correction_rad,
            modulation_mode=self.modulation_mode,
            geometry_mode=self.geometry_mode,
            include_arrays=include_arrays,
            return_numpy=return_numpy,
        )

    def export_png(
        self,
        width: int | None = None,
        height: int | None = None,
        *,
        base_correction_rad: np.ndarray | None = None,
        v_2pi: int | None = None,
    ) -> bytes:
        node = self._get_node()
        p = node.get("params", {})
        nx = int(width or round(float(p.get("res_x", 512))))
        ny = int(height or round(float(p.get("res_y", 512))))
        nx = max(32, min(4096, nx))
        ny = max(32, min(4096, ny))
        synth = self.synthesize(
            nx=nx,
            ny=ny,
            base_correction_rad=base_correction_rad,
            v_2pi=v_2pi,
            include_arrays=False,
            return_numpy=True,
        )
        return encode_grayscale_png(
            np.asarray(synth["_quantized_levels"], dtype=np.int32),
            bit_depth=synth["bit_depth"],
        )

    def export_bmp(
        self,
        width: int | None = None,
        height: int | None = None,
        *,
        base_correction_rad: np.ndarray | None = None,
        v_2pi: int | None = None,
    ) -> bytes:
        node = self._get_node()
        p = node.get("params", {})
        nx = int(width or round(float(p.get("res_x", 512))))
        ny = int(height or round(float(p.get("res_y", 512))))
        nx = max(32, min(4096, nx))
        ny = max(32, min(4096, ny))
        synth = self.synthesize(
            nx=nx,
            ny=ny,
            base_correction_rad=base_correction_rad,
            v_2pi=v_2pi,
            include_arrays=False,
            return_numpy=True,
        )
        return encode_grayscale_bmp(
            np.asarray(synth["_quantized_levels"], dtype=np.int32),
            bit_depth=synth["bit_depth"],
        )
