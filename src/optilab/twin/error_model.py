"""Instrument 6-DoF alignment/tolerance error modeling, Jacobian sensitivity, and Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal
import numpy as np
import torch

from optilab.sim.diffraction import WavefieldGrid


@dataclass
class InstrumentErrorSpec:
    """Stochastic alignment and manufacturing tolerance specification for an instrument."""

    node_id: str
    pos_std_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_std_mrad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    focal_rel_std: float = 0.0
    zernike_std_rad: float = 0.0
    num_zernike_modes: int = 6
    distribution: Literal["normal", "uniform"] = "normal"


@dataclass
class MonteCarloReport:
    """Statistical tolerance analysis report across Monte Carlo trials."""

    num_trials: int
    centroid_rms_mm: float
    centroid_x_mm: np.ndarray
    centroid_y_mm: np.ndarray
    spot_radius_mean_mm: float
    spot_radius_std_mm: float
    strehl_p10: float
    strehl_p50: float
    strehl_p90: float
    strehl_values: np.ndarray
    ideal_peak: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_trials": self.num_trials,
            "centroid_rms_mm": float(self.centroid_rms_mm),
            "spot_radius_mean_mm": float(self.spot_radius_mean_mm),
            "spot_radius_std_mm": float(self.spot_radius_std_mm),
            "strehl_p10": float(self.strehl_p10),
            "strehl_p50": float(self.strehl_p50),
            "strehl_p90": float(self.strehl_p90),
            "ideal_peak": float(self.ideal_peak),
        }


def compute_intensity_metrics(
    intensity: torch.Tensor,
    grid: WavefieldGrid,
    ideal_peak: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute differentiable [centroid_x_mm, centroid_y_mm, spot_radius_mm, strehl_ratio]."""
    total = torch.sum(intensity) + 1e-30
    cx = torch.sum(intensity * grid.X) / total
    cy = torch.sum(intensity * grid.Y) / total
    var_x = torch.sum(intensity * ((grid.X - cx) ** 2)) / total
    var_y = torch.sum(intensity * ((grid.Y - cy) ** 2)) / total
    # D4sigma-derived 1/e^2 equivalent spot radius w = sqrt(2 * (var_x + var_y))
    w_eff = torch.sqrt(2.0 * (var_x + var_y) + 1e-30)
    peak = torch.max(intensity)
    if ideal_peak is None:
        strehl = peak / (peak.detach() + 1e-30)
    else:
        ref = ideal_peak if isinstance(ideal_peak, torch.Tensor) else torch.tensor(ideal_peak, dtype=intensity.dtype, device=intensity.device)
        strehl = peak / (ref + 1e-30)
    return torch.stack([cx, cy, w_eff, strehl])


def compute_jacobian_sensitivity(
    optical_path_fn: Callable[[torch.Tensor], torch.Tensor],
    nominal_perturbation_vec: torch.Tensor,
    metric_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact first-order sensitivity matrix d(metrics)/d(perturbations) via autograd Jacobian."""
    vec = nominal_perturbation_vec.detach().clone().requires_grad_(True)
    jac = torch.autograd.functional.jacobian(optical_path_fn, vec)
    if isinstance(jac, tuple):
        jac = torch.stack(jac, dim=0)
    jac_np = jac.detach().cpu().numpy()
    if jac_np.ndim == 1:
        jac_np = jac_np[None, :]

    names = metric_names or [f"metric_{i}" for i in range(jac_np.shape[0])]
    out: dict[str, np.ndarray] = {"matrix": jac_np}
    for idx, name in enumerate(names[: jac_np.shape[0]]):
        out[name] = jac_np[idx]
    return out


def _sample_values(rng: np.random.Generator, std: float, distribution: str, size: int = 1) -> np.ndarray:
    if std <= 0.0:
        return np.zeros(size, dtype=np.float64)
    if distribution == "uniform":
        half_width = np.sqrt(3.0) * std
        return rng.uniform(-half_width, half_width, size=size)
    return rng.normal(0.0, std, size=size)


def run_monte_carlo_tolerance(
    optical_path_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    specs: list[InstrumentErrorSpec],
    grid: WavefieldGrid,
    num_trials: int = 64,
    seed: int = 42,
) -> MonteCarloReport:
    """Run Monte Carlo tolerance analysis over 6-DoF alignment, focal length, and Zernike errors."""
    rng = np.random.default_rng(seed)

    # Evaluate nominal (zero-error) peak intensity for Strehl ratio reference
    zero_pert: dict[str, torch.Tensor] = {}
    for spec in specs:
        zero_pert[spec.node_id] = torch.zeros(
            7 + spec.num_zernike_modes, dtype=grid.dtype, device=grid.device
        )
    with torch.no_grad():
        ideal_intensity = optical_path_fn(zero_pert)
        ideal_peak = float(torch.max(ideal_intensity).item())

    cx_list: list[float] = []
    cy_list: list[float] = []
    w_list: list[float] = []
    strehl_list: list[float] = []

    with torch.no_grad():
        for _ in range(num_trials):
            sample_dict: dict[str, torch.Tensor] = {}
            for spec in specs:
                dx = _sample_values(rng, spec.pos_std_mm[0], spec.distribution)[0]
                dy = _sample_values(rng, spec.pos_std_mm[1], spec.distribution)[0]
                dz = _sample_values(rng, spec.pos_std_mm[2], spec.distribution)[0]
                rx = _sample_values(rng, spec.rot_std_mrad[0] * 1e-3, spec.distribution)[0]
                ry = _sample_values(rng, spec.rot_std_mrad[1] * 1e-3, spec.distribution)[0]
                rz = _sample_values(rng, spec.rot_std_mrad[2] * 1e-3, spec.distribution)[0]
                df = _sample_values(rng, spec.focal_rel_std, spec.distribution)[0]
                zern = _sample_values(
                    rng, spec.zernike_std_rad, spec.distribution, size=spec.num_zernike_modes
                )
                vec = np.concatenate([[dx, dy, dz, rx, ry, rz, df], zern])
                sample_dict[spec.node_id] = torch.tensor(
                    vec, dtype=grid.dtype, device=grid.device
                )

            intensity = optical_path_fn(sample_dict)
            metrics = compute_intensity_metrics(intensity, grid, ideal_peak=ideal_peak)
            cx_list.append(float(metrics[0].item()))
            cy_list.append(float(metrics[1].item()))
            w_list.append(float(metrics[2].item()))
            strehl_list.append(float(metrics[3].item()))

    cx_arr = np.asarray(cx_list, dtype=np.float64)
    cy_arr = np.asarray(cy_list, dtype=np.float64)
    w_arr = np.asarray(w_list, dtype=np.float64)
    st_arr = np.asarray(strehl_list, dtype=np.float64)

    centroid_rms = float(np.sqrt(np.mean(cx_arr ** 2 + cy_arr ** 2)))
    p10, p50, p90 = np.percentile(st_arr, [10.0, 50.0, 90.0])

    return MonteCarloReport(
        num_trials=num_trials,
        centroid_rms_mm=centroid_rms,
        centroid_x_mm=cx_arr,
        centroid_y_mm=cy_arr,
        spot_radius_mean_mm=float(np.mean(w_arr)),
        spot_radius_std_mm=float(np.std(w_arr)),
        strehl_p10=float(p10),
        strehl_p50=float(p50),
        strehl_p90=float(p90),
        strehl_values=st_arr,
        ideal_peak=ideal_peak,
    )
