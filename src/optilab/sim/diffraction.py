"""PyTorch differentiable scalar wave-optics engine: BL-ASM, Zernike, and WavefrontOperator DAG primitives."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Protocol, runtime_checkable
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class WavefieldGrid:
    """2D physical spatial and spatial-frequency grid for differentiable scalar optics."""

    nx: int
    ny: int
    dx_um: float
    wavelength_nm: float
    device: str = "cpu"
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        self.dx_mm = self.dx_um * 1e-3
        self.dy_mm = self.dx_um * 1e-3
        self.wavelength_mm = self.wavelength_nm * 1e-6
        self.complex_dtype = (
            torch.complex128 if self.dtype == torch.float64 else torch.complex64
        )

        x_1d = (
            torch.arange(self.nx, device=self.device, dtype=self.dtype)
            - 0.5 * (self.nx - 1)
        ) * self.dx_mm
        y_1d = (
            torch.arange(self.ny, device=self.device, dtype=self.dtype)
            - 0.5 * (self.ny - 1)
        ) * self.dy_mm
        # Indexing 'ij' -> shape (nx, ny) where dim0 is x and dim1 is y
        self.X, self.Y = torch.meshgrid(x_1d, y_1d, indexing="ij")

        fx_1d = torch.fft.fftfreq(
            self.nx, d=self.dx_mm, device=self.device, dtype=self.dtype
        )
        fy_1d = torch.fft.fftfreq(
            self.ny, d=self.dy_mm, device=self.device, dtype=self.dtype
        )
        self.FX, self.FY = torch.meshgrid(fx_1d, fy_1d, indexing="ij")
        self.Lx_mm = self.nx * self.dx_mm
        self.Ly_mm = self.ny * self.dy_mm

    def make_gaussian_beam(
        self,
        waist_radius_mm: float,
        power: float = 1.0,
        center_mm: tuple[float, float] = (0.0, 0.0),
    ) -> torch.Tensor:
        """Create normalized 2D fundamental TEM00 Gaussian complex amplitude field."""
        cx, cy = center_mm
        r2 = (self.X - cx) ** 2 + (self.Y - cy) ** 2
        # Shift the exponent before normalization so narrow, off-grid waists do not underflow to zero.
        amp = torch.exp(-(r2 - r2.min()) / (waist_radius_mm ** 2))
        norm = torch.linalg.vector_norm(amp)
        return (math.sqrt(power) * amp / norm).to(self.complex_dtype)


def _to_tensor(val: float | torch.Tensor, grid: WavefieldGrid) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.to(device=grid.device, dtype=grid.dtype)
    return torch.tensor(val, device=grid.device, dtype=grid.dtype)


def angular_spectrum_propagate(
    u_in: torch.Tensor,
    grid: WavefieldGrid,
    distance_mm: float | torch.Tensor,
    tilt_rad: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0),
    band_limited: bool = True,
) -> torch.Tensor:
    """Differentiable Band-Limited Angular Spectrum Method (BL-ASM) free-space propagator."""
    tx, ty = tilt_rad
    tx_t = _to_tensor(tx, grid)
    ty_t = _to_tensor(ty, grid)
    z_t = _to_tensor(distance_mm, grid)

    k = 2.0 * math.pi / grid.wavelength_mm
    u = u_in
    if (
        isinstance(tx, torch.Tensor)
        or isinstance(ty, torch.Tensor)
        or abs(float(tx)) > 0.0
        or abs(float(ty)) > 0.0
    ):
        tilt_phase = k * (grid.X * torch.sin(tx_t) + grid.Y * torch.sin(ty_t))
        u = u * torch.exp(1j * tilt_phase)

    inv_lam2 = 1.0 / (grid.wavelength_mm ** 2)
    f_sq = grid.FX ** 2 + grid.FY ** 2
    evanescent_mask = (f_sq < inv_lam2).to(grid.dtype)
    kz = 2.0 * math.pi * torch.sqrt(torch.clamp(inv_lam2 - f_sq, min=0.0))

    if band_limited:
        dfx = 1.0 / grid.Lx_mm
        dfy = 1.0 / grid.Ly_mm
        abs_z = torch.abs(z_t)
        fx_lim = 1.0 / (grid.wavelength_mm * torch.sqrt((2.0 * dfx * abs_z) ** 2 + 1.0))
        fy_lim = 1.0 / (grid.wavelength_mm * torch.sqrt((2.0 * dfy * abs_z) ** 2 + 1.0))
        bl_mask = ((torch.abs(grid.FX) <= fx_lim) & (torch.abs(grid.FY) <= fy_lim)).to(grid.dtype)
        mask = evanescent_mask * bl_mask
    else:
        mask = evanescent_mask

    H = torch.exp(1j * kz * z_t) * mask
    U_freq = torch.fft.fft2(u)
    return torch.fft.ifft2(U_freq * H)


def apply_thin_lens(
    u: torch.Tensor,
    grid: WavefieldGrid,
    focal_length_mm: float | torch.Tensor,
    decenter_mm: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0),
    tilt_rad: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0),
    aperture_radius_mm: float | None = None,
    cos_incidence: float = 1.0,
) -> torch.Tensor:
    """Differentiable thin lens quadratic phase transmission with optional decenter, tilt, aperture, and astigmatism."""
    dx, dy = decenter_mm
    tx, ty = tilt_rad
    dx_t = _to_tensor(dx, grid)
    dy_t = _to_tensor(dy, grid)
    tx_t = _to_tensor(tx, grid)
    ty_t = _to_tensor(ty, grid)
    f_t = _to_tensor(focal_length_mm, grid)

    xr = grid.X - dx_t
    yr = grid.Y - dy_t
    cos_t = max(0.1, abs(float(cos_incidence)))
    ft = f_t * cos_t
    fs = f_t / cos_t
    phase = -(math.pi / grid.wavelength_mm) * ((xr ** 2) / ft + (yr ** 2) / fs) + (
        2.0 * math.pi / grid.wavelength_mm
    ) * (tx_t * xr + ty_t * yr)
    out = u * torch.exp(1j * phase)
    if aperture_radius_mm is not None and math.isfinite(aperture_radius_mm):
        ap_mask = ((xr ** 2 + yr ** 2) <= aperture_radius_mm ** 2).to(grid.dtype)
        out = out * ap_mask
    return out


def zernike_basis(
    grid: WavefieldGrid,
    radius_mm: float,
    num_modes: int = 15,
    center_mm: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0),
    X_phys: torch.Tensor | None = None,
    Y_phys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute first 15 OSA/ANSI standard Zernike polynomial basis maps on the grid."""
    cx_t = _to_tensor(center_mm[0], grid)
    cy_t = _to_tensor(center_mm[1], grid)
    dx = (grid.X if X_phys is None else X_phys) - cx_t
    dy = (grid.Y if Y_phys is None else Y_phys) - cy_t
    rho = torch.sqrt(dx ** 2 + dy ** 2 + 1e-24) / max(radius_mm, 1e-12)
    theta = torch.atan2(dy, dx)
    rho2 = rho ** 2
    rho3 = rho ** 3
    rho4 = rho ** 4

    modes = [
        torch.ones_like(rho),
        2.0 * rho * torch.sin(theta),
        2.0 * rho * torch.cos(theta),
        math.sqrt(6.0) * rho2 * torch.sin(2.0 * theta),
        math.sqrt(3.0) * (2.0 * rho2 - 1.0),
        math.sqrt(6.0) * rho2 * torch.cos(2.0 * theta),
        math.sqrt(8.0) * rho3 * torch.sin(3.0 * theta),
        math.sqrt(8.0) * (3.0 * rho3 - 2.0 * rho) * torch.sin(theta),
        math.sqrt(8.0) * (3.0 * rho3 - 2.0 * rho) * torch.cos(theta),
        math.sqrt(8.0) * rho3 * torch.cos(3.0 * theta),
        math.sqrt(10.0) * rho4 * torch.sin(4.0 * theta),
        math.sqrt(10.0) * (4.0 * rho4 - 3.0 * rho2) * torch.sin(2.0 * theta),
        math.sqrt(5.0) * (6.0 * rho4 - 6.0 * rho2 + 1.0),
        math.sqrt(10.0) * (4.0 * rho4 - 3.0 * rho2) * torch.cos(2.0 * theta),
        math.sqrt(10.0) * rho4 * torch.cos(4.0 * theta),
    ]
    return torch.stack(modes[:num_modes], dim=0)


def apply_zernike_aberration(
    u: torch.Tensor,
    grid: WavefieldGrid,
    zernike_coeffs_rad: torch.Tensor,
    radius_mm: float,
    X_phys: torch.Tensor | None = None,
    Y_phys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply differentiable Zernike wavefront phase aberration sum_j c_j Z_j(rho, theta)."""
    n_modes = int(zernike_coeffs_rad.shape[0])
    basis = zernike_basis(grid, radius_mm=radius_mm, num_modes=n_modes, X_phys=X_phys, Y_phys=Y_phys)
    phase = torch.tensordot(zernike_coeffs_rad.to(device=grid.device, dtype=grid.dtype), basis, dims=([0], [0]))
    return u * torch.exp(1j * phase)


def synthesize_phase_layers_torch(
    layers: list[dict[str, Any]],
    grid: WavefieldGrid,
    *,
    geometry_mode: str = "transmissive",
    incidence_angle_rad: float = 0.0,
    X_phys: torch.Tensor | None = None,
    Y_phys: torch.Tensor | None = None,
    exclude_lens: bool = False,
) -> torch.Tensor:
    """Compile a PhaseLayer stack into a differentiable PyTorch unwrapped phase map on `grid`."""
    cos_inc = max(0.2, abs(math.cos(incidence_angle_rad))) if geometry_mode == "reflective" else 1.0
    X_base = grid.X if X_phys is None else X_phys
    Y_base = grid.Y if Y_phys is None else Y_phys
    X_eff = X_base * cos_inc
    Y_eff = Y_base
    k = 2.0 * math.pi / grid.wavelength_mm
    total = torch.zeros_like(X_base, dtype=grid.dtype)
    for layer in layers:
        if not layer.get("enabled", True):
            continue
        kind = layer.get("kind")
        p = layer.get("params", {})
        if kind == "grating":
            tx = float(p.get("tx_mrad", 0.0))
            ty = float(p.get("ty_mrad", 0.0))
            total = total + k * ((tx * 1e-3) * X_eff + (ty * 1e-3) * Y_eff)
        elif kind == "lens":
            if not exclude_lens:
                f_mm = float(p.get("focal_length_mm", 500.0))
                if abs(f_mm) >= 1e-3:
                    total = total - (math.pi / (grid.wavelength_mm * f_mm)) * (X_eff ** 2 + Y_eff ** 2)
        elif kind == "vortex":
            charge = float(p.get("charge", 1.0))
            cx = float(p.get("center_x_mm", 0.0))
            cy = float(p.get("center_y_mm", 0.0))
            total = total + charge * torch.atan2(Y_eff - cy, X_eff - cx)
        elif kind == "zernike":
            r_mm = float(p.get("radius_mm", 4.0))
            coeffs = [float(v) for v in p.get("coeffs_rad", [])]
            if coeffs:
                c_t = torch.tensor(coeffs, device=grid.device, dtype=grid.dtype)
                basis = zernike_basis(grid, radius_mm=r_mm, num_modes=len(coeffs), X_phys=X_eff, Y_phys=Y_eff)
                total = total + torch.tensordot(c_t, basis, dims=([0], [0]))
        elif kind == "custom":
            raw_grid = p.get("phase_grid")
            if isinstance(raw_grid, list) and len(raw_grid) > 0:
                arr = np.asarray(raw_grid, dtype=np.float64)
                if arr.ndim == 2 and arr.size > 0:
                    # phase_grid in slm.py is (ny, nx) [row=y, col=x]; grid is (nx, ny)
                    t = torch.tensor(arr.T, device=grid.device, dtype=grid.dtype)
                    if t.shape != (grid.nx, grid.ny):
                        t = F.interpolate(
                            t.unsqueeze(0).unsqueeze(0),
                            size=(grid.nx, grid.ny),
                            mode="bilinear",
                            align_corners=False,
                        )[0, 0]
                    total = total + t
    return total


@runtime_checkable
class WavefrontOperator(Protocol):
    """Composable differentiable 2D scalar wavefront transform U_out = op(U_in, grid)."""

    def forward(self, u: torch.Tensor, grid: WavefieldGrid) -> torch.Tensor:
        ...


@dataclass
class FreeSpaceBLASMOp:
    distance_mm: float | torch.Tensor
    tilt_rad: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0)
    band_limited: bool = True

    def forward(self, u: torch.Tensor, grid: WavefieldGrid) -> torch.Tensor:
        return angular_spectrum_propagate(
            u, grid, distance_mm=self.distance_mm, tilt_rad=self.tilt_rad, band_limited=self.band_limited
        )


@dataclass
class ThinLensOp:
    focal_length_mm: float | torch.Tensor
    decenter_mm: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0)
    tilt_rad: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0)
    aperture_radius_mm: float | None = None
    cos_incidence: float = 1.0

    def forward(self, u: torch.Tensor, grid: WavefieldGrid) -> torch.Tensor:
        return apply_thin_lens(
            u,
            grid,
            focal_length_mm=self.focal_length_mm,
            decenter_mm=self.decenter_mm,
            tilt_rad=self.tilt_rad,
            aperture_radius_mm=self.aperture_radius_mm,
            cos_incidence=self.cos_incidence,
        )


@dataclass
class ApertureOp:
    radius_mm: float | None = None
    width_mm: float | None = None
    height_mm: float | None = None
    decenter_mm: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0)

    def forward(self, u: torch.Tensor, grid: WavefieldGrid) -> torch.Tensor:
        dx = _to_tensor(self.decenter_mm[0], grid)
        dy = _to_tensor(self.decenter_mm[1], grid)
        xr = grid.X - dx
        yr = grid.Y - dy
        mask = torch.ones_like(xr, dtype=grid.dtype)
        if self.radius_mm is not None and math.isfinite(self.radius_mm):
            mask = mask * ((xr ** 2 + yr ** 2) <= self.radius_mm ** 2).to(grid.dtype)
        if self.width_mm is not None and math.isfinite(self.width_mm):
            mask = mask * (torch.abs(xr) <= 0.5 * self.width_mm).to(grid.dtype)
        if self.height_mm is not None and math.isfinite(self.height_mm):
            mask = mask * (torch.abs(yr) <= 0.5 * self.height_mm).to(grid.dtype)
        return u * mask


@dataclass
class CustomWavefrontOp:
    """Arbitrary differentiable wavefront operator (callable, spatial complex mask, or Fourier filter)."""

    fn: Callable[[torch.Tensor, WavefieldGrid], torch.Tensor] | None = None
    spatial_mask: torch.Tensor | None = None
    freq_filter: torch.Tensor | None = None
    name: str = "custom_wavefront_op"

    def forward(self, u: torch.Tensor, grid: WavefieldGrid) -> torch.Tensor:
        out = u
        if self.spatial_mask is not None:
            m = self.spatial_mask.to(device=grid.device, dtype=grid.complex_dtype)
            if m.shape != (grid.nx, grid.ny):
                m_r = F.interpolate(m.real.unsqueeze(0).unsqueeze(0), size=(grid.nx, grid.ny), mode="bilinear", align_corners=False)[0, 0]
                m_i = F.interpolate(m.imag.unsqueeze(0).unsqueeze(0), size=(grid.nx, grid.ny), mode="bilinear", align_corners=False)[0, 0]
                m = torch.complex(m_r, m_i)
            out = out * m
        if self.freq_filter is not None:
            h = self.freq_filter.to(device=grid.device, dtype=grid.complex_dtype)
            out = torch.fft.ifft2(torch.fft.fft2(out) * h)
        if self.fn is not None:
            out = self.fn(out, grid)
        return out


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
    w_eff = 2.0 * torch.sqrt(torch.clamp(0.5 * (var_x + var_y), min=1e-30))
    peak = torch.max(intensity)
    if ideal_peak is None:
        strehl = peak / (total + 1e-30)
    else:
        denom = ideal_peak if isinstance(ideal_peak, torch.Tensor) else torch.tensor(float(ideal_peak), dtype=intensity.dtype, device=intensity.device)
        strehl = peak / torch.clamp(denom, min=1e-30)
    return torch.stack([cx, cy, w_eff, strehl])


def compute_autograd_jacobian(
    metrics_fn: Callable[[torch.Tensor], torch.Tensor],
    base_vec: torch.Tensor,
    metric_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact first-order sensitivity matrix d(metrics)/d(perturbations) via autograd Jacobian."""
    p = base_vec.detach().clone().requires_grad_(True)
    jac = torch.autograd.functional.jacobian(metrics_fn, p, vectorize=False)
    jac_np = jac.detach().cpu().numpy()
    names = metric_names or [f"metric_{i}" for i in range(jac_np.shape[0])]
    out: dict[str, np.ndarray] = {name: jac_np[i] for i, name in enumerate(names)}
    out["matrix"] = jac_np
    return out


def _bluestein_1d(arr: torch.Tensor, alpha: float, dim: int) -> torch.Tensor:
    """Exact 1D Chirp-Z transform sum_n arr[n] exp(-i * 0.5 * alpha * 2 * (m-c)*(n-c)) via 2N FFT."""
    n = arr.shape[dim]
    c = 0.5 * (n - 1)
    n_idx = torch.arange(n, dtype=arr.real.dtype, device=arr.device) - c
    chirp_in = torch.exp(-1j * 0.5 * alpha * (n_idx ** 2))
    m_fft = 2 * n
    k_seq = torch.zeros(m_fft, dtype=arr.dtype, device=arr.device)
    d_pos = torch.arange(n, dtype=arr.real.dtype, device=arr.device)
    k_seq[:n] = torch.exp(1j * 0.5 * alpha * (d_pos ** 2))
    k_seq[m_fft - n + 1 :] = torch.exp(
        1j * 0.5 * alpha * (torch.arange(n - 1, 0, -1, dtype=arr.real.dtype, device=arr.device) ** 2)
    )
    k_fft = torch.fft.fft(k_seq)
    if dim == 0:
        a_pad = torch.zeros((m_fft, arr.shape[1]), dtype=arr.dtype, device=arr.device)
        a_pad[:n, :] = arr * chirp_in[:, None]
        conv = torch.fft.ifft(torch.fft.fft(a_pad, dim=0) * k_fft[:, None], dim=0)[:n, :]
        return conv * chirp_in[:, None]
    a_pad = torch.zeros((arr.shape[0], m_fft), dtype=arr.dtype, device=arr.device)
    a_pad[:, :n] = arr * chirp_in[None, :]
    conv = torch.fft.ifft(torch.fft.fft(a_pad, dim=1) * k_fft[None, :], dim=1)[:, :n]
    return conv * chirp_in[None, :]


def _frft_1d_axis(
    u: torch.Tensor,
    coord_1d: torch.Tensor,
    freq_1d: torch.Tensor,
    dx_norm: float,
    dpsi: float,
    dim: int,
) -> torch.Tensor:
    """Unitary 3-regime 1D Fractional Fourier Transform along `dim` for dpsi in [0, pi]."""
    if abs(dpsi) < 1e-9:
        return u

    def _qho_1d(arr: torch.Tensor, angle: float) -> torch.Tensor:
        n_sub = 4
        sub = angle / n_sub
        v_1d = torch.exp(-1j * 0.5 * sub * (coord_1d ** 2))
        k_1d = torch.exp(-1j * (math.pi ** 2) * sub * (freq_1d ** 2))
        v_view = v_1d[:, None] if dim == 0 else v_1d[None, :]
        k_view = k_1d[:, None] if dim == 0 else k_1d[None, :]
        out = arr
        for _ in range(n_sub):
            out = v_view * torch.fft.ifft(torch.fft.fft(v_view * out, dim=dim) * k_view, dim=dim)
        return out

    if dpsi <= 0.25 * math.pi:
        return _qho_1d(u, dpsi)
    if dpsi >= 0.75 * math.pi:
        u_flip = torch.flip(u, dims=(dim,))
        return _qho_1d(u_flip, dpsi - math.pi)

    cot_a = 1.0 / math.tan(dpsi)
    csc_a = 1.0 / math.sin(dpsi)
    alpha = 2.0 * csc_a * (dx_norm ** 2)
    c_1d = torch.exp(1j * cot_a * (coord_1d ** 2))
    c_view = c_1d[:, None] if dim == 0 else c_1d[None, :]
    u_pre = u * c_view
    u_tmp = _bluestein_1d(u_pre, alpha, dim=dim)
    scale = dx_norm * math.sqrt(csc_a / math.pi)
    return u_tmp * c_view * scale


def pilot_frft_2d(
    u_norm: torch.Tensor,
    half_norm: float,
    dpsi_x: float,
    dpsi_y: float,
) -> torch.Tensor:
    """Exact separable 2D Pilot-Beam Scaled FrFT in normalized [-half_norm, +half_norm] coordinates."""
    nx, ny = u_norm.shape
    dx = (2.0 * half_norm) / nx
    dy = (2.0 * half_norm) / ny
    rdtype = u_norm.real.dtype
    x_1d = (torch.arange(nx, dtype=rdtype, device=u_norm.device) - 0.5 * (nx - 1)) * dx
    y_1d = (torch.arange(ny, dtype=rdtype, device=u_norm.device) - 0.5 * (ny - 1)) * dy
    fx_1d = torch.fft.fftfreq(nx, d=dx, dtype=rdtype, device=u_norm.device)
    fy_1d = torch.fft.fftfreq(ny, d=dy, dtype=rdtype, device=u_norm.device)

    out = _frft_1d_axis(u_norm, x_1d, fx_1d, dx, dpsi_x, dim=0)
    out = _frft_1d_axis(out, y_1d, fy_1d, dy, dpsi_y, dim=1)
    return out
