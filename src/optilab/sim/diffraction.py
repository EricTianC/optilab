"""PyTorch differentiable scalar wave-optics engine: Band-Limited ASM & Zernike aberrations."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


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
        amp = torch.exp(-r2 / (waist_radius_mm ** 2))
        norm = torch.sqrt(torch.sum(amp ** 2) + 1e-30)
        return (math.sqrt(power) * amp / norm).to(self.complex_dtype)


def angular_spectrum_propagate(
    u_in: torch.Tensor,
    grid: WavefieldGrid,
    distance_mm: float | torch.Tensor,
    tilt_rad: tuple[float | torch.Tensor, float | torch.Tensor] = (0.0, 0.0),
    band_limited: bool = True,
) -> torch.Tensor:
    """Differentiable Band-Limited Angular Spectrum Method (BL-ASM) free-space propagator."""
    tx, ty = tilt_rad
    tx_t = tx if isinstance(tx, torch.Tensor) else torch.tensor(tx, device=grid.device, dtype=grid.dtype)
    ty_t = ty if isinstance(ty, torch.Tensor) else torch.tensor(ty, device=grid.device, dtype=grid.dtype)
    z_t = (
        distance_mm
        if isinstance(distance_mm, torch.Tensor)
        else torch.tensor(distance_mm, device=grid.device, dtype=grid.dtype)
    )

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
) -> torch.Tensor:
    """Differentiable thin lens quadratic phase transmission with optional decenter, tilt, and aperture."""
    dx, dy = decenter_mm
    tx, ty = tilt_rad
    dx_t = dx if isinstance(dx, torch.Tensor) else torch.tensor(dx, device=grid.device, dtype=grid.dtype)
    dy_t = dy if isinstance(dy, torch.Tensor) else torch.tensor(dy, device=grid.device, dtype=grid.dtype)
    tx_t = tx if isinstance(tx, torch.Tensor) else torch.tensor(tx, device=grid.device, dtype=grid.dtype)
    ty_t = ty if isinstance(ty, torch.Tensor) else torch.tensor(ty, device=grid.device, dtype=grid.dtype)
    f_t = (
        focal_length_mm
        if isinstance(focal_length_mm, torch.Tensor)
        else torch.tensor(focal_length_mm, device=grid.device, dtype=grid.dtype)
    )

    xr = grid.X - dx_t
    yr = grid.Y - dy_t
    r2 = xr ** 2 + yr ** 2
    phase = -(math.pi / (grid.wavelength_mm * f_t)) * r2 + (2.0 * math.pi / grid.wavelength_mm) * (
        tx_t * xr + ty_t * yr
    )
    out = u * torch.exp(1j * phase)
    if aperture_radius_mm is not None and math.isfinite(aperture_radius_mm):
        ap_mask = (r2 <= aperture_radius_mm ** 2).to(grid.dtype)
        out = out * ap_mask
    return out


def zernike_basis(
    grid: WavefieldGrid,
    radius_mm: float,
    num_modes: int = 15,
) -> torch.Tensor:
    """Compute first 15 OSA/ANSI standard Zernike polynomial basis maps on the grid."""
    rho = torch.sqrt(grid.X ** 2 + grid.Y ** 2) / max(radius_mm, 1e-12)
    theta = torch.atan2(grid.Y, grid.X)
    rho2 = rho ** 2
    rho3 = rho ** 3
    rho4 = rho ** 4

    modes = [
        torch.ones_like(rho),                                      # Z0: Piston
        2.0 * rho * torch.sin(theta),                              # Z1: Tilt Y
        2.0 * rho * torch.cos(theta),                              # Z2: Tilt X
        math.sqrt(6.0) * rho2 * torch.sin(2.0 * theta),            # Z3: Oblique Astigmatism
        math.sqrt(3.0) * (2.0 * rho2 - 1.0),                       # Z4: Defocus
        math.sqrt(6.0) * rho2 * torch.cos(2.0 * theta),            # Z5: Vertical Astigmatism
        math.sqrt(8.0) * rho3 * torch.sin(3.0 * theta),            # Z6: Vertical Trefoil
        math.sqrt(8.0) * (3.0 * rho3 - 2.0 * rho) * torch.sin(theta),  # Z7: Vertical Coma
        math.sqrt(8.0) * (3.0 * rho3 - 2.0 * rho) * torch.cos(theta),  # Z8: Horizontal Coma
        math.sqrt(8.0) * rho3 * torch.cos(3.0 * theta),            # Z9: Oblique Trefoil
        math.sqrt(10.0) * rho4 * torch.sin(4.0 * theta),           # Z10: Oblique Quadrafoil
        math.sqrt(10.0) * (4.0 * rho4 - 3.0 * rho2) * torch.sin(2.0 * theta),  # Z11: Sec. Oblique Astig
        math.sqrt(5.0) * (6.0 * rho4 - 6.0 * rho2 + 1.0),          # Z12: Primary Spherical
        math.sqrt(10.0) * (4.0 * rho4 - 3.0 * rho2) * torch.cos(2.0 * theta),  # Z13: Sec. Vert. Astig
        math.sqrt(10.0) * rho4 * torch.cos(4.0 * theta),           # Z14: Vertical Quadrafoil
    ]
    return torch.stack(modes[:num_modes], dim=0)


def apply_zernike_aberration(
    u: torch.Tensor,
    grid: WavefieldGrid,
    zernike_coeffs_rad: torch.Tensor,
    radius_mm: float,
) -> torch.Tensor:
    """Apply differentiable Zernike wavefront phase aberration sum_j c_j Z_j(rho, theta)."""
    n_modes = int(zernike_coeffs_rad.shape[0])
    basis = zernike_basis(grid, radius_mm=radius_mm, num_modes=n_modes)
    phase = torch.tensordot(zernike_coeffs_rad.to(grid.dtype), basis, dims=([0], [0]))
    return u * torch.exp(1j * phase)
