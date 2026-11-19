"""Cross-platform HTTP hardware worker loop for out-of-process / remote Windows rigs.

When physical SLM and camera drivers run in a separate process (e.g., an elevated
Windows Administrator shell for ``\\\\.\\E:`` raw-volume access, or a dedicated vendor
SDK Python environment), ``HardwareStreamWorker`` bridges any ``SLMHardwareAdapter``
and ``CameraHardwareAdapter`` to an OptiLab server's ``external_stream`` endpoints
with strict ``slm_phase_revision -> settle -> flush -> multi-frame capture -> push``
synchronization.
"""

from __future__ import annotations

import base64
import time
from typing import Any
import numpy as np

from optilab.devices.contracts import (
    CameraHardwareAdapter,
    CapturedFrameBatch,
    SLMAppliedState,
    SLMHardwareAdapter,
)


class HardwareStreamWorker:
    """Synchronized poll-apply-capture-push bridge for ``external_stream`` mode."""

    def __init__(
        self,
        *,
        slm: SLMHardwareAdapter | None = None,
        camera: CameraHardwareAdapter | None = None,
        server_url: str = "http://127.0.0.1:8000",
        slm_node_id: str = "slm1",
        camera_node_id: str = "cam1",
        frames_to_average: int = 3,
        subtract_dark: bool = False,
        verify_readback: bool = False,
        http_client: Any | None = None,
    ) -> None:
        self.slm = slm
        self.camera = camera
        self.server_url = server_url.rstrip("/")
        self.slm_node_id = slm_node_id
        self.camera_node_id = camera_node_id
        self.frames_to_average = max(1, int(frames_to_average))
        self.subtract_dark = bool(subtract_dark)
        self.verify_readback = bool(verify_readback)
        self._client = http_client
        self._owns_client = False
        self._last_applied_revision: int | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.Client(base_url=self.server_url, timeout=30.0)
            self._owns_client = True
        return self._client

    def close(self) -> None:
        try:
            if self.camera is not None:
                self.camera.close()
        finally:
            try:
                if self.slm is not None:
                    self.slm.close()
            finally:
                if self._owns_client and self._client is not None:
                    self._client.close()
                    self._client = None

    def __enter__(self) -> "HardwareStreamWorker":
        if self.slm is not None:
            self.slm.open()
        if self.camera is not None:
            self.camera.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def sync_slm_once(self, *, force: bool = False) -> SLMAppliedState | None:
        """Poll native active pattern from OptiLab and apply to physical SLM if revision changed."""
        if self.slm is None:
            return None
        client = self._get_client()
        resp = client.get(
            f"/api/v1/hardware/slm/{self.slm_node_id}/active-pattern",
            params={"native": "true"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Failed to fetch active SLM pattern ({resp.status_code}): {resp.text}")
        payload = resp.json()
        rev = int(payload.get("slm_phase_revision", 1))
        if not force and self._last_applied_revision == rev:
            return None

        ny = int(payload["ny"])
        nx = int(payload["nx"])
        u8_b64 = payload.get("quantized_u8_b64")
        if isinstance(u8_b64, str) and u8_b64:
            raw = base64.b64decode(u8_b64)
            levels = np.frombuffer(raw, dtype=np.uint8).reshape((ny, nx))
        else:
            levels = np.asarray(payload["quantized_levels"], dtype=np.uint8)

        state = self.slm.set_gray_levels(
            levels,
            settle=True,
            verify_readback=self.verify_readback,
        )
        self._last_applied_revision = rev
        return state

    def capture_and_push_once(self) -> tuple[CapturedFrameBatch, dict[str, Any]]:
        """Capture averaged frame batch from physical camera and push to OptiLab."""
        if self.camera is None:
            raise RuntimeError("No camera adapter attached to HardwareStreamWorker.")
        batch = self.camera.capture(
            frames=self.frames_to_average,
            flush_first=True,
            subtract_dark=self.subtract_dark,
            applied_slm_revision=self._last_applied_revision,
        )
        h, w = batch.adu_u16.shape
        raw_b64 = base64.b64encode(batch.adu_u16.astype("<u2", copy=False).tobytes(order="C")).decode("ascii")
        body: dict[str, Any] = {
            "width": int(w),
            "height": int(h),
            "bit_depth": int(batch.bit_depth),
            "adu_u16_b64": raw_b64,
            "exposure_ms": float(batch.exposure_ms),
            "applied_slm_revision": self._last_applied_revision,
            "frames_averaged": int(batch.frames_averaged),
            "raw_peak_adu": int(batch.raw_peak_adu),
            "temporal_noise_std": float(batch.temporal_noise_median),
            "analog_gain": float(batch.analog_gain),
            "roi_px": list(batch.roi_px) if batch.roi_px is not None else None,
            "dark_subtracted": bool(batch.dark_subtracted),
        }
        client = self._get_client()
        resp = client.post(
            f"/api/v1/hardware/camera/{self.camera_node_id}/push-frame",
            json=body,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Failed to push camera frame ({resp.status_code}): {resp.text}")
        return batch, resp.json()

    def step_once(self, *, force_slm: bool = False) -> dict[str, Any]:
        """Run one synchronized SLM-update -> settle -> camera-flush-capture -> push cycle."""
        slm_state = self.sync_slm_once(force=force_slm)
        batch, snap = self.capture_and_push_once()
        return {
            "slm_updated": slm_state is not None,
            "slm_state": slm_state.to_dict() if slm_state is not None else None,
            "applied_slm_revision": self._last_applied_revision,
            "capture": batch.to_summary_dict(),
            "session_revision": snap.get("revision"),
        }

    def run_forever(self, *, poll_interval_s: float = 0.05, max_steps: int | None = None) -> None:
        """Continuously synchronize SLM patterns and push camera frames."""
        step = 0
        while max_steps is None or step < max_steps:
            self.step_once(force_slm=(step == 0))
            step += 1
            if max_steps is None or step < max_steps:
                time.sleep(max(0.0, float(poll_interval_s)))
