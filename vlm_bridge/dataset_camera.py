"""
File: dataset_camera.py
Author: Raphael Schmidt
Date: 2026-03-20
──────────────────────────────
DatasetCamera — drop-in replacement for RealSenseCamera that reads from a
pre-recorded dataset folder instead of a live camera.

Dataset folder structure (as saved by record_dataset.py):
  data/<session>/
    ├── color/   *.png        (BGR, lossless)
    ├── depth/   *.npy        (uint16, mm)
    ├── poses/   *.npy        (4×4 float64, optional)
    └── meta.json             (intrinsics K + dist)

Usage:
    cam = DatasetCamera("data/20260311_160223")
    color, depth = cam.capture()       # returns frame at current index
    cam.next()                         # advance to next frame
    cam.set_frame(3)                   # jump to specific frame
    cam.stop()                         # no-op, for interface compatibility
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class DatasetCamera:
    """Read color + depth frames from a pre-recorded dataset folder.

    Exposes the same interface as RealSenseCamera (.K, .dist, .capture(), .stop())
    so it can be used as a drop-in replacement without a live camera.

    Parameters
    ----------
    session_path : str | Path
        Path to the session folder containing color/, depth/, and meta.json.

    Attributes
    ----------
    K : np.ndarray
        3×3 camera intrinsic matrix loaded from meta.json.
    dist : np.ndarray
        Lens distortion coefficients loaded from meta.json.
    """

    def __init__(self, session_path: str | Path) -> None:
        self._session = Path(session_path)
        self._color_dir = self._session / "color"
        self._depth_dir = self._session / "depth"
        self._index = 0

        # Load intrinsics from meta.json
        meta_path = self._session / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No meta.json in {self._session}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.K = np.array(meta["K"], dtype=np.float64)
        self.dist = np.array(meta["dist"], dtype=np.float64)

        # Build sorted frame list
        self._color_files = sorted(self._color_dir.glob("*.png"))
        self._depth_files = sorted(self._depth_dir.glob("*.npy"))

        if not self._color_files:
            raise FileNotFoundError(f"No color frames in {self._color_dir}")
        if len(self._color_files) != len(self._depth_files):
            logger.warning(
                "Color/depth count mismatch: %d vs %d",
                len(self._color_files),
                len(self._depth_files),
            )

        logger.info(
            "DatasetCamera: %d frames from %s",
            len(self._color_files),
            self._session,
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def num_frames(self) -> int:
        """Total number of frames in the dataset."""
        return len(self._color_files)

    @property
    def current_index(self) -> int:
        """Index of the frame that will be returned by the next capture() call."""
        return self._index

    @property
    def session_name(self) -> str:
        """Name of the session folder (without parent path)."""
        return self._session.name

    # ── Frame navigation ──────────────────────────────────────────────────────

    def set_frame(self, index: int) -> None:
        """Jump to a specific frame index (clamped to valid range).

        :param index: Target frame index.
        :type index: int
        """
        self._index = max(0, min(index, self.num_frames - 1))

    def next(self) -> None:
        """Advance to the next frame, wrapping around at the end."""
        self._index = (self._index + 1) % self.num_frames

    def prev(self) -> None:
        """Go to the previous frame, wrapping around at the start."""
        self._index = (self._index - 1) % self.num_frames

    # ── Camera interface ──────────────────────────────────────────────────────

    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the color and depth arrays for the current frame index.

        If no depth file exists for the current index, a zero array is returned
        and a warning is logged.

        :returns: Tuple of (color, depth) where color is (H, W, 3) BGR uint8
            and depth is (H, W) uint16 with values in mm.
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        color = cv2.imread(str(self._color_files[self._index]))
        if color is None:
            raise RuntimeError(f"Failed to read {self._color_files[self._index]}")

        if self._index < len(self._depth_files):
            depth = np.load(str(self._depth_files[self._index]))
        else:
            logger.warning("No depth for frame %d — using zeros", self._index)
            depth = np.zeros(color.shape[:2], dtype=np.uint16)

        logger.info(
            "DatasetCamera: frame %d/%d (%s)",
            self._index,
            self.num_frames - 1,
            self._color_files[self._index].name,
        )
        return color, depth

    def stop(self) -> None:
        """No-op — kept for interface compatibility with RealSenseCamera."""

    # ── Dataset utilities ─────────────────────────────────────────────────────

    @staticmethod
    def list_sessions(base: str | Path = "data") -> list[str]:
        """Return a sorted list of valid session folder names under base.

        A folder is considered a valid session if it contains a meta.json file.

        :param base: Root directory to search for session folders.
        :type base: str | Path
        :returns: Sorted list of session folder names.
        :rtype: list[str]
        """
        base_path = Path(base)
        if not base_path.exists():
            return []
        return sorted(
            p.name for p in base_path.iterdir()
            if p.is_dir() and (p / "meta.json").exists()
        )