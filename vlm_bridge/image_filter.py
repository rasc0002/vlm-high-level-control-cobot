"""
File: image_filter.py
Author: Raphael Schmidt
─────────────────────
Pre-VLM image filter chain for BGR numpy images (uint8, H×W×3).

Filter chain (in order):
  1a. Background Removal (Depth) — masks pixels at/below table surface using depth
  1b. Background Removal (Color) — keeps only red/blue/green pixels via HSV mask
      stabilised with median filter
  2.  White Balance  — corrects colour cast from lab/fluorescent lighting
  3.  CLAHE          — equalises uneven lighting across the scene
  4.  Saturation Boost — enhances red/blue/green separability for the VLM
  5.  Sharpening     — crispens cylinder edges for tighter VLM bboxes

Both background removal methods can be active simultaneously —
depth removes the table/background first, color cleans up residual noise.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from vlm_client import backproject_depth_to_base_z

logger = logging.getLogger(__name__)


class ImageFilter:
    """Pre-VLM image filter chain for BGR numpy images (uint8, H×W×3).

    Parameters
    ----------
    bg_depth : bool
        Enable depth-based background removal (histogram table detection).
        Requires depth_image, K and T_base_cam passed to apply().
    bg_margin_m : float
        Keep pixels this many metres above detected table Z. Default: 0.01 m.
    bg_bin_size_m : float
        Histogram bin size for table Z detection [m]. Default: 0.002 m.
    bg_color : bool
        Enable color-based background removal — keeps only red/blue/green
        pixels using a median-stabilised HSV mask.
    bg_color_median_k : int
        Kernel size for median blur used to stabilise the color mask.
        Must be odd. Default: 5.
    bg_color_sat_min : int
        Minimum saturation for color mask [0–255]. Lower = more inclusive.
        Default: 60.
    bg_color_val_min : int
        Minimum value (brightness) for color mask [0–255]. Default: 40.
    white_balance : bool
        Enable Grey World white balance correction.
    clahe : bool
        Enable CLAHE (Contrast Limited Adaptive Histogram Equalization).
    clahe_clip : float
        CLAHE clip limit. Typical range: 1.0–4.0. Default: 2.0.
    clahe_grid : int
        CLAHE tile grid size (N×N). Typical: 4–16. Default: 8.
    saturation : bool
        Enable saturation boost in HSV space.
    saturation_scale : float
        Saturation multiplier. Typical range: 1.2–1.8. Default: 1.4.
    sharpening : bool
        Enable Unsharp Mask sharpening.
    sharpen_strength : float
        Sharpening intensity. Typical range: 1.0–2.0. Default: 1.5.
    sharpen_radius : int
        Gaussian blur radius [pixels]. Typical: 1–3. Default: 1.
    """

    def __init__(
        self,
        # Background removal — depth
        bg_depth: bool = False,
        bg_margin_m: float = 0.01,
        bg_bin_size_m: float = 0.002,
        # Background removal — color
        bg_color: bool = False,
        bg_color_median_k: int = 5,
        bg_color_sat_min: int = 60,
        bg_color_val_min: int = 40,
        # Color filters
        white_balance: bool = True,
        clahe: bool = True,
        clahe_clip: float = 2.0,
        clahe_grid: int = 8,
        saturation: bool = True,
        saturation_scale: float = 1.4,
        sharpening: bool = True,
        sharpen_strength: float = 1.5,
        sharpen_radius: int = 1,
    ) -> None:
        self.bg_depth = bg_depth
        self.bg_margin_m = bg_margin_m
        self.bg_bin_size_m = bg_bin_size_m
        self.bg_color = bg_color
        self.bg_color_median_k = bg_color_median_k
        self.bg_color_sat_min = bg_color_sat_min
        self.bg_color_val_min = bg_color_val_min
        self.white_balance = white_balance
        self.clahe = clahe
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid
        self.saturation = saturation
        self.saturation_scale = saturation_scale
        self.sharpening = sharpening
        self.sharpen_strength = sharpen_strength
        self.sharpen_radius = sharpen_radius

    # ── Public ────────────────────────────────────────────────────────────────

    def apply(
        self,
        bgr: np.ndarray,
        depth_image: np.ndarray | None = None,
        K: np.ndarray | None = None,
        T_base_cam: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply the enabled filter chain to a BGR image.

        Parameters
        ----------
        bgr : np.ndarray
            BGR uint8 image (H, W, 3).
        depth_image : np.ndarray | None
            Aligned depth uint16 (H, W) in mm — required when bg_depth is True.
        K : np.ndarray | None
            3×3 camera intrinsics — required when bg_depth is True.
        T_base_cam : np.ndarray | None
            4×4 transform camera → base_link — required when bg_depth is True.

        Returns
        -------
        np.ndarray
            Filtered BGR image, same shape and dtype as input.
        """
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            logger.warning("ImageFilter.apply: invalid input — returning original")
            return bgr

        img = bgr.copy()

        # 1a. Depth-based background removal
        if self.bg_depth:
            if depth_image is not None and K is not None and T_base_cam is not None:
                img, table_z = self._apply_bg_depth(img, depth_image, K, T_base_cam)
                logger.debug(f"BG depth: table_z={table_z:.3f}m margin={self.bg_margin_m}m")
            else:
                logger.warning("bg_depth enabled but depth_image/K/T_base_cam missing — skipping")

        # 1b. Color-based background removal
        if self.bg_color:
            img = self._apply_bg_color(img)
            logger.debug("BG color: HSV mask applied (red/green/blue)")

        # 2. White balance (only over non-black pixels)
        if self.white_balance:
            img = self._apply_white_balance(img)
            logger.debug("Applied white balance")

        # 3. CLAHE — recreate to pick up any settings changes
        if self.clahe:
            self._clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip,
                tileGridSize=(self.clahe_grid, self.clahe_grid),
            )
            img = self._apply_clahe(img)
            logger.debug("Applied CLAHE")

        # 4. Saturation boost
        if self.saturation:
            img = self._apply_saturation(img)
            logger.debug(f"Applied saturation (scale={self.saturation_scale})")

        # 5. Sharpening
        if self.sharpening:
            img = self._apply_sharpening(img)
            logger.debug(f"Applied sharpening (strength={self.sharpen_strength})")

        return img

    # ── Background removal ────────────────────────────────────────────────────

    def _apply_bg_depth(
        self,
        bgr: np.ndarray,
        depth_image: np.ndarray,
        K: np.ndarray,
        T_base_cam: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Remove background using the depth image and a detected table Z plane.

        :param bgr: Input BGR image.
        :param depth_image: Aligned uint16 depth image in mm.
        :param K: 3×3 camera intrinsic matrix.
        :param T_base_cam: 4×4 camera-to-base transform.
        :returns: (filtered BGR image, detected table Z in metres).
        :rtype: tuple[np.ndarray, float]
        """
        Z_map = backproject_depth_to_base_z(depth_image, K, T_base_cam)
        table_z = self._detect_table_z(Z_map)
        if table_z is None:
            logger.warning("Table Z detection failed — skipping depth BG removal")
            return bgr, 0.0
        threshold = table_z + self.bg_margin_m
        mask = Z_map > threshold  # True = keep (cylinder pixels)
        out = bgr.copy()
        out[~mask] = 0
        return out, table_z

    def _detect_table_z(
        self,
        Z_map: np.ndarray,
        min_count_ratio: float = 0.02,
    ) -> float | None:
        """Detect the table Z as the highest-Z significant peak in the depth histogram.

        Scans from high Z downward — the table is the highest large flat surface;
        cylinders are above (higher Z) but cover too few pixels to trigger the threshold.

        :param Z_map: Per-pixel Z values in the base frame [m], NaN for invalid pixels.
        :param min_count_ratio: Fraction of valid pixels a bin must contain to qualify.
        :returns: Table Z coordinate in metres, or None if detection fails.
        :rtype: float | None
        """
        valid_z = Z_map[~np.isnan(Z_map)]
        if len(valid_z) < 100:
            return None
        z_min, z_max = float(valid_z.min()), float(valid_z.max())
        if z_max - z_min < 0.005:
            return None

        n_bins = max(10, int((z_max - z_min) / self.bg_bin_size_m))
        counts, edges = np.histogram(valid_z, bins=n_bins)
        min_count = int(len(valid_z) * min_count_ratio)

        for i in range(len(counts) - 1, -1, -1):
            if counts[i] >= min_count:
                table_z = float((edges[i] + edges[i + 1]) / 2.0)
                logger.debug(f"Table Z={table_z:.3f}m ({counts[i]} px, min={min_count})")
                return table_z
        return None

    def _apply_bg_color(self, bgr: np.ndarray) -> np.ndarray:
        """Keep only red, green, and blue pixels using a median-stabilised HSV mask.

        Steps:

        1. Median-blur a copy to suppress highlights and noise.
        2. Compute the HSV color mask on the blurred copy.
        3. Apply the mask to the original sharp image (edges preserved).

        HSV ranges (tunable via sat_min / val_min):

        - Red  : H [0–10] ∪ [160–180]
        - Green : H [35–85]
        - Blue  : H [90–130]
        """
        k = self.bg_color_median_k
        smin = self.bg_color_sat_min
        vmin = self.bg_color_val_min

        # Step 1: median-smoothed copy for stable mask
        smoothed = cv2.medianBlur(bgr, k)
        hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)

        # Step 2: color masks (red wraps around 0/180 in OpenCV HSV)
        mask_red1 = cv2.inRange(hsv, (0, smin, vmin), (10, 255, 255))
        mask_red2 = cv2.inRange(hsv, (160, smin, vmin), (180, 255, 255))
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
        mask_green = cv2.inRange(hsv, (25, smin, vmin), (95, 255, 255))
        mask_blue = cv2.inRange(hsv, (90, smin, vmin), (130, 255, 255))
        combined = cv2.bitwise_or(mask_red, cv2.bitwise_or(mask_green, mask_blue))

        # Small dilation to recover cylinder edges lost by median blur
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.dilate(combined, kernel, iterations=1)

        # Step 3: apply mask to original sharp image
        out = bgr.copy()
        out[combined == 0] = 0
        return out

    # ── Color filters ─────────────────────────────────────────────────────────

    def _apply_white_balance(self, bgr: np.ndarray) -> np.ndarray:
        """Apply Grey World white balance correction over non-black pixels.

        :param bgr: Input BGR image.
        :returns: White-balanced BGR image.
        :rtype: np.ndarray
        """
        result = bgr.astype(np.float32)
        nonblack = np.any(bgr > 0, axis=2)
        if not np.any(nonblack):
            return bgr
        mean_b = np.mean(result[:, :, 0][nonblack])
        mean_g = np.mean(result[:, :, 1][nonblack])
        mean_r = np.mean(result[:, :, 2][nonblack])
        mean_gray = (mean_b + mean_g + mean_r) / 3.0
        if mean_b > 0:
            result[:, :, 0] *= mean_gray / mean_b
        if mean_g > 0:
            result[:, :, 1] *= mean_gray / mean_g
        if mean_r > 0:
            result[:, :, 2] *= mean_gray / mean_r
        return np.clip(result, 0, 255).astype(np.uint8)

    def _apply_clahe(self, bgr: np.ndarray) -> np.ndarray:
        """Apply CLAHE equalisation to the L channel in LAB colour space.

        :param bgr: Input BGR image.
        :returns: Contrast-equalised BGR image.
        :rtype: np.ndarray
        """
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)

    def _apply_saturation(self, bgr: np.ndarray) -> np.ndarray:
        """Boost saturation in HSV colour space.

        :param bgr: Input BGR image.
        :returns: Saturation-boosted BGR image.
        :rtype: np.ndarray
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * self.saturation_scale, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def _apply_sharpening(self, bgr: np.ndarray) -> np.ndarray:
        """Apply Unsharp Mask sharpening to the L channel in LAB colour space.

        :param bgr: Input BGR image.
        :returns: Sharpened BGR image.
        :rtype: np.ndarray
        """
        ksize = 2 * self.sharpen_radius + 1
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        blurred = cv2.GaussianBlur(l, (ksize, ksize), sigmaX=0)
        l_sharp = cv2.addWeighted(
            l, 1.0 + self.sharpen_strength,
            blurred, -self.sharpen_strength, 0,
        )
        return cv2.cvtColor(cv2.merge([l_sharp, a, b]), cv2.COLOR_LAB2BGR)