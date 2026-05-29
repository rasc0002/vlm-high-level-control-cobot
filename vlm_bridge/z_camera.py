#!/usr/bin/env python3
"""
File: camera_test.py
Author: Raphael Schmidt
Date: 2026-02-24

Purpose:
  Captures a colored point cloud and RGB image from RealSense D435.
  Displays RGB image via matplotlib first, then point cloud via Open3D.
  Close each window to proceed to the next.
"""

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from camera import RealSenseCamera
import subprocess, os
import time


def main():
    print("Initializing RealSense D435...")
    cam = RealSenseCamera()
    print("✅ Camera connected")

    print("Capturing frames...")
    color, depth = cam.capture()
    vertices, colors = cam.capture_pointcloud()
    cam.stop()

    # --- RGB image via matplotlib ---
    color_rgb = color[:, :, ::-1]  # BGR → RGB
    plt.figure(figsize=(8, 5))
    plt.title("RealSense D435 — RGB Image (close window to open point cloud)")
    plt.imshow(color_rgb)
    plt.axis('off')
    plt.tight_layout()
    plt.show()  # blocking — waits until you close the window

    # --- Point cloud via Open3D ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    colors_rgb = colors[:, ::-1] / 255.0  # BGR → RGB, normalize
    pcd.colors = o3d.utility.Vector3dVector(colors_rgb)

    print("✅ Opening 3D viewer — press Q to close")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="RealSense D435 — Point Cloud",
        width=1280,
        height=720
    )

    print("✅ Done")


if __name__ == "__main__":
    main()
