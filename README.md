# VLM-Based High-Level Control for Collaborative Pick-and-Place (UR10e)

Setup and run instructions for replicating the pipeline from
*"Vision-Language-Based High-Level Control for Collaborative Robotic Pick-and-Place Tasks"*
(Raphael Schmidt, University West).

The pipeline uses a Vision-Language Model (VLM) as a high-level semantic interface for a
UR10e cobot. A natural-language command plus a camera image is converted by the VLM into a
structured JSON task list, passed through a two-stage validation gate (semantic + feasibility),
and executed via MoveIt2.

This guide covers running on the **real UR10e robot**.

---

## 1. Hardware

| Component | Details |
| --- | --- |
| Robot | Universal Robots UR10e |
| Gripper | OnRobot RG6 — controlled via digital output 0 (RTDE) |
| Camera | Intel RealSense D435 — eye-in-hand, mounted on the tool flange |
| Objects | 3D-printed cylinders: red, blue, green |
| Containers | 3 bins, each with an ArUco marker on top (IDs 30, 31, 32) — 4 placement slots each |
| Calibration board | ChArUco 7×5, dictionary `DICT_4X4_50` (hand-eye calibration only) |
| Host PC | Windows + WSL2 (Ubuntu 24.04) |

---

## 2. Software prerequisites

Install these once on the host before anything else.

- **Windows 10/11** with **WSL2** and **Ubuntu 24.04**.
- **ROS2 Jazzy** (inside WSL2 Ubuntu) — desktop variant.
- **MoveIt2** for ROS2 Jazzy.
- **Universal Robots ROS2 driver** (`ur_robot_driver`, `ur_moveit_config`) and `ros2_control`.
- **Python 3** (ships with Ubuntu 24.04) + `python3-venv`.
- **Intel librealsense** + `pyrealsense2` for the camera, and **usbipd-win** on Windows to pass
  the USB device into WSL.

> ROS2 Jazzy, MoveIt2, and the UR driver are large installs. Follow the official ROS2 Jazzy
> and Universal Robots ROS2 driver installation guides — they are the authoritative source and
> change over time.

---

## 3. Workspace layout

The code lives in a colcon workspace. The repo **is** the `vlm_bridge` package; after cloning,
the layout is:

```
~/thesis_ws/
├── calibration/                    # CREATE + COPY here after cloning (code reads from this path)
│   └── T_ee_cam.npy
└── src/
    └── vlm_bridge/                 # <-- the cloned repo
        ├── README.md
        ├── requirements.txt
        ├── setup.py                # ROS2 package def; registers nodes as console_scripts
        ├── setup.cfg
        ├── package.xml
        ├── CMakeLists.txt
        ├── config/
        │   ├── external_control.urscript   # synced to the driver resource path (Section 4.6)
        │   └── moveitpy_ur_params.yaml
        ├── calibration/
        │   └── T_ee_cam.npy        # ships here; copied up to ~/thesis_ws/calibration/ (Section 4.7)
        ├── resource/
        ├── test/
        └── vlm_bridge/             # all pipeline source files (see Section 9)
            ├── main.py            # <-- ENTRY POINT
            ├── startup.py         # auto-starts gripper node + cloud VLM server
            ├── pipeline.py
            ├── pipeline_node.py
            ├── gui.py
            ├── camera.py
            ├── aruco_detector.py
            ├── image_filter.py
            ├── validator.py
            ├── vlm_client.py
            ├── vlm_server.py            # local Qwen backend (port 5000)
            ├── vlm_server_gemini.py     # Gemini backend (port 5001)
            ├── vlm_server_openrouter.py # OpenRouter backend (port 5002)
            ├── gripper_service_node.py
            └── ...                 # dataset + z_* test utilities
```

> `venv/`, `build/`, `install/`, and `log/` are created during setup and are **not** in the repo.

Clone the repo into `~/thesis_ws/src/` so the package ends up at `~/thesis_ws/src/vlm_bridge/`.

---

## 4. First-time setup

Do these steps once. All commands run inside the **WSL2 Ubuntu** terminal unless noted.

### 4.1 Create the workspace and clone the repo

> **All commands in this section run inside the WSL2 Ubuntu terminal**, not Windows PowerShell.
> The `~` (home) in these paths refers to your **WSL Ubuntu** home (e.g. `/home/<your-user>/`),
> accessible from Windows Explorer as `\\wsl$\Ubuntu\home\<your-user>\...`.

```bash
mkdir -p ~/thesis_ws/src
cd ~/thesis_ws/src
git clone <your-repo-url> vlm_bridge
```

The trailing `vlm_bridge` is **required** — it forces the cloned folder to be named `vlm_bridge`
regardless of the repository name on GitHub. Without it, you'd get a folder named after the
GitHub repo (e.g. `vlm-high-level-control-cobot/`) and the package path would not match what
the code expects.

After cloning, you should have **two `vlm_bridge` folders nested** — that is correct and
intentional:

```
~/thesis_ws/src/vlm_bridge/          ← the ROS2 package (setup.py, package.xml, README, etc.)
└── vlm_bridge/                      ← the Python module (main.py, pipeline.py, etc.)
```

Verify with:

```bash
ls ~/thesis_ws/src/vlm_bridge
# expected: README.md  requirements.txt  setup.py  setup.cfg  package.xml
#           CMakeLists.txt  .gitignore  config  calibration  resource  test  vlm_bridge
```

If you see those files (including the inner `vlm_bridge` folder), you're set. The calibration
file is copied to its runtime location in Section 4.7.

### 4.2 Force CycloneDDS (avoids WSL deadlocks)

Add this line to `~/.bashrc`, then restart the terminal:

```bash
echo 'export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp' >> ~/.bashrc
source ~/.bashrc
```

### 4.3 Create the Python virtual environment

The pipeline controller (camera, VLM, validation, GUI) runs in a venv that is sourced
*after* ROS2 in the same terminal.

```bash
cd ~/thesis_ws
python3 -m venv venv --system-site-packages   # --system-site-packages exposes rclpy from ROS2
source venv/bin/activate
pip install --upgrade pip
```

> `--system-site-packages` is important: the venv talks to ROS2 through `rclpy` directly
> (no HTTP bridge node), so it must see the system ROS2 Python packages.

### 4.4 Install Python dependencies

All Python dependencies are pinned in `requirements.txt` (at the repo root). Install them with:

```bash
pip install -r requirements.txt
```

The file lists **only** the packages pip needs to provide. ROS2, MoveIt2, and the UR driver are
**not** in it — they come from the apt install in Section 2. (Do not use a full `pip freeze` of
the venv: because the venv uses `--system-site-packages`, a freeze pulls in hundreds of ROS2/apt
packages that are not installable from PyPI and would break `pip install`.)

By default `requirements.txt` includes the local-VLM packages (`torch`, `transformers`, etc.),
which are large and GPU-oriented. **If you only use the Gemini or OpenRouter cloud backends, you
can delete that block from `requirements.txt`** before installing to skip the heavy download.

`tkinter` (the GUI) is not a pip package — install it from apt:

```bash
sudo apt install python3-tk
```

### 4.5 Build the workspace

```bash
cd ~/thesis_ws
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
```

Re-run `colcon build` whenever `setup.py` changes (e.g. a new node is added).

### 4.6 Sync the custom URScript

The modified URScript (custom gripper thread) lives in the package at
`config/external_control.urscript` and must be copied into the driver's system resource path.
The UR driver loads it from there at runtime (when you press Play) — the code never reads it
from the package directly, so this one `sudo cp` is all that's needed:

```bash
sudo cp ~/thesis_ws/src/vlm_bridge/config/external_control.urscript \
  /opt/ros/jazzy/share/ur_client_library/resources/external_control.urscript
```

Re-do this any time `external_control.urscript` is edited, then restart the driver and
re-press Play on the pendant.

### 4.7 Calibration file

The hand-eye transform `T_ee_cam.npy` (4×4 end-effector→camera) **must exist before any
pipeline run**. The code loads it from a fixed path at the workspace root:

```python
CALIBRATION_FILE = ~/thesis_ws/calibration/T_ee_cam.npy
```

The file ships in the repo at `config`'s sibling folder `calibration/T_ee_cam.npy` (inside the
package), so after cloning you must copy it up to the workspace-root location the code expects:

```bash
mkdir -p ~/thesis_ws/calibration
cp ~/thesis_ws/src/vlm_bridge/calibration/T_ee_cam.npy ~/thesis_ws/calibration/
```

If the camera was remounted and the transform is no longer valid, regenerate it by running the
interactive `hand_eye_calibration.py` (move the robot to 8–15 poses, press Enter at each; it
solves via `cv2.calibrateHandEye` and saves the file).

### 4.8 VLM backend + API keys

**Select the backend in `main.py`.** Near the top of `main.py` there are two stage variables —
set each to the backend you want to use:

```python
VLM_BACKEND_STAGE1 = "openrouter"  # "local" | "gemini" | "openrouter"
VLM_BACKEND_STAGE2 = "openrouter"  # "local" | "gemini" | "openrouter"
```

Available backends:

| Value | Server script | Port | Notes |
| --- | --- | --- | --- |
| `"local"` | `vlm_server.py` | 5000 | Qwen2.5-VL-7B, 4-bit quant, **GPU required**, started manually |
| `"gemini"` | `vlm_server_gemini.py` | 5001 | Gemini 2.0 Flash, auto-started, **needs API key** |
| `"openrouter"` | `vlm_server_openrouter.py` | 5002 | OpenRouter API, auto-started, **needs API key** |

**API keys** for the cloud backends are set **directly in the server files**, not as environment
variables:

- Gemini → set the key inside `vlm_server_gemini.py`
- OpenRouter → set the key inside `vlm_server_openrouter.py`

For the cloud backends (`gemini` / `openrouter`), `startup.py` launches the server automatically —
no separate terminal needed. For the **local** backend you start `vlm_server.py` yourself
(see run step 3).

---

## 5. Network setup

1. **Windows Ethernet adapter** — set a static IP:
   - IP: `192.168.1.1`
   - Subnet: `255.255.255.0`
   - Gateway: empty
2. **Enable WSL mirrored networking** — in `C:\Users\<you>\.wslconfig`:
   ```
   [wsl2]
   networkingMode=mirrored
   ```
   If changed, restart WSL from PowerShell: `wsl --shutdown`.
3. **Verify** from WSL:
   ```bash
   ip addr | grep 192.168.1.1     # WSL should show this IP
   ping 192.168.1.100             # the robot should respond
   ```
4. **Teach pendant — External Control URCap** (first time only): install
   `externalcontrol-x.x.x.urcap` (Settings → System → URCaps), restart the pendant, then under
   Installation → URCaps → External Control set **Host IP = 192.168.1.1**, **Port = 50002**.
   Create an empty program, add the External Control node, and save it.

---

## 6. Camera setup

### 6.1 Physical mounting (do this first)

The supplied hand-eye calibration (`T_ee_cam.npy`) is only valid for one specific camera
orientation. If you mount the camera any other way, the calibration is wrong and you must
re-run `hand_eye_calibration.py`. Mount it exactly as follows:

1. **Move the robot to the home position** before mounting, so the orientation references below
   are unambiguous.
2. **Mount the camera on the gripper, on the side that faces the robot base** (i.e. the camera
   sits on the base-facing side of the gripper, looking out over the workspace).
3. **Orient the camera so its cable port points to the left** — "left" as seen when you stand at
   the robot base and look outward toward the camera.

Getting this orientation right is what makes the shipped `T_ee_cam.npy` usable without redoing
calibration.

### 6.2 Connecting the camera to WSL

1. **Windows (PowerShell as Admin):** attach the RealSense D435 to WSL via usbipd
   (the project uses a helper script `realsense_attach.ps1` that finds the camera by VID:PID
   `8086:0b07` and binds it). Run this every session before using the camera.
2. **WSL:** confirm it is visible:
   ```bash
   lsusb   # should list "Intel Corp. RealSense D435"
   ```
3. **udev rules** (first time only) — install Intel's `99-realsense-libusb.rules` into
   `/etc/udev/rules.d/` and apply:
   ```bash
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
4. **Smoke test** the camera before the full pipeline:
   ```bash
   source ~/thesis_ws/venv/bin/activate
   python3 ~/thesis_ws/src/vlm_bridge/vlm_bridge/camera_test.py
   ```

---

## 7. Running the pipeline

Complete Sections 5 and 6 first. The run flow is: **start the driver → start MoveIt → run main**
(plus the local VLM server, or API keys, depending on the backend).

> Always source **ROS2 first, then the venv** in the same terminal.

### Terminal 1 — Start the driver

Check under Installation → Fieldbus on the pendant that all fieldbuses are disabled, then:

```bash
source /opt/ros/jazzy/setup.bash
source ~/thesis_ws/install/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur10e \
  robot_ip:=192.168.1.100 \
  launch_rviz:=false
```

To suppress the TF warning spam, use this variant instead:

```bash
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur10e \
  robot_ip:=192.168.1.100 \
  launch_rviz:=false \
  2>&1 | grep -v "TF_OLD_DATA\|Possible reasons"
```

**Then on the teach pendant: press ▶ Play → Robot Program.**

### Terminal 2 — Start MoveIt2

In a new terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/thesis_ws/install/setup.bash
ros2 launch ur_moveit_config ur_moveit.launch.py \
  ur_type:=ur10e \
  launch_rviz:=true
```

To suppress the warning spam, use this variant instead:

```bash
source /opt/ros/jazzy/setup.bash
source ~/thesis_ws/install/setup.bash
ros2 launch ur_moveit_config ur_moveit.launch.py \
  ur_type:=ur10e \
  launch_rviz:=true \
  2>&1 | grep -v "TF_OLD_DATA\|Possible reasons"
```

### Terminal 3 — (Local VLM only) Start the VLM server

**Skip this terminal for the gemini / openrouter backends** — they are started automatically,
you only need the API key set inside the corresponding server file (Section 4.8). This is required
**only** if a stage in `main.py` is set to `"local"`:

```bash
source ~/thesis_ws/venv/bin/activate
python3 ~/thesis_ws/src/vlm_bridge/vlm_bridge/vlm_server.py
# wait for: "Model loaded, server ready"
```

### Terminal 4 — Run main

```bash
source ~/thesis_ws/venv/bin/activate
python3 ~/thesis_ws/src/vlm_bridge/vlm_bridge/main.py
```

> `main.py` auto-starts the gripper service node and (for cloud backends) the VLM server.

---

## 8. Using it

`main.py` opens the GUI. Type a natural-language command (e.g.
*"Sort all objects by color into their matching container"*) and press Execute.

Two mode toggles in the GUI let you exercise the upstream stages safely:

- **Dry-run** — runs perception, validation, and planning, moves to the pre-grasp pose above
  the object, then returns home without grasping. Good for verifying everything except the grasp.
- **Vision-only** — stops right after validation; issues no motion at all. Good for evaluating
  the VLM and validation gate on a fixed scene.

Start in **vision-only** or **dry-run** the first time to confirm the perception/validation path
before allowing real motion.

---

## 9. Quick verification checklist

- [ ] `~/thesis_ws` built (`colcon build` succeeded) and sourced
- [ ] venv created with `--system-site-packages` and dependencies installed
- [ ] `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` exported in `~/.bashrc`
- [ ] `T_ee_cam.npy` copied to `~/thesis_ws/calibration/` (where the code reads it)
- [ ] `external_control.urscript` synced to the driver resource path
- [ ] `VLM_BACKEND_STAGE1` / `VLM_BACKEND_STAGE2` set in `main.py` (+ API key set inside the server file for cloud backends)
- [ ] Network: WSL `192.168.1.1`, robot pingable at `192.168.1.100`, URCap configured
- [ ] Camera mounted in the correct orientation (Section 6.1 — base-facing gripper side, port pointing left)
- [ ] Camera attached to WSL, `lsusb` shows the D435, `camera_test.py` passes
- [ ] Driver running + pendant on Play, MoveIt2 running, then `main.py` launched

---

## 10. Important rules & troubleshooting

- **Source order:** always source ROS2 **before** the venv, in the same terminal.
- **Start the driver before pressing Play** on the pendant, or you get a connection error.
- **Keep the driver terminal running.** If you touch the robot manually on the pendant, re-press
  ▶ Play before running again.
- **WSL IP can change after reboot** — re-verify `192.168.1.1` is present (`ip addr | grep 192.168.1.1`).
- **`colcon build` after editing `setup.py`**, then re-source `install/setup.bash`.
- **TF2 warmup:** any script creating a `PipelineNode` needs a short delay (~2 s) after the ROS2
  executor thread starts so the TF2 buffer can populate — already handled in `main.py`.

---

## 11. File reference

Pipeline source (`~/thesis_ws/src/vlm_bridge/vlm_bridge/`):

| File | Role |
| --- | --- |
| `main.py` | **Entry point.** Initialises ROS2, creates the pipeline node + executor thread, camera, detector; loads the calibration; launches the GUI. Auto-starts the gripper node and (cloud) VLM server. |
| `startup.py` | Lifecycle helpers (imported, not run directly): auto-spawns the VLM server / gripper node, health checks, clean shutdown. |
| `pipeline.py` | Full orchestration: capture → detect → mask → filter → VLM → validate → execute; slot tracking. |
| `pipeline_node.py` | All ROS2 comms: MoveIt action client, gripper services, TF2, joint states, motion primitives. |
| `gui.py` | tkinter GUI: status, log, image panel, task list, mode toggles, slot tracker. |
| `camera.py` | RealSense D435 capture (color + depth). |
| `aruco_detector.py` | ChArUco detection (calibration) and container ArUco detection (IDs 30–32). |
| `image_filter.py` | Pre-VLM background removal (depth-based and colour-based). |
| `validator.py` | Two-stage validation gate (semantic + feasibility). |
| `vlm_client.py` | HTTP client to whichever VLM server is active; back-projects detections to the base frame. |
| `vlm_server.py` / `vlm_server_gemini.py` / `vlm_server_openrouter.py` | Flask VLM backends (local / Gemini / OpenRouter). |
| `gripper_service_node.py` | Exposes `/gripper/open` and `/gripper/close` (RTDE digital output 0). Auto-started. |
| `hand_eye_calibration.py` | Standalone hand-eye calibration; writes `calibration/T_ee_cam.npy`. |
| `record_dataset.py` / `dataset_camera.py` | Record and replay offline RGB-D + pose datasets for VLM evaluation without a live robot. |
| `z_*` / `*_test.py` | Reference/debug utilities — **not** part of the live pipeline. |

Config / system:

| Path | Role |
| --- | --- |
| `~/thesis_ws/src/vlm_bridge/config/external_control.urscript` | Master URScript with the custom gripper thread (sync to the driver resource path, Section 4.6). |
| `~/thesis_ws/src/vlm_bridge/config/moveitpy_ur_params.yaml` | MoveIt parameters for the pipeline. |
| `~/thesis_ws/src/vlm_bridge/calibration/T_ee_cam.npy` | Hand-eye transform (ships here; copy to `~/thesis_ws/calibration/` — Section 4.7). |
| `~/.bashrc` | Exports `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`. |
| `C:\Users\<you>\.wslconfig` | `networkingMode=mirrored` (robot networking). |
| `/etc/udev/rules.d/99-realsense-libusb.rules` | User-level USB access for the RealSense camera. |
