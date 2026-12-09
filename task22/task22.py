"""Lab 9 - Task 2: dense disparity, post-filtering, metric depth, 3D point cloud and depth video export.

Whiteboard steps 6-10:
    6 dense disparity (StereoSGBM) -> 7 post-processing (WLS filter + median) -> 8 metric depth Z = f * B / d
    -> 9 3D point cloud (reprojectImageTo3D, .ply) -> 10 multi-view video (rectified | disparity | depth)

It reads the same stereo video as task21 and recomputes the rectification with task21's functions:
    python task22/task22.py                       # demo video built from the Middlebury Cones pair
    python task22/task22.py --video sbs.mp4       # your own side-by-side stereo video
    python task22/task22.py --synthetic           # generated stereo pair (offline, used by the tests)

The WLS filter needs opencv-contrib-python (cv2.ximgproc). Without it the script falls back to
median + speckle filtering and says so.
For a real rig, replace FOCAL_PX and BASELINE_M with the calibrated focal length and measured baseline.
"""
import argparse
import warnings
import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("task21", PROJECT_ROOT / "task21" / "task21.py")
task21 = importlib.util.module_from_spec(_spec)
sys.modules["task21"] = task21
_spec.loader.exec_module(task21)

HAS_WLS = hasattr(cv2, "ximgproc")
warnings.filterwarnings("ignore", message=".*tight_layout.*")
BLOCK = 5  # SGBM matching block size
BASELINE_M = 0.10  # assumed baseline: 10 cm
ALPHA = 0.6  # temporal smoothing weight of the newest frame


def save(figure, name):
    path = OUTPUT_DIR / name
    figure.tight_layout()
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path.name}")


class DisparityEngine:
    """StereoSGBM (+ right matcher and WLS filter when available) for one rectified rig."""

    def __init__(self, d_lo, d_hi, H1, H2, size):
        w, h = size
        self.min_disp = int(np.floor(d_lo)) - 4
        self.min_disp = max(self.min_disp, 0) if d_lo >= 0 else self.min_disp
        # search range covers the matched disparities + 40 px for objects that come closer; multiple of 16
        self.num_disp = int(np.ceil((d_hi + 40 - self.min_disp) / 16.0) * 16)
        self.left = cv2.StereoSGBM_create(
            minDisparity=self.min_disp, numDisparities=self.num_disp, blockSize=BLOCK,
            P1=8 * 3 * BLOCK ** 2,  # penalty for a disparity change of 1 between neighbours
            P2=32 * 3 * BLOCK ** 2,  # larger penalty for bigger jumps (P2 > P1)
            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        if HAS_WLS:
            self.right = cv2.ximgproc.createRightMatcher(self.left)
            self.wls = cv2.ximgproc.createDisparityWLSFilter(matcher_left=self.left)
            self.wls.setLambda(8000.0)
            self.wls.setSigmaColor(1.5)
        ones = np.full((h, w), 255, np.uint8)  # pixels inside both rectified views (no black warp border)
        region = (cv2.warpPerspective(ones, H1, size) > 0) & (cv2.warpPerspective(ones, H2, size) > 0)
        self.region = cv2.erode(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        # SGBM cannot score the first (minDisparity + numDisparities) columns: pad on the left to recover them
        self.pad = max(self.min_disp + self.num_disp, 0)
        self.cols = np.arange(w, dtype=np.float32)[None, :]

    def compute(self, left_rect, right_rect):
        gray_l = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
        pad = lambda image: cv2.copyMakeBorder(image, 0, 0, self.pad, 0, cv2.BORDER_REPLICATE)
        gl, gr = pad(gray_l), pad(gray_r)
        disp16 = self.left.compute(gl, gr)  # fixed point: disparity x 16
        raw = disp16[:, self.pad:].astype(np.float32) / 16.0
        raw_valid = (raw >= self.min_disp) & self.region & (self.cols - raw >= 0)
        if HAS_WLS:
            disp16_r = self.right.compute(gr, gl)
            filtered = self.wls.filter(disp16, pad(left_rect), disparity_map_right=disp16_r)
            filtered = filtered[:, self.pad:].astype(np.float32) / 16.0
        else:
            filtered = raw.copy()
            filtered[~raw_valid] = self.min_disp - 1
        filtered = cv2.medianBlur(filtered, 5)  # removes the remaining salt-and-pepper speckles
        valid = (filtered >= self.min_disp) & (filtered > 0) & self.region & (self.cols - filtered >= 0)
        return raw, raw_valid, filtered, valid


def disparity_to_depth(disparity, valid, focal_px):
    depth = np.full(disparity.shape, np.nan, np.float32)
    ok = valid & (disparity > 0)  # d <= 0 is invalid: no division by zero
    depth[ok] = focal_px * BASELINE_M / disparity[ok]
    return depth


def colorize(values, valid, lo, hi, colormap=cv2.COLORMAP_JET, invert=False):
    v = np.clip((np.nan_to_num(values) - lo) / (hi - lo), 0, 1)
    if invert:
        v = 1 - v
    image = cv2.applyColorMap((v * 255).astype(np.uint8), colormap)
    image[~valid] = 0
    return image


def label(image, text):
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(output, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def save_ply(path, points, colors):
    with open(path, "w") as handle:
        handle.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\n"
                     "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(points, colors):
            handle.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="side-by-side stereo video (left | right)")
    source.add_argument("--synthetic", action="store_true", help="generated stereo pair (offline)")
    parser.add_argument("--swap", action="store_true", help="the left view is in the right half of the video")
    args = parser.parse_args()
    print("--- Task 22 (Lab 9 Task 2): disparity, depth, point cloud and depth video ---")
    print(f"OpenCV {cv2.__version__} | WLS filter available: {HAS_WLS}")

    pairs, fps, gt, ball = task21.load_stereo(args)
    rect = task21.estimate_rectification(pairs, verbose=False)
    H1, H2, size = rect["H1"], rect["H2"], rect["size"]
    w, h = size
    d_match = rect["r1"][:, 0] - rect["r2"][:, 0]
    d_lo, d_hi = np.percentile(d_match, [1, 99])
    print(f"Rectification from task21: rows aligned to {np.abs(rect['r1'][:, 1] - rect['r2'][:, 1]).mean():.2f} px, "
          f"match disparities {d_lo:.1f} .. {d_hi:.1f} px")
    rectify = lambda left, right: task21.rectify(left, right, H1, H2, size)

    # Step 6: SGBM configuration
    engine = DisparityEngine(d_lo, d_hi, H1, H2, size)
    print(f"Step 6 - StereoSGBM: minDisparity = {engine.min_disp}, numDisparities = {engine.num_disp}, blockSize = {BLOCK}")

    # Step 7: raw vs filtered disparity on the last frame (object closest)
    show_frame = len(pairs) - 1
    left_r, right_r = rectify(*pairs[show_frame])
    raw, raw_valid, disparity, valid = engine.compute(left_r, right_r)
    print(f"Step 7 - frame {show_frame}: valid pixels raw SGBM {100 * raw_valid[engine.region].mean():.1f} % -> "
          f"after {'WLS + ' if HAS_WLS else ''}median {100 * valid[engine.region].mean():.1f} %")
    d_lo_c, d_hi_c = engine.min_disp, engine.min_disp + engine.num_disp - 1
    figure, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    task21.show(axes[0], left_r, f"Rectified left, frame {show_frame}")
    image = axes[1].imshow(np.where(raw_valid, raw, np.nan), cmap="jet", vmin=d_lo_c, vmax=d_hi_c)
    axes[1].set_title("Step 6: raw StereoSGBM disparity")
    axes[2].imshow(np.where(valid, disparity, np.nan), cmap="jet", vmin=d_lo_c, vmax=d_hi_c)
    axes[2].set_title(f"Step 7: after {'WLS + ' if HAS_WLS else ''}median filtering")
    for axis in axes[1:]:
        axis.axis("off")
    figure.colorbar(image, ax=axes[2], fraction=0.046, label="disparity (px), red = near")
    save(figure, "task22_disparity.png")

    # Step 8: depth
    focal_px = float(w)  # assumed focal length (px); use K[0, 0] from a calibration for a real rig
    depth = disparity_to_depth(disparity, valid, focal_px)
    print(f"Step 8 - f = {focal_px:.0f} px, B = {BASELINE_M} m -> Z = {focal_px * BASELINE_M:.1f} / d metres; "
          f"valid depth pixels {100 * np.isfinite(depth)[engine.region].mean():.1f} %, "
          f"range {np.nanpercentile(depth, 1):.2f} .. {np.nanpercentile(depth, 99):.2f} m")
    z_lo, z_hi = focal_px * BASELINE_M / d_hi_c, focal_px * BASELINE_M / max(d_lo, 1.0)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    image0 = axes[0].imshow(np.where(valid, disparity, np.nan), cmap="jet", vmin=d_lo_c, vmax=d_hi_c)
    axes[0].set_title("Disparity d (px): red = near")
    image1 = axes[1].imshow(depth, cmap="turbo_r", vmin=z_lo, vmax=z_hi)
    axes[1].set_title("Step 8: depth Z = f*B/d (red = near, white = invalid)")
    for axis in axes:
        axis.axis("off")
    figure.colorbar(image0, ax=axes[0], fraction=0.035)
    figure.colorbar(image1, ax=axes[1], fraction=0.035, label="Z (m)")
    save(figure, "task22_depth.png")

    # Step 9: point cloud with reprojectImageTo3D (Q built from the same f, B and image centre)
    Q = np.float32([[1, 0, 0, -w / 2.0], [0, 1, 0, -h / 2.0], [0, 0, 0, focal_px], [0, 0, 1.0 / BASELINE_M, 0]])
    points3d = cv2.reprojectImageTo3D(disparity, Q)
    ok3d = valid & (disparity > 0)
    print(f"Step 9 - check: max |Z(reprojectImageTo3D) - f*B/d| = "
          f"{np.nanmax(np.abs(points3d[..., 2][ok3d] - depth[ok3d])):.2e} m")
    z_cap = np.nanpercentile(depth, 98)  # drop the farthest 2 % (noisiest)
    select = ok3d & np.isfinite(points3d).all(-1) & (points3d[..., 2] < z_cap)
    points, colors = points3d[select], cv2.cvtColor(left_r, cv2.COLOR_BGR2RGB)[select]
    save_ply(OUTPUT_DIR / "task22_point_cloud.ply", points, colors)
    print(f"Saved task22_point_cloud.ply ({len(points)} points)")
    subset = np.random.RandomState(0).choice(len(points), min(20000, len(points)), replace=False)
    figure = plt.figure(figsize=(16, 6))
    for k, (elev, azim, title) in enumerate([(10, -90, "front view"), (25, -60, "oblique view: depth layers")]):
        axis = figure.add_subplot(1, 2, k + 1, projection="3d")
        axis.scatter(points[subset, 0], points[subset, 2], -points[subset, 1], c=colors[subset] / 255.0, s=0.6)
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Z depth (m)")
        axis.set_zlabel("-Y (m)")
        axis.view_init(elev, azim)
        axis.set_title(f"Step 9: 3D point cloud - {title}")
    save(figure, "task22_point_cloud.png")

    # Step 10: video  original | disparity | depth, with temporal smoothing
    raw_path = OUTPUT_DIR / "task22_depth_video.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (3 * w, h))
    previous, previous_valid, last_raw, last_gray = None, None, None, None
    flicker_raw, flicker_smooth, nearest, speed = [], [], [], []
    mid_panel = None
    for t, (left, right) in enumerate(pairs):
        start = time.time()
        lr, rr = rectify(left, right)
        _, _, d, v = engine.compute(lr, rr)
        d_new = d.copy()
        gray = cv2.GaussianBlur(cv2.cvtColor(lr, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        if previous is not None:
            both = v & previous_valid
            d[both] = ALPHA * d[both] + (1 - ALPHA) * previous[both]
            moving = cv2.dilate((np.abs(gray - last_gray) > 8).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
            static = both & ~moving  # flicker is measured on surfaces that did not move
            if static.any():
                flicker_raw.append(np.abs(d_new - last_raw)[static].mean())
                flicker_smooth.append(np.abs(d - previous)[static].mean())
        previous, previous_valid, last_raw, last_gray = d, v, d_new, gray
        z = disparity_to_depth(d, v, focal_px)
        nearest.append(np.nanpercentile(z, 2) if np.isfinite(z).any() else np.nan)
        panel = np.hstack([
            label(lr, f"Rectified left  frame {t}"),
            label(colorize(d, v, d_lo_c, d_hi_c), "Disparity (red = near)"),
            label(colorize(z, v & np.isfinite(z), z_lo, z_hi, cv2.COLORMAP_TURBO, invert=True), f"Depth  nearest Z = {nearest[-1]:.2f} m"),
        ])
        speed.append(1.0 / max(time.time() - start, 1e-6))
        writer.write(panel)
        if t == len(pairs) // 2:
            mid_panel = panel.copy()
    writer.release()
    print(f"Step 10 - processed {len(pairs)} frames at {np.mean(speed):.1f} fps | flicker on static surfaces "
          f"{np.mean(flicker_raw):.3f} -> {np.mean(flicker_smooth):.3f} px/frame after temporal smoothing")
    if shutil.which("ffmpeg"):
        h264 = OUTPUT_DIR / "task22_depth_video_h264.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path), "-vcodec", "libx264", "-preset",
                        "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(h264)], check=False)
        print(f"Saved {raw_path.name} and {h264.name} (H.264, plays in browsers)")
    else:
        print(f"Saved {raw_path.name}")
    figure, axes = plt.subplots(1, 2, figsize=(16, 3.8), gridspec_kw=dict(width_ratios=[3, 1.2]))
    task21.show(axes[0], mid_panel, f"Step 10: output video frame {len(pairs) // 2} (rectified | disparity | depth)")
    axes[1].plot(nearest, "r-")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("Z (m)")
    axes[1].set_title("Depth of the nearest object over time")
    axes[1].grid(alpha=0.3)
    save(figure, "task22_video_frame.png")

    # Extra: accuracy against the ground-truth disparity (demo data only)
    if gt is None:
        print("Ground-truth check is only available for the demo / synthetic data.")
        return
    lr0, rr0 = rectify(*pairs[0])
    _, _, d0, v0 = engine.compute(lr0, rr0)
    back = cv2.warpPerspective(np.where(v0, d0, 0).astype(np.float32), np.linalg.inv(H1), size, flags=cv2.INTER_NEAREST)
    bx, by, br, _ = ball[0]
    yy, xx = np.mgrid[0:h, 0:w]
    mask = (gt > 0) & (back > 0) & (np.hypot(xx - bx, yy - by) > br + 4)
    a, b = np.polyfit(gt[mask], back[mask], 1)
    residual = np.abs(back[mask] - (a * gt[mask] + b))
    corr = np.corrcoef(gt[mask], back[mask])[0, 1]
    print(f"Ground truth: d_ours = {a:.3f} * d_true + {b:.2f} | correlation r = {corr:.3f} | "
          f"median error {np.median(residual):.2f} px | within 2 px: {100 * (residual < 2).mean():.1f} %")
    for t in (0, len(pairs) // 2, len(pairs) - 1):
        lr_t, rr_t = rectify(*pairs[t])
        _, _, d_t, v_t = engine.compute(lr_t, rr_t)
        bx, by, br, true_d = ball[t]
        c = task21.transform(H1, np.float32([[bx, by]]))[0].astype(int)
        half = int(br) // 2
        patch, vpatch = d_t[c[1] - half:c[1] + half, c[0] - half:c[0] + half], v_t[c[1] - half:c[1] + half, c[0] - half:c[0] + half]
        measured = np.median(patch[vpatch]) if vpatch.any() else np.nan
        print(f"   ball at frame {t:>2}: true disparity {true_d:5.1f} px -> measured {measured:5.1f} px")
    figure, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    axes[0].imshow(np.where(gt > 0, gt, np.nan), cmap="jet")
    axes[0].set_title("Ground-truth disparity")
    axes[1].imshow(np.where(back > 0, back, np.nan), cmap="jet")
    axes[1].set_title("Our disparity (mapped back to the left view)")
    for axis in axes[:2]:
        axis.axis("off")
    axes[2].hexbin(gt[mask], back[mask], gridsize=60, bins="log", cmap="viridis")
    xs = np.array([gt[mask].min(), gt[mask].max()])
    axes[2].plot(xs, a * xs + b, "r-", label=f"fit, r = {corr:.3f}")
    axes[2].legend()
    axes[2].set_xlabel("true disparity (px)")
    axes[2].set_ylabel("our disparity (px)")
    axes[2].set_title("Per-pixel agreement")
    save(figure, "task22_ground_truth_check.png")


if __name__ == "__main__":
    main()
