"""Lab 9 - Task 1: stereo video ingestion, feature matching, F estimation, epipolar lines, rectification.

Whiteboard steps 1-5:
    1 video frame extraction -> 2 SIFT + FLANN + Lowe's ratio test -> 3 fundamental matrix with RANSAC
    -> 4 epipolar lines -> 5 uncalibrated stereo rectification (stereoRectifyUncalibrated + warpPerspective)

Stereo video options (pick one):
    python task21/task21.py                         # demo side-by-side (SBS) video built from the Middlebury
                                                    # "Cones" stereo pair (downloaded once, ~1 MB)
    python task21/task21.py --video sbs.mp4         # your own SBS stereo video (left | right)
    python task21/task21.py --video sbs.mp4 --swap  # ... if the LEFT view is in the right half
    python task21/task21.py --synthetic             # generated textured stereo pair (offline, used by the tests)

The demo video: a textured ball moves towards the cameras (true disparity 22 -> 70 px), and the right
camera is tilted by 1 deg pitch + 1 deg roll, so the raw pairs are NOT row-aligned and rectification has
real work to do. The rectification found here is saved to task21_rectification.npz and reused by task22.
"""
import argparse
import urllib.request
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = Path(__file__).resolve().parent
CONES_URL = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/stereomatching/datasets/cones/"

SAMPLE_EVERY = 12  # one stereo pair every 12 frames (1 s at 12 fps)
RATIO = 0.75  # Lowe's ratio test
N_FRAMES, FPS, MARGIN = 72, 12, 12  # demo video: 6 s; crop 12 px of black border left by the tilt


def show(axis, image, title=""):
    if image.ndim == 2:
        axis.imshow(image, cmap="gray")
    else:
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(title)
    axis.axis("off")


def save(figure, name):
    path = OUTPUT_DIR / name
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    print(f"Saved {path.name}")


def download(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


# ---------------------------------------------------------------- step 1: stereo video
def base_pair(synthetic):
    """Left image, right image and the ground-truth disparity of the left image (float px)."""
    if not synthetic:
        left = cv2.imread(str(download(CONES_URL + "im2.png", DATA_DIR / "cones" / "im2.png")))
        right = cv2.imread(str(download(CONES_URL + "im6.png", DATA_DIR / "cones" / "im6.png")))
        gt = cv2.imread(str(download(CONES_URL + "disp2.png", DATA_DIR / "cones" / "disp2.png")), 0)
        return left, right, gt.astype(np.float32) / 4.0  # Middlebury stores disparity x 4
    # Offline stand-in: multi-scale random texture with three depth layers (disparity 16, 26, 38 px)
    rng = np.random.default_rng(3)
    h, w = 375, 450

    def texture(seed):
        r = np.random.default_rng(seed)
        layers = [cv2.resize(r.integers(0, 256, (h // s + 1, w // s + 1, 3)).astype(np.float32), (w + 64, h),
                             interpolation=cv2.INTER_CUBIC) for s in (3, 9, 27)]
        return np.clip(sum(layers) / 3, 0, 255).astype(np.uint8)

    back, mid, front = texture(1), texture(2), texture(4)
    gt = np.full((h, w), 16.0, np.float32)
    gt[60:300, 40:220] = 26.0
    gt[150:340, 260:420] = 38.0
    left, right = np.zeros((h, w, 3), np.uint8), np.zeros((h, w, 3), np.uint8)
    for layer, d, region in ((back, 16, None), (mid, 26, (60, 300, 40, 220)), (front, 38, (150, 340, 260, 420))):
        if region is None:
            left[:] = layer[:, 32:32 + w]
            right[:] = layer[:, 32 + d:32 + d + w]
        else:
            y0, y1, x0, x1 = region
            left[y0:y1, x0:x1] = layer[y0:y1, 32 + x0:32 + x1]
            right[y0:y1, x0 - d:x1 - d] = layer[y0:y1, 32 + x0:32 + x1]
    noise = rng.normal(0, 1.0, left.shape)
    return np.clip(left + noise, 0, 255).astype(np.uint8), right, gt


def rotation(rx, ry, rz):
    rx, ry, rz = np.deg2rad([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def build_demo_video(synthetic):
    """Write the demo SBS stereo video; returns its path, the ground truth and the ball positions."""
    left0, right0, gt = base_pair(synthetic)
    h0, w0 = left0.shape[:2]
    rng = np.random.default_rng(7)
    k_sim = np.array([[w0, 0, w0 / 2], [0, w0, h0 / 2], [0, 0, 1]], float)
    tilt = k_sim @ rotation(1.0, 0.0, 1.0) @ np.linalg.inv(k_sim)  # right camera: 1 deg pitch + 1 deg roll
    texture = cv2.resize(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST)
    texture = cv2.GaussianBlur(texture, (3, 3), 0)
    out_h, out_w = h0 - 2 * MARGIN - 1, w0 - 2 * MARGIN
    out_h -= out_h % 2
    out_w -= out_w % 2
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / ("demo_stereo_sbs_synthetic.mp4" if synthetic else "demo_stereo_sbs.mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (2 * out_w, out_h))
    ball = []  # (centre x, centre y, radius, true disparity) per frame, in cropped coordinates
    for t in range(N_FRAMES):
        s = t / (N_FRAMES - 1)
        d, r = 22 + 48 * s, int(round(22 + 22 * s))
        cx, cy = int(80 + (w0 - 190) * s), int(h0 * 0.5 + 40 * np.sin(2 * np.pi * s))
        left, right = left0.copy(), right0.copy()
        sprite = cv2.resize(texture, (2 * r, 2 * r))
        disc = np.zeros((2 * r, 2 * r), np.uint8)
        cv2.circle(disc, (r, r), r, 255, -1)
        for image, x in ((left, cx), (right, int(round(cx - d)))):  # right view: shifted left by the disparity
            roi = image[cy - r:cy + r, x - r:x + r]
            roi[disc > 0] = sprite[disc > 0]
        right = cv2.warpPerspective(right, tilt, (w0, h0))  # the misaligned right camera
        left = np.clip(left + rng.normal(0, 2, left.shape), 0, 255).astype(np.uint8)  # sensor noise
        right = np.clip(right + rng.normal(0, 2, right.shape), 0, 255).astype(np.uint8)
        crop = (slice(MARGIN, MARGIN + out_h), slice(MARGIN, MARGIN + out_w))
        writer.write(np.hstack([left[crop], right[crop]]))
        ball.append((cx - MARGIN, cy - MARGIN, r, d))
    writer.release()
    gt = gt[MARGIN:MARGIN + out_h, MARGIN:MARGIN + out_w]
    print(f"Demo SBS stereo video written: {path.name} ({N_FRAMES} frames, {2 * out_w}x{out_h}, {FPS} fps)")
    return path, gt, np.array(ball, float)


def read_stereo_pairs(path, swap=False):
    """cv2.VideoCapture -> list of (left, right) frames split from side-by-side video."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    pairs = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        half = frame.shape[1] // 2
        left, right = frame[:, :half], frame[:, half:2 * half]
        pairs.append((right, left) if swap else (left, right))
    capture.release()
    if not pairs:
        raise SystemExit(f"No frames in {path}")
    return pairs, fps


def load_stereo(args):
    """Shared by task21 and task22: returns pairs, fps and (for the demo) ground truth + ball track."""
    if args.video:
        pairs, fps = read_stereo_pairs(args.video, args.swap)
        return pairs, fps, None, None
    path, gt, ball = build_demo_video(args.synthetic)
    pairs, fps = read_stereo_pairs(path)
    return pairs, fps, gt, ball


# ---------------------------------------------------------------- steps 2-5
def match_pair(left, right, sift, flann):
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), None)
    knn = flann.knnMatch(d1, d2, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    pts1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 2)
    pts2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 2)
    return k1, k2, knn, good, pts1, pts2


def epiline_distance(F, a, b):
    """Distance (px) of points b in image 2 from the epipolar lines F a of points a in image 1."""
    lines = cv2.computeCorrespondEpilines(a.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    return np.abs((lines[:, :2] * b).sum(1) + lines[:, 2]) / np.linalg.norm(lines[:, :2], axis=1)


def transform(H, points):
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)


def estimate_rectification(pairs, verbose=True):
    """Steps 2, 3 and 5 on the sampled pairs. Returns a dict with F, H1, H2, inliers and per-pair matches."""
    sift = cv2.SIFT_create()
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))  # algorithm 1 = KD-tree
    sample_idx = list(range(0, len(pairs), SAMPLE_EVERY))
    per_pair, all1, all2 = {}, [], []
    if verbose:
        print(f"{'frame':>5} | {'kp left':>7} | {'kp right':>8} | {'k-NN pairs':>10} | {'after ratio test':>16}")
    for i in sample_idx:
        k1, k2, knn, good, p1, p2 = match_pair(*pairs[i], sift, flann)
        per_pair[i] = (k1, k2, good, p1, p2)
        all1.append(p1)
        all2.append(p2)
        if verbose:
            print(f"{i:>5} | {len(k1):>7} | {len(k2):>8} | {len(knn):>10} | {len(good):>16}")

    # Step 3: F with RANSAC on the matches pooled over all sampled pairs (the rig is fixed)
    p1_all, p2_all = np.vstack(all1), np.vstack(all2)
    F, mask = cv2.findFundamentalMat(p1_all, p2_all, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99)
    inl = mask.ravel().astype(bool)
    q1, q2 = p1_all[inl], p2_all[inl]
    # least-squares refit of F on all inliers (normalised 8-point) -> lower epipolar error
    F_refit, _ = cv2.findFundamentalMat(q1, q2, cv2.FM_8POINT)
    if F_refit is not None and epiline_distance(F_refit, q1, q2).mean() < epiline_distance(F, q1, q2).mean():
        F = F_refit

    # Step 5: rectifying homographies
    h, w = pairs[0][0].shape[:2]
    ok, H1, H2 = cv2.stereoRectifyUncalibrated(q1, q2, F, (w, h))
    if not ok:
        raise SystemExit("stereoRectifyUncalibrated failed")
    # The Hartley homographies can squash x differently in the two views; an x-only affine correction on the
    # left homography restores the original disparity scale (rows are not changed, so alignment is kept).
    r1, r2 = transform(H1, q1), transform(H2, q2)
    target = r2[:, 0] + (q1[:, 0] - q2[:, 0])
    A = np.c_[r1[:, 0], r1[:, 1], np.ones(len(r1))]
    keep = np.ones(len(A), bool)
    for _ in range(2):  # least squares, then refit without the worst 10 %
        coef = np.linalg.lstsq(A[keep], target[keep], rcond=None)[0]
        residual = np.abs(A @ coef - target)
        keep = residual < np.percentile(residual, 90)
    H1 = np.array([[coef[0], coef[1], coef[2]], [0, 1, 0], [0, 0, 1]]) @ H1
    r1, r2 = transform(H1, q1), transform(H2, q2)
    return dict(F=F, H1=H1, H2=H2, inliers=inl, p1=p1_all, p2=p2_all, q1=q1, q2=q2, r1=r1, r2=r2,
                sample_idx=sample_idx, per_pair=per_pair, size=(w, h), coef=coef)


def rectify(left, right, H1, H2, size):
    return cv2.warpPerspective(left, H1, size), cv2.warpPerspective(right, H2, size)


def draw_epilines(image, lines, points, colors):
    output = image.copy()
    w = output.shape[1]
    for (a, b, c), p, col in zip(lines, points, colors):
        cv2.line(output, (0, int(round(-c / b))), (w, int(round(-(c + a * w) / b))), col, 1, cv2.LINE_AA)
        cv2.circle(output, tuple(np.int32(p)), 4, col, -1)
    return output


def with_rows(image, step=25):
    output = image.copy()
    for y in range(step, output.shape[0], step):
        cv2.line(output, (0, y), (output.shape[1], y), (0, 255, 0), 1)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="side-by-side stereo video (left | right)")
    source.add_argument("--synthetic", action="store_true", help="generated stereo pair (offline)")
    parser.add_argument("--swap", action="store_true", help="the left view is in the right half of the video")
    args = parser.parse_args()
    np.set_printoptions(precision=5, suppress=True)
    print("--- Task 21 (Lab 9 Task 1): stereo matching, F, epipolar lines and rectification ---")

    # Step 1: frames
    pairs, fps, _, _ = load_stereo(args)
    h, w = pairs[0][0].shape[:2]
    sample_idx = list(range(0, len(pairs), SAMPLE_EVERY))
    print(f"Frames: {len(pairs)} | {fps:.1f} fps | {len(pairs) / fps:.1f} s | each view {w}x{h} | sampled pairs: {sample_idx}")
    figure, axes = plt.subplots(2, len(sample_idx), figsize=(3.2 * len(sample_idx), 5.2), squeeze=False)
    for c, i in enumerate(sample_idx):
        show(axes[0, c], pairs[i][0], f"frame {i} - LEFT")
        show(axes[1, c], pairs[i][1], f"frame {i} - RIGHT")
    figure.suptitle("Step 1: synchronized left/right pairs sampled at a fixed interval")
    save(figure, "task21_sampled_pairs.png")

    # Steps 2, 3, 5
    rect = estimate_rectification(pairs)
    F, H1, H2, inl, q1, q2 = rect["F"], rect["H1"], rect["H2"], rect["inliers"], rect["q1"], rect["q2"]
    i0 = sample_idx[0]
    k1, k2, good, p1_0, p2_0 = rect["per_pair"][i0]
    vis = cv2.drawMatches(pairs[i0][0], k1, pairs[i0][1], k2, good[::4], None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    figure = plt.figure(figsize=(14, 5))
    show(figure.gca(), vis, f"Step 2: frame {i0} SIFT + FLANN ratio-test matches (every 4th of {len(good)})")
    save(figure, "task21_matches.png")

    print("\nStep 3 - fundamental matrix F:\n", F / F[2, 2])
    print(f"Pooled matches: {len(inl)} | RANSAC inliers: {inl.sum()} ({100 * inl.mean():.1f} %) | outliers removed: {(~inl).sum()}")
    print(f"rank(F) = {np.linalg.matrix_rank(F)} (a valid F has rank 2)")
    e_r, e_l = epiline_distance(F, q1, q2), epiline_distance(F.T, q2, q1)
    print(f"Mean point-to-epipolar-line distance: right image {e_r.mean():.3f} px | left image {e_l.mean():.3f} px")

    # Step 4: epipolar lines on 15 well-spread inliers of the first pair
    ok = epiline_distance(F, p1_0, p2_0) < 1.0
    a_pts, b_pts = p1_0[ok], p2_0[ok]
    pick = np.random.RandomState(3).choice(len(a_pts), min(15, len(a_pts)), replace=False)
    a_pts, b_pts = a_pts[pick], b_pts[pick]
    colors = [tuple(int(v) for v in np.random.RandomState(k).randint(40, 255, 3)) for k in range(len(pick))]
    lines_left = cv2.computeCorrespondEpilines(b_pts.reshape(-1, 1, 2), 2, F).reshape(-1, 3)
    lines_right = cv2.computeCorrespondEpilines(a_pts.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    U, _, Vt = np.linalg.svd(F)
    e_left, e_right = Vt[-1] / Vt[-1][2], U[:, -1] / U[-1, -1]
    print(f"\nStep 4 - epipole in the left image (F e = 0): ({e_left[0]:.0f}, {e_left[1]:.0f}) | "
          f"right image (F^T e' = 0): ({e_right[0]:.0f}, {e_right[1]:.0f})")
    print("Epipoles far outside the image -> the cameras look in almost the same direction (near-parallel rig).")
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    show(axes[0], draw_epilines(pairs[i0][0], lines_left, a_pts, colors), "LEFT: epipolar lines of the right-image points")
    show(axes[1], draw_epilines(pairs[i0][1], lines_right, b_pts, colors), "RIGHT: epipolar lines of the left-image points")
    figure.suptitle("Step 4 (before rectification): every point lies on its epipolar line, but the lines are slanted")
    save(figure, "task21_epipolar_lines.png")

    # Step 5: rectification
    print(f"\nStep 5 - disparity correction x -> {rect['coef'][0]:.4f} x + {rect['coef'][1]:.4f} y + {rect['coef'][2]:.2f}")
    print("H1 (left):\n", H1 / H1[2, 2], "\nH2 (right):\n", H2 / H2[2, 2])
    r1, r2 = rect["r1"], rect["r2"]
    dy_before, dy_after = np.abs(q1[:, 1] - q2[:, 1]), np.abs(r1[:, 1] - r2[:, 1])
    print(f"Vertical misalignment |y_L - y_R| of inliers: before {dy_before.mean():.2f} px (max {dy_before.max():.1f}) "
          f"-> after {dy_after.mean():.2f} px (max {dy_after.max():.1f})")
    d_match = r1[:, 0] - r2[:, 0]
    print(f"Disparity of the matches after rectification (1st-99th pct): "
          f"{np.percentile(d_match, 1):.1f} .. {np.percentile(d_match, 99):.1f} px")
    left_r, right_r = rectify(*pairs[i0], H1, H2, rect["size"])
    F_rect = np.linalg.inv(H2).T @ F @ np.linalg.inv(H1)  # epipolar geometry after rectification
    a_r, b_r = transform(H1, a_pts), transform(H2, b_pts)
    figure, axes = plt.subplots(2, 2, figsize=(15, 11))
    show(axes[0, 0], np.hstack([with_rows(pairs[i0][0]), with_rows(pairs[i0][1])]), "BEFORE: rows do not show the same scene points")
    show(axes[0, 1], np.hstack([with_rows(left_r), with_rows(right_r)]), "AFTER rectification: scene points share the same row")
    show(axes[1, 0], draw_epilines(left_r, cv2.computeCorrespondEpilines(b_r.reshape(-1, 1, 2), 2, F_rect).reshape(-1, 3), a_r, colors),
         "Rectified LEFT with epipolar lines (horizontal)")
    show(axes[1, 1], draw_epilines(right_r, cv2.computeCorrespondEpilines(a_r.reshape(-1, 1, 2), 1, F_rect).reshape(-1, 3), b_r, colors),
         "Rectified RIGHT with epipolar lines (horizontal)")
    save(figure, "task21_rectification.png")

    np.savez(OUTPUT_DIR / "task21_rectification.npz", F=F, H1=H1, H2=H2, size=np.array(rect["size"]),
             disparity_range=np.percentile(d_match, [1, 99]), dy_after=dy_after.mean())
    print("Saved task21_rectification.npz")


if __name__ == "__main__":
    main()
