"""Lab 10 - Task 2: incremental SfM, bundle adjustment, 3D export and the doppelganger failure case.

Steps: (Task 1 again: features, matches, graph, two-view init with E = K^T F K) ->
multi-view feature tracks (union-find, inconsistent tracks dropped) -> register views one by one with
solvePnPRansac + refine, triangulate new points -> bundle adjustment with scipy.optimize.least_squares
(error before/after) -> 3D plot with camera frustums + .ply -> ground-truth check ->
doppelganger test: the left and right halves of ONE photo of a building with repeated windows are matched
as if they were two images; every match is false by construction.

Dataset options:
    python task24/task24.py              # Fountain-P11 + Sceaux Castle for the doppelganger test (~45 MB download)
    python task24/task24.py --synthetic  # synthetic room + synthetic facade of repeated windows (offline, tests)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "task23"))
import sfm  # noqa: E402

_spec = importlib.util.spec_from_file_location("task23", PROJECT_ROOT / "task23" / "task23.py")
task23 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task23)


def save(figure, name):
    task23.save(figure, name, OUTPUT_DIR)


def doppelganger_test(images, K):
    """Left half vs right half of the same photo (all matches false) next to true neighbour pairs."""
    sift = cv2.SIFT_create(nfeatures=8000)
    feats = [sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None) for im in images]
    pts = [np.float32([k.pt for k in kp]).reshape(-1, 2) for kp, _ in feats]
    half = images[0].shape[1] / 2

    def match_subset(i, sel_i, j, sel_j):
        (_, di), (_, dj) = feats[i], feats[j]
        ii, jj = np.where(sel_i)[0], np.where(sel_j)[0]
        if len(ii) < 2 or len(jj) < 2:
            return np.empty((0, 2), int), np.empty((0, 2), int)
        knn = sfm.FLANN.knnMatch(di[ii], dj[jj], k=2)
        good = [(ii[p[0].queryIdx], jj[p[0].trainIdx]) for p in knn
                if len(p) == 2 and p[0].distance < sfm.RATIO * p[1].distance]
        good = np.array(good, int).reshape(-1, 2)
        if len(good) < 8:
            return good, np.empty((0, 2), int)
        F, mask = cv2.findFundamentalMat(pts[i][good[:, 0]], pts[j][good[:, 1]], cv2.FM_RANSAC, 1.0, 0.999)
        return good, (good[mask.ravel().astype(bool)] if F is not None else np.empty((0, 2), int))

    def accepted(n_ratio, n_inl):  # edge rule: enough inliers AND a high inlier ratio
        return n_inl >= sfm.MIN_EDGE_INLIERS and n_inl / max(n_ratio, 1) >= 0.30

    n = len(images)
    rows, true_inl, fake_inl = [], {}, {}
    print(f"{'i':>3} | {'TRUE pair (i, i+1): ratio -> F inliers (%) -> edge?':>52} | "
          f"{'DOPPELGANGER photo i, left half vs right half: ratio -> F inliers (%) -> edge?':>78}")
    for i in range(n):
        g_f, in_f = match_subset(i, pts[i][:, 0] < half, i, pts[i][:, 0] >= half)  # same photo: all false
        fake_inl[(i, i)] = in_f
        fake = f"{len(g_f):>5} -> {len(in_f):>4} ({100 * len(in_f) / max(len(g_f), 1):3.0f}%) -> {'yes' if accepted(len(g_f), len(in_f)) else 'NO':>3}"
        if i < n - 1:
            g_t, in_t = match_subset(i, np.ones(len(pts[i]), bool), i + 1, np.ones(len(pts[i + 1]), bool))
            true_inl[(i, i + 1)] = in_t
            true = f"{len(g_t):>5} -> {len(in_t):>5} ({100 * len(in_t) / max(len(g_t), 1):3.0f}%) -> {'yes' if accepted(len(g_t), len(in_t)) else 'NO':>3}"
        else:
            g_t, in_t, true = [], [], f"{'-':>32}"
        rows.append((i, len(g_t), len(in_t), len(g_f), len(in_f), accepted(len(g_f), len(in_f))))
        print(f"{i:>3} | {true:>52} | {fake:>78}")
    _, conflict_clean = sfm.build_tracks(true_inl, min_inliers=0)
    _, conflict_dirty = sfm.build_tracks({**true_inl, **fake_inl}, min_inliers=0)
    n_pass = sum(r[5] for r in rows)
    print(f"\nFalse half-to-half pairs that pass BOTH edge rules: {n_pass} of {n}")
    print(f"Inconsistent tracks (2 keypoints of one image in a track): true matches only {conflict_clean} -> "
          f"with the false matches added {conflict_dirty}. Track consistency throws these tracks away, so the two "
          f"halves are never merged into one 3D structure.")

    i = max(range(n), key=lambda k: rows[k][4])
    vis = images[i].copy()
    cv2.line(vis, (int(half), 0), (int(half), vis.shape[0]), (255, 255, 255), 2)
    for a, b in fake_inl[(i, i)]:
        cv2.line(vis, tuple(map(int, pts[i][a])), tuple(map(int, pts[i][b])), (0, 0, 255), 2)
        cv2.circle(vis, tuple(map(int, pts[i][a])), 5, (0, 255, 255), -1)
        cv2.circle(vis, tuple(map(int, pts[i][b])), 5, (0, 255, 255), -1)
    figure, axes = plt.subplots(1, 2, figsize=(18, 5.5), gridspec_kw=dict(width_ratios=[1.4, 1]))
    task23.show(axes[0], vis, f"Photo {i}: left half vs right half -> {rows[i][3]} ratio-test matches, "
                              f"{rows[i][4]} survive RANSAC (all false, red)")
    r = np.array([row[:5] for row in rows], float)
    xs = np.arange(n - 1)
    axes[1].bar(xs - 0.2, 100 * r[:n - 1, 2] / np.maximum(r[:n - 1, 1], 1), 0.4, label="true pairs (i, i+1)", color="seagreen")
    axes[1].bar(xs + 0.2, 100 * r[:n - 1, 4] / np.maximum(r[:n - 1, 3], 1), 0.4, label="doppelganger (halves of photo i)", color="tomato")
    axes[1].axhline(30, color="k", ls="--", label="edge rule: 30 %")
    axes[1].set_xticks(xs)
    axes[1].set_xlabel("i")
    axes[1].set_ylabel("RANSAC inlier ratio (%)")
    axes[1].legend()
    axes[1].set_title("Inlier ratio: true pairs vs doppelganger pairs")
    save(figure, "task24_doppelganger.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", action="store_true", help="use the offline synthetic datasets")
    args = parser.parse_args()
    np.set_printoptions(precision=4, suppress=True)
    cv2.setRNGSeed(0)
    np.random.seed(0)
    print("--- Task 24 (Lab 10 Task 2): incremental SfM, bundle adjustment, 3D export, doppelganger test ---")

    images, K, gt, name = task23.load_dataset(args.synthetic)
    n = len(images)
    size = images[0].shape[1::-1]
    kps, descs, pts, colors = sfm.extract_features(images)
    inliers, _ = sfm.ransac_all_pairs(pts, sfm.match_all_pairs(descs))
    G = sfm.build_graph(n, inliers)
    init = task23.two_view_init(inliers, pts, K, max(nx.connected_components(G), key=len))
    i0, j0 = init["pair"]
    print(f"{name}: {n} views | graph edges {G.number_of_edges()} | initial pair {i0}-{j0} (E = K^T F K + recoverPose)")

    # 2.1 tracks
    tracks, n_conflict = sfm.build_tracks(inliers)
    lengths = np.array([len(t) for t in tracks])
    print(f"\n2.1 Tracks: {len(tracks)} | inconsistent tracks discarded: {n_conflict} | mean length {lengths.mean():.2f} views | "
          f"seen in >= 3 views: {(lengths >= 3).sum()} | longest {lengths.max()} views")
    figure = plt.figure(figsize=(7, 3.5))
    plt.hist(lengths, bins=np.arange(1.5, lengths.max() + 1.5), color="teal", rwidth=0.85)
    plt.xlabel("track length (number of views)")
    plt.ylabel("number of tracks")
    plt.title("Feature track lengths")
    save(figure, "task24_track_lengths.png")

    # 2.2 incremental registration
    model = sfm.SfM(K, pts, tracks, n)
    model.initialise(i0, j0, init["R"], init["t"])
    rejected = model.register_all(range(n))
    print(f"\n2.2 {'view':>10} | {'2D-3D corr.':>11} | {'PnP inliers':>11} | {'new points':>10} | {'total points':>12}")
    for row in model.log:
        print(f"    {str(row['view']):>10} | {str(row['corr']):>11} | {str(row['pnp_inliers']):>11} | {row['new']:>10} | {row['total']:>12}")
    print(f"Registered {len(model.cams)}/{n} views, order {model.order}" + (f" | not registered: {rejected}" if rejected else ""))
    figure = plt.figure(figsize=(8, 3.4))
    plt.plot(range(2, len(model.log) + 2), [r["total"] for r in model.log], "o-")
    plt.xlabel("number of registered views")
    plt.ylabel("3D points")
    plt.title("Model growth during incremental SfM")
    plt.grid(alpha=0.3)
    save(figure, "task24_model_growth.png")

    # 2.3 bundle adjustment
    print(f"\n2.3 Points before BA: {len(model.X3)} | removed (error > 8 px): {model.remove_bad_points(8.0)}")
    e_before, e_after, seconds = model.bundle_adjust()
    print(f"BA round 1: {len(e_before)} observations, {len(model.cams)} cameras, {len(model.X3)} points, {seconds:.1f} s")
    print(f"   reprojection error BEFORE: mean {e_before.mean():.3f} px, RMS {np.sqrt((e_before ** 2).mean()):.3f} px")
    print(f"                      AFTER : mean {e_after.mean():.3f} px, RMS {np.sqrt((e_after ** 2).mean()):.3f} px")
    print(f"Removed after BA (error > 3 px): {model.remove_bad_points(3.0)}")
    e_before2, e_final, _ = model.bundle_adjust()
    print(f"BA round 2: mean {e_before2.mean():.3f} -> {e_final.mean():.3f} px | final points {len(model.X3)}")
    figure, axes = plt.subplots(1, 2, figsize=(15, 4))
    bins = np.linspace(0, max(4, np.percentile(e_before, 99)), 60)
    axes[0].hist(e_before, bins=bins, alpha=0.6, color="tomato", label=f"before BA (mean {e_before.mean():.3f} px)")
    axes[0].hist(e_final, bins=bins, alpha=0.6, color="seagreen", label=f"after BA (mean {e_final.mean():.3f} px)")
    axes[0].set_xlabel("reprojection error (px)")
    axes[0].set_ylabel("observations")
    axes[0].legend()
    axes[0].set_title("Reprojection error distribution")
    before = [e_before.mean(), np.sqrt((e_before ** 2).mean()), np.median(e_before)]
    after = [e_final.mean(), np.sqrt((e_final ** 2).mean()), np.median(e_final)]
    xs = np.arange(3)
    axes[1].bar(xs - 0.2, before, 0.4, color="tomato", label="before BA")
    axes[1].bar(xs + 0.2, after, 0.4, color="seagreen", label="after BA")
    for k in range(3):
        axes[1].text(xs[k] - 0.2, before[k], f"{before[k]:.3f}", ha="center", va="bottom")
        axes[1].text(xs[k] + 0.2, after[k], f"{after[k]:.3f}", ha="center", va="bottom")
    axes[1].set_xticks(xs, ["mean", "RMS", "median"])
    axes[1].set_ylabel("px")
    axes[1].legend()
    axes[1].set_title("Reprojection error before vs after bundle adjustment")
    save(figure, "task24_bundle_adjustment.png")

    # 2.4 3D + PLY + ground truth
    figure = plt.figure(figsize=(17, 7))
    for k, (elev, azim, view) in enumerate([(20, -60, "oblique view"), (88, -90, "top view")]):
        sfm.plot_model(figure.add_subplot(1, 2, k + 1, projection="3d"), model, tracks, colors, size, elev, azim,
                       f"{name}: sparse points + camera frustums ({view})")
    save(figure, "task24_point_cloud_cameras.png")
    n_saved = sfm.save_ply(OUTPUT_DIR / "task24_sfm.ply", model, tracks, colors, size)
    print(f"\n2.4 Saved task24_sfm.ply ({n_saved} points + {len(model.cams)} camera frustums)")
    if gt is not None and len(model.cams) == n:
        cerr, rerr, aligned, true, scale, path = sfm.ground_truth_error(model, gt, range(n))
        print(f"Ground truth (after similarity alignment): camera centres mean {cerr.mean():.4f}, max {cerr.max():.4f} "
              f"(camera path {path:.2f}; {100 * cerr.mean() / path:.3f} % of it) | rotations mean {rerr.mean():.3f} deg")
        a, b = np.argsort(true.std(0))[::-1][:2]  # the two axes along which the cameras spread most
        figure = plt.figure(figsize=(7, 5))
        plt.plot(true[:, a], true[:, b], "ko-", label="ground truth", ms=8, mfc="none")
        plt.plot(aligned[:, a], aligned[:, b], "r+", ms=12, mew=2, label="our SfM (aligned)")
        for v in range(n):
            plt.text(true[v, a], true[v, b], f" {v}", fontsize=9)
        plt.axis("equal")
        plt.xlabel("XYZ"[a])
        plt.ylabel("XYZ"[b])
        plt.legend()
        plt.grid(alpha=0.3)
        plt.title(f"Camera positions vs ground truth (mean error {100 * cerr.mean() / path:.3f} % of the path)")
        save(figure, "task24_ground_truth_check.png")

    # 2.5 doppelganger
    print("\n2.5 Doppelganger test")
    if args.synthetic:
        d_images, d_K = sfm.synthetic_facade()
    else:
        d_images, d_K = sfm.load_sceaux()
    doppelganger_test(d_images, d_K)


if __name__ == "__main__":
    main()
