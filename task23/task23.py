"""Lab 10 - Task 1: pairwise feature matching, connectivity graph and two-view initialisation (SfM).

Steps: load views + K -> SIFT + FLANN + Lowe's ratio test on every pair -> F with RANSAC per pair ->
image connectivity graph (edge = >= 50 inliers) -> initial pair (many inliers + wide baseline) ->
E = K^T F K -> recoverPose (R, t) -> triangulatePoints -> initial reprojection error.

Dataset options:
    python task23/task23.py              # Fountain-P11 (11 views, K + ground-truth cameras, ~25 MB download)
    python task23/task23.py --synthetic  # textured room ray-cast from 9 known cameras (offline, used by the tests)

The shared pipeline code (also used by task24 and task25) is in task23/sfm.py.
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sfm  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent


def show(axis, image, title=""):
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(title, fontsize=10)
    axis.axis("off")


def save(figure, name, folder=OUTPUT_DIR):
    path = folder / name
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    print(f"Saved {path.name}")


def load_dataset(synthetic):
    if synthetic:
        images, K, gt = sfm.synthetic_scene()
        return images, K, gt, "Synthetic room"
    images, K, gt = sfm.load_fountain()
    return images, K, gt, "Fountain-P11"


def two_view_init(inliers, pts, K, allowed):
    """Initial pair = most points with a triangulation angle >= 3 deg; pose from E = K^T F K + recoverPose."""
    candidates = sfm.choose_initial_pair(inliers, pts, K, allowed)
    i0, j0 = candidates[0]["pair"]
    m = inliers[(i0, j0)]
    x1, x2 = pts[i0][m[:, 0]], pts[j0][m[:, 1]]
    F, _ = cv2.findFundamentalMat(x1, x2, cv2.FM_8POINT)  # least-squares F on all RANSAC inliers
    E = sfm.essential_from_F(F, K)
    n_front, R, t, _ = cv2.recoverPose(E, x1, x2, K)  # picks the 1 of 4 (R, t) with points in front (cheirality)
    return dict(candidates=candidates, pair=(i0, j0), x1=x1, x2=x2, m=m, F=F, E=E, R=R, t=t, n_front=n_front)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", action="store_true", help="use the offline synthetic scene")
    args = parser.parse_args()
    np.set_printoptions(precision=4, suppress=True)
    cv2.setRNGSeed(0)
    np.random.seed(0)
    print("--- Task 23 (Lab 10 Task 1): matching, connectivity graph and two-view initialisation ---")

    # 1.1 dataset
    images, K, gt, name = load_dataset(args.synthetic)
    n = len(images)
    h, w = images[0].shape[:2]
    print(f"{name}: {n} views at {w}x{h}\nK (scaled to the working resolution):\n{K}")
    cols = (n + 1) // 2
    figure, axes = plt.subplots(2, cols, figsize=(3 * cols, 4.4))
    for k, axis in enumerate(axes.ravel()):
        if k < n:
            show(axis, images[k], f"view {k}")
        else:
            axis.axis("off")
    figure.suptitle(f"{name}: {n} overlapping views")
    save(figure, "task23_dataset.png")

    # 1.2 SIFT + FLANN + ratio test
    kps, descs, pts, colors = sfm.extract_features(images)
    print("Keypoints per image:", [len(k) for k in kps], "| descriptor size:", descs[0].shape[1])
    ratio_matches = sfm.match_all_pairs(descs)
    counts = [len(v) for v in ratio_matches.values()]
    print(f"{len(ratio_matches)} pairs matched | ratio-test matches per pair: min {min(counts)}, median {int(np.median(counts))}, max {max(counts)}")
    figure, axes = plt.subplots(1, 2, figsize=(16, 4.6))
    show(axes[0], cv2.drawKeypoints(images[0], kps[0][::8], None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS),
         "View 0: SIFT keypoints (every 8th; circle = scale, line = orientation)")
    show(axes[1], cv2.drawMatches(images[0], kps[0], images[1], kps[1], ratio_matches[(0, 1)][::6], None, flags=2),
         f"Views 0-1: {len(ratio_matches[(0, 1)])} ratio-test matches (every 6th)")
    save(figure, "task23_sift_matches.png")

    # 1.3 F + RANSAC per pair -> connectivity graph
    inliers, inlier_mat = sfm.ransac_all_pairs(pts, ratio_matches)
    G = sfm.build_graph(n, inliers)
    print(f"Connectivity graph: {n} views, {G.number_of_edges()} edges of {n * (n - 1) // 2} pairs "
          f"(edge = >= {sfm.MIN_EDGE_INLIERS} RANSAC inliers), connected = {nx.is_connected(G)}")
    print("Inliers between neighbouring views:", [int(inlier_mat[i, i + 1]) for i in range(n - 1)])
    good = ratio_matches[(0, 1)]
    inlier_set = {tuple(x) for x in inliers[(0, 1)]}
    in_m = [m for m in good if (m.queryIdx, m.trainIdx) in inlier_set]
    out_m = [m for m in good if (m.queryIdx, m.trainIdx) not in inlier_set]
    vis = cv2.drawMatches(images[0], kps[0], images[1], kps[1], in_m[::5], None, matchColor=(0, 255, 0), flags=2)
    vis = cv2.drawMatches(images[0], kps[0], images[1], kps[1], out_m, vis, matchColor=(0, 0, 255), flags=3)
    figure = plt.figure(figsize=(16, 5))
    show(figure.gca(), vis, f"Views 0-1: RANSAC inliers (green, every 5th of {len(in_m)}) and outliers (red, all {len(out_m)})")
    save(figure, "task23_ransac_inliers.png")
    figure, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    pos = nx.circular_layout(G)
    weights = np.array([G[u][v]["weight"] for u, v in G.edges()])
    nx.draw_networkx_nodes(G, pos, ax=axes[0], node_color="#4C9BE8", node_size=700)
    nx.draw_networkx_labels(G, pos, ax=axes[0], font_color="white", font_weight="bold")
    nx.draw_networkx_edges(G, pos, ax=axes[0], width=1 + 5 * weights / weights.max(), edge_color=weights, edge_cmap=plt.cm.viridis)
    axes[0].set_title(f"Image connectivity graph (edge = >= {sfm.MIN_EDGE_INLIERS} inliers, width = inlier count)")
    axes[0].axis("off")
    image = axes[1].imshow(inlier_mat, cmap="viridis")
    axes[1].set_title("RANSAC inlier count between every pair of views")
    axes[1].set_xticks(range(n))
    axes[1].set_yticks(range(n))
    figure.colorbar(image, ax=axes[1], fraction=0.046)
    for a in range(n):
        for b in range(n):
            if a != b:
                axes[1].text(b, a, inlier_mat[a, b], ha="center", va="center", fontsize=7,
                             color="w" if inlier_mat[a, b] < inlier_mat.max() * 0.6 else "k")
    save(figure, "task23_connectivity_graph.png")

    # 1.4 initial pair, E = K^T F K, recoverPose
    init = two_view_init(inliers, pts, K, set(range(n)))
    print(f"\n{'pair':>8} | {'inliers':>7} | {'points with angle >= 3 deg':>26} | median angle")
    for c in init["candidates"][:6]:
        print(f"{str(c['pair']):>8} | {c['inliers']:>7} | {c['good']:>26} | {c['med_angle']:.1f} deg")
    i0, j0 = init["pair"]
    R, t, E = init["R"], init["t"], init["E"]
    print(f"\nInitial pair: views {i0} and {j0}")
    print("F =\n", init["F"] / init["F"][2, 2])
    print("E = K^T F K =\n", E, "\nsingular values of E:", np.linalg.svd(E, compute_uv=False), "(must be s, s, 0)")
    print("R =\n", R, f"\ndet(R) = {np.linalg.det(R):.6f}")
    print("t (unit length; the scale is unknown) =", t.ravel(),
          f"| rotation between the views: {np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])):.2f} deg")
    print(f"recoverPose: {init['n_front']}/{len(init['x1'])} points in front of both cameras (cheirality check)")
    R5, t5, _ = sfm.relative_pose(init["x1"], init["x2"], K)
    dR = np.degrees(np.linalg.norm(cv2.Rodrigues(R5 @ R.T)[0]))
    print(f"Cross-check with OpenCV's 5-point solver (findEssentialMat): rotation differs by {dR:.3f} deg, "
          f"translation direction by {np.degrees(np.arccos(np.clip(float(t5.ravel() @ t.ravel()), -1, 1))):.3f} deg")

    # 1.5 triangulation + reprojection error
    P1, P2 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]), K @ np.hstack([R, t])
    x1, x2 = init["x1"], init["x2"]
    X = sfm.triangulate(P1, P2, x1, x2)  # cv2.triangulatePoints + dehomogenise
    depth1, depth2 = X[:, 2], (R @ X.T + t).T[:, 2]
    err1 = np.linalg.norm(sfm.project(X, np.eye(3), np.zeros(3), K) - x1, axis=1)
    err2 = np.linalg.norm(sfm.project(X, R, t.ravel(), K) - x2, axis=1)
    C2 = (-R.T @ t).ravel()
    angle = sfm.ray_angles(X, np.zeros(3), C2)
    keep = (depth1 > 0) & (depth2 > 0) & (err1 < 4) & (err2 < 4) & (angle >= 2)
    print(f"\nTriangulated {len(X)} points; kept {keep.sum()} (in front of both cameras, error < 4 px, ray angle >= 2 deg)")
    print(f"Initial mean reprojection error: view {i0} {err1[keep].mean():.3f} px | view {j0} {err2[keep].mean():.3f} px | "
          f"overall {np.r_[err1[keep], err2[keep]].mean():.3f} px")
    if gt is not None:
        true_base = np.linalg.norm(gt[i0][1] - gt[j0][1])
        print(f"Scale: our baseline is 1 unit; the true distance between views {i0} and {j0} is {true_base:.3f} "
              f"(ground truth) - a single view pair cannot recover it")
    Xk, ck = X[keep], colors[i0][init["m"][keep, 0]] / 255.0
    figure = plt.figure(figsize=(15, 5.5))
    axis = figure.add_subplot(1, 2, 1, projection="3d")
    axis.scatter(Xk[:, 0], Xk[:, 2], -Xk[:, 1], c=ck, s=1)
    for C, label in ((np.zeros(3), f"cam {i0}"), (C2, f"cam {j0}")):
        axis.scatter(C[0], C[2], -C[1], c="r", s=60, marker="^")
        axis.text(C[0], C[2], -C[1], label)
    axis.set_xlabel("X")
    axis.set_ylabel("Z (depth)")
    axis.set_zlabel("-Y")
    axis.view_init(20, -70)
    axis.set_title("Initial two-view point cloud")
    axis2 = figure.add_subplot(1, 2, 2)
    axis2.hist(np.r_[err1[keep], err2[keep]], bins=50, color="steelblue")
    axis2.set_xlabel("reprojection error (px)")
    axis2.set_ylabel("count")
    axis2.set_title("Initial reprojection error")
    save(figure, "task23_initial_cloud.png")


if __name__ == "__main__":
    main()
