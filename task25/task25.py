"""Lab 10 - extra task: unrelated outlier images added to BOTH datasets; verify outliers, graph and 3D.

Five unrelated images (OpenCV samples: fruits, baboon, starry_night, building, home) are appended to the
Fountain-P11 and Sceaux Castle images and the complete pipeline runs on all 16 images of each set without
being told which ones are outliers. The run is checked at every stage:
    outliers   - RANSAC inliers with every real image stay below the 50 needed for a graph edge
    graph      - outliers are isolated nodes; all real views form one connected component
    3D         - every real view is registered, no outlier is registered or contributes a 3D point,
                 and (Fountain-P11) the cameras still match the ground truth
plus a stress test: with the edge threshold switched off, can PnP-RANSAC find a pose for an outlier?

Dataset options:
    python task25/task25.py              # Fountain-P11 + Sceaux Castle + 5 OpenCV sample images (~50 MB download)
    python task25/task25.py --synthetic  # two synthetic rooms + 5 random-texture images (offline, used by the tests)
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "task23"))
import sfm  # noqa: E402

SLUGS = {"Fountain-P11": "fountain", "Sceaux Castle": "sceaux", "Synthetic room A": "room_a", "Synthetic room B": "room_b"}


def show(axis, image, title=""):
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(title, fontsize=9)
    axis.axis("off")


def save(figure, name):
    path = OUTPUT_DIR / name
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)
    print(f"Saved {path.name}")


def load_datasets(synthetic):
    if synthetic:
        a_images, a_K, a_gt = sfm.synthetic_scene(seed=0)
        b_images, b_K, b_gt = sfm.synthetic_scene(n_views=8, seed=1, spread_deg=36)
        outliers, names = sfm.synthetic_distractors()
        return {"Synthetic room A": (a_images, a_K, a_gt), "Synthetic room B": (b_images, b_K, b_gt)}, outliers, names
    f_images, f_K, f_gt = sfm.load_fountain()
    s_images, s_K = sfm.load_sceaux()
    outliers, names = sfm.load_distractors()
    return {"Fountain-P11": (f_images, f_K, f_gt), "Sceaux Castle": (s_images, s_K, None)}, outliers, names


def view_stats(result, v):
    n = len(result["pts"])
    others = [u for u in range(n) if u != v]
    key = lambda u: (min(u, v), max(u, v))
    ratio = max(len(result["ratio_m"][key(u)]) for u in others)
    best = max(others, key=lambda u: result["inl_mat"][v, u])
    model = result["sfm"]
    corr = sum(t in model.X3 for t in model.obs[v].values())
    return dict(ratio=ratio, inliers=int(result["inl_mat"][v, best]), partner=best, degree=result["G"].degree(v),
                corr=corr, registered=v in model.cams)


def stress_test(result, K, out_idx, names):
    """Tracks built from EVERY RANSAC inlier (no edge threshold): PnP-RANSAC against the finished model."""
    model = result["sfm"]
    tracks0, _ = sfm.build_tracks(result["inl"], min_inliers=0)
    kp_to_X = {(v, kp): model.X3[t] for t, tr in enumerate(result["tracks"]) if t in model.X3 for v, kp in tr.items()}
    lines = []
    for v in out_idx:
        obj, img = [], []
        for track in tracks0:
            if v not in track:
                continue
            X = next((kp_to_X[(u, kp)] for u, kp in track.items() if (u, kp) in kp_to_X), None)
            if X is not None:
                obj.append(X)
                img.append(result["pts"][v][track[v]])
        n_in = 0
        if len(obj) >= 6:
            ok, _, _, pin = cv2.solvePnPRansac(np.array(obj), np.array(img), K, None, iterationsCount=2000,
                                              reprojectionError=4.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
            n_in = 0 if (not ok or pin is None) else len(pin)
        lines.append(f"   {names[v]:>18}: {len(obj):>3} 2D-3D correspondences -> {n_in:>2} PnP inliers -> "
                     f"{'REJECTED' if n_in < 30 else 'would be registered!'}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", action="store_true", help="use the offline synthetic datasets")
    args = parser.parse_args()
    print("--- Task 25 (Lab 10 extra): unrelated outlier images in both datasets ---")
    datasets, outliers, out_names = load_datasets(args.synthetic)

    results, checks, info = {}, [], {}
    for name, (images, K, gt) in datasets.items():
        n_real = len(images)
        all_images = images + outliers
        out_idx = list(range(n_real, len(all_images)))
        names = [f"view {k}" for k in range(n_real)] + out_names
        cv2.setRNGSeed(0)
        np.random.seed(0)
        result = sfm.run_sfm(all_images, K)
        results[name] = result
        info[name] = (all_images, K, gt, n_real, out_idx, names)
        model = result["sfm"]
        print(f"\n=== {name}: {len(all_images)} images = {n_real} real + {len(out_idx)} unrelated (indices {out_idx[0]}..{out_idx[-1]}) ===")
        print(f"initial pair {result['init']} | registered {len(model.cams)}/{len(all_images)} | {len(model.X3)} points | "
              f"BA {result['e_before'].mean():.3f} -> {result['e_after'].mean():.3f} px")
        print(f"{'image':>18} | {'type':>7} | {'ratio matches':>13} | {'F inliers (partner)':>19} | {'degree':>6} | {'2D-3D':>5} | registered")
        stats = {v: view_stats(result, v) for v in range(len(all_images))}
        for v, st in stats.items():
            print(f"{names[v]:>18} | {'OUTLIER' if v in out_idx else 'real':>7} | {st['ratio']:>13} | "
                  f"{st['inliers']:>10} (with {st['partner']:>2}) | {st['degree']:>6} | {st['corr']:>5} | {'YES' if st['registered'] else 'no'}")
        weakest = min(stats[v]["inliers"] for v in range(n_real))
        strongest = max(stats[v]["inliers"] for v in out_idx)
        print(f"-> safety margin: strongest outlier link {strongest} inliers; weakest real view's best link {weakest}; "
              f"edge threshold {sfm.MIN_EDGE_INLIERS}")
        checks += [
            (name, "every outlier has < 50 F inliers with every image", all(stats[v]["inliers"] < sfm.MIN_EDGE_INLIERS for v in out_idx)),
            (name, "every outlier is an isolated node (degree 0)", all(stats[v]["degree"] == 0 for v in out_idx)),
            (name, "no outlier is registered", not any(stats[v]["registered"] for v in out_idx)),
            (name, "no outlier keypoint sees a 3D point", all(stats[v]["corr"] == 0 for v in out_idx)),
            (name, f"all {n_real} real views in one connected component", set(range(n_real)) <= set(result["main"])),
            (name, f"all {n_real} real views registered", all(stats[v]["registered"] for v in range(n_real))),
        ]
        if gt is not None and all(v in model.cams for v in range(n_real)):
            cerr, rerr, _, _, _, path = sfm.ground_truth_error(model, gt, range(n_real))
            print(f"Ground truth: camera error mean {cerr.mean():.4f} ({100 * cerr.mean() / path:.3f} % of the camera path), "
                  f"rotation mean {rerr.mean():.3f} deg")
            checks.append((name, "cameras still match the ground truth (< 0.1 % of the path)", cerr.mean() / path < 0.001))
        print("Stress test - edge threshold OFF (outlier matches allowed into the tracks):")
        print("\n".join(stress_test(result, K, out_idx, names)))

    print("\n" + "\n".join(f"[{'PASS' if ok else 'FAIL'}] {name}: {text}" for name, text, ok in checks))
    print(f"{sum(ok for *_, ok in checks)}/{len(checks)} checks passed")

    # figures: datasets, worst outlier match, graphs, reconstructions, PLY files
    figure, axes = plt.subplots(3, 6, figsize=(18, 7.5))
    for row, (name, (images, *_)) in enumerate(datasets.items()):
        for col, k in enumerate(np.linspace(0, len(images) - 1, 6).astype(int)):
            show(axes[row, col], images[k], f"{name}: view {k}")
    for col in range(6):
        if col < len(outliers):
            show(axes[2, col], outliers[col], f"OUTLIER: {out_names[col]}")
        else:
            axes[2, col].axis("off")
    figure.suptitle("Rows 1-2: real views (sample). Row 3: the unrelated images added to BOTH datasets")
    save(figure, "task25_datasets.png")

    figure, axes = plt.subplots(1, 2, figsize=(18, 5.2))
    for axis, (name, result) in zip(axes, results.items()):
        images, _, _, n_real, out_idx, names = info[name]
        v = max(out_idx, key=lambda o: result["inl_mat"][o, :n_real].max())
        u = int(np.argmax(result["inl_mat"][v, :n_real]))
        A, B = images[u], images[v]
        canvas = np.zeros((max(A.shape[0], B.shape[0]), A.shape[1] + B.shape[1], 3), np.uint8)
        canvas[:A.shape[0], :A.shape[1]] = A
        canvas[:B.shape[0], A.shape[1]:] = B
        i, j = min(u, v), max(u, v)
        inlier_set = {tuple(p) for p in result["inl"][(i, j)]}
        for m in result["ratio_m"][(i, j)]:
            p1, p2 = result["pts"][i][m.queryIdx], result["pts"][j][m.trainIdx]
            if i != u:
                p1, p2 = p2, p1
            ok = (m.queryIdx, m.trainIdx) in inlier_set
            cv2.line(canvas, tuple(map(int, p1)), (int(p2[0]) + A.shape[1], int(p2[1])), (0, 0, 255) if ok else (0, 200, 255), 2 if ok else 1)
        show(axis, canvas, f"{name}: view {u} vs OUTLIER {names[v]}\n{len(result['ratio_m'][(i, j)])} ratio-test matches (yellow), "
                           f"{len(inlier_set)} kept by F-RANSAC (red) -> {'no edge' if len(inlier_set) < sfm.MIN_EDGE_INLIERS else 'EDGE'}")
    save(figure, "task25_outlier_matches.png")

    figure, axes = plt.subplots(2, 2, figsize=(17, 13), gridspec_kw=dict(width_ratios=[1.15, 1]))
    for row, (name, result) in enumerate(results.items()):
        images, _, _, n_real, out_idx, names = info[name]
        G = result["G"]
        pos = {k: (np.cos(2 * np.pi * k / n_real), np.sin(2 * np.pi * k / n_real)) for k in range(n_real)}
        pos.update({v: (1.9, 1.0 - 0.5 * q) for q, v in enumerate(out_idx)})  # outliers in a column on the right
        real_edges = [(a, b) for a, b in G.edges() if a < n_real and b < n_real]
        out_edges = [(a, b) for a, b in G.edges() if a >= n_real or b >= n_real]
        w = np.array([G[a][b]["weight"] for a, b in real_edges])
        nx.draw_networkx_edges(G, pos, edgelist=real_edges, ax=axes[row, 0], width=0.6 + 4.5 * w / w.max(), edge_color="steelblue", alpha=0.7)
        if out_edges:
            nx.draw_networkx_edges(G, pos, edgelist=out_edges, ax=axes[row, 0], width=2.5, edge_color="red", style="dashed")
        nx.draw_networkx_nodes(G, pos, nodelist=list(range(n_real)), node_color="limegreen", node_size=600, ax=axes[row, 0], edgecolors="k")
        nx.draw_networkx_nodes(G, pos, nodelist=out_idx, node_color="tomato", node_size=600, ax=axes[row, 0], edgecolors="k")
        nx.draw_networkx_labels(G, pos, ax=axes[row, 0], font_size=9)
        for v in out_idx:
            axes[row, 0].text(pos[v][0] + 0.13, pos[v][1], names[v], va="center", fontsize=9, color="darkred")
        components = sorted(nx.connected_components(G), key=len, reverse=True)
        axes[row, 0].set_title(f"{name}: {G.number_of_edges()} edges, {len(components)} components; "
                               f"outlier degrees {[G.degree(v) for v in out_idx]}")
        axes[row, 0].set_xlim(-1.3, 2.9)
        axes[row, 0].axis("off")
        M = result["inl_mat"]
        image = axes[row, 1].imshow(np.log10(1 + M), cmap="viridis")
        figure.colorbar(image, ax=axes[row, 1], fraction=0.046, label="log10(1 + F inliers)")
        axes[row, 1].add_patch(plt.Rectangle((n_real - 0.5, -0.5), len(out_idx), len(M), fill=False, ec="red", lw=2.5))
        axes[row, 1].add_patch(plt.Rectangle((-0.5, n_real - 0.5), len(M), len(out_idx), fill=False, ec="red", lw=2.5))
        for a in range(len(M)):
            for b in range(len(M)):
                if a != b and (a >= n_real or b >= n_real):
                    axes[row, 1].text(b, a, M[a, b], ha="center", va="center", fontsize=6, color="w")
        axes[row, 1].set_title(f"{name}: F-RANSAC inlier matrix (outlier rows/columns boxed)")
    save(figure, "task25_connectivity_graphs.png")

    figure = plt.figure(figsize=(17, 14))
    for row, (name, result) in enumerate(results.items()):
        images, _, _, n_real, out_idx, _ = info[name]
        size = images[0].shape[1::-1]
        for col, (elev, azim, view) in enumerate([(20, -60, "oblique"), (88, -90, "top")]):
            sfm.plot_model(figure.add_subplot(2, 2, 2 * row + col + 1, projection="3d"), result["sfm"], result["tracks"],
                           result["colors"], size, elev, azim,
                           f"{name} ({view}): {len(result['sfm'].cams)}/{len(images)} cameras registered; outliers {out_idx} have none")
        slug = SLUGS[name]
        saved = sfm.save_ply(OUTPUT_DIR / f"task25_{slug}_with_outliers.ply", result["sfm"], result["tracks"], result["colors"], size)
        print(f"Saved task25_{slug}_with_outliers.ply ({saved} points + {len(result['sfm'].cams)} frustums)")
    save(figure, "task25_reconstructions.png")


if __name__ == "__main__":
    main()
