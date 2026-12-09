"""Lab 11 - Task 2: evaluation metrics, PR curves, detector comparison and failure-case analysis.

Steps: vectorized IoU (checked against torchvision) -> greedy matching at IoU >= 0.50 and >= 0.75 ->
TP / FP / FN -> Precision, Recall, F1 across confidence thresholds, AP (all-point interpolation), PR curves,
mAP@0.50 (+ mAP@0.75 and pooled AP) -> YOLOv8n vs Faster R-CNN: mAP and per-image latency (FPS) ->
exported metrics (.csv / .json) -> failure analysis: misses by object size, false positives by type,
the 5 hard images (crowds, small objects, low light) and two simple fixes.

    pip install -r requirements-detection.txt
    python task27/task27.py           # full latency measurement (3 timed passes)
    python task27/task27.py --quick   # 1 timed pass (used by the tests)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "task26"))
import detection as det  # noqa: E402

SIZES = ("small", "medium", "large")
FP_KINDS = ("duplicate", "localization", "classification", "background")


def show(axis, image, title=""):
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(title, fontsize=10)
    axis.axis("off")


def save(figure, name):
    path = OUTPUT_DIR / name
    figure.tight_layout()
    figure.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path.name}")


def write_csv(name, rows):
    with open(OUTPUT_DIR / name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {name}")


def pr_curve(scores, tp, n_gt):
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    return ctp / max(n_gt, 1), ctp / np.maximum(ctp + cfp, 1), scores[order]


def average_precision(recall, precision):
    """All-point interpolated AP: area under the precision envelope (VOC 2010+ / COCO style)."""
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.maximum.accumulate(np.concatenate([[0.0], precision, [0.0]])[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def collect(dets, gt, thr):
    """All evaluable detections of the test set with their TP/FP status (ignored ones dropped)."""
    S, T, C = [], [], []
    for i in det.IDS:
        d = det.voc_only(dets[i])
        status, _ = det.match(d, gt[i], thr)
        keep = status >= 0
        S.append(d["scores"][keep])
        T.append(status[keep])
        C.append(d["labels"][keep])
    n_gt = {c: int(sum(((gt[i]["labels"] == c) & ~gt[i]["difficult"]).sum() for i in det.IDS)) for c in det.EVAL_CLASSES}
    return np.concatenate(S), np.concatenate(T), np.concatenate(C), n_gt


def fp_kinds(d, g, status):
    iou = det.box_iou(d["boxes"], g["boxes"]) if len(g["labels"]) else np.zeros((len(status), 0))
    kinds = []
    for k in np.where(status == 0)[0]:
        same = g["labels"] == d["labels"][k]
        if np.any(same & (iou[k] >= 0.5)):
            kinds.append("duplicate")  # the object was already matched by another box
        elif np.any(same & (iou[k] >= 0.1)):
            kinds.append("localization")  # right class, badly placed box
        elif np.any(~same & (iou[k] >= 0.5)):
            kinds.append("classification")  # on a real object, wrong class
        else:
            kinds.append("background")
    return kinds


def analyse(i, d_all, gt):
    d = det.voc_only(det.filt(d_all, det.CONF_OP))
    g = gt[i]
    status, found = det.match(d, g, 0.5)
    ok = ~g["difficult"]
    sizes = det.size_bucket(g["boxes"])
    res = dict(image=i, GT=int(ok.sum()), TP=int((status == 1).sum()), FP=int((status == 0).sum()), FN=int((~found & ok).sum()))
    for s in SIZES:
        res[f"GT_{s}"] = int((ok & (sizes == s)).sum())
        res[f"FN_{s}"] = int((~found & ok & (sizes == s)).sum())
    res["FN_truncated"] = int((~found & ok & g["truncated"]).sum())
    for kind in FP_KINDS:
        res[f"FP_{kind}"] = 0
    for kind in fp_kinds(d, g, status):
        res[f"FP_{kind}"] += 1
    return res


def tp_fp_fn_image(image, d_all, g):
    d = det.voc_only(det.filt(d_all, det.CONF_OP))
    status, found = det.match(d, g, 0.5)
    miss = ~found & ~g["difficult"]
    k = status >= 0
    boxes = list(d["boxes"][k]) + list(g["boxes"][miss])
    labels = [f"{'TP' if s == 1 else 'FP'} {l}" for s, l in zip(status[k], d["labels"][k])] + [f"FN {l}" for l in g["labels"][miss]]
    scores = list(d["scores"][k]) + [None] * int(miss.sum())
    colors = [(0, 200, 0) if s == 1 else (0, 0, 255) for s in status[k]] + [(0, 220, 255)] * int(miss.sum())
    dashed = [False] * int(k.sum()) + [True] * int(miss.sum())
    out = det.draw_boxes(image, boxes, labels, scores, colors, 2, dashed)
    return out, int((status == 1).sum()), int((status == 0).sum()), int(miss.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="one timed pass for the latency measurement")
    args = parser.parse_args()
    print("--- Task 27 (Lab 11 Task 2): metrics, PR curves, detector comparison and failure analysis ---")
    images, gt = det.load_test_set()
    models = det.Detectors()
    raw_f = {i: models.frcnn_raw(images[i]) for i in det.IDS}
    dets = {"YOLOv8n": {i: models.run_yolo(images[i], conf=0.001, iou=0.50) for i in det.IDS},
            "Faster R-CNN": {i: models.frcnn_post(raw_f[i], 0.001, 0.50) for i in det.IDS}}

    # 2.1 IoU
    import torch
    from torchvision.ops import box_iou as tv_box_iou
    A, B = np.array([[0, 0, 10, 10]]), np.array([[5, 5, 15, 15], [0, 0, 10, 10], [20, 20, 30, 30]])
    print(f"2.1 IoU([0,0,10,10], [5,5,15,15]) = 25 / 175 = {25 / 175:.4f} | box_iou gives {det.box_iou(A, B).round(4).tolist()}")
    i = det.IDS[2]
    d = det.voc_only(det.filt(dets["Faster R-CNN"][i], det.CONF_OP))
    M = det.box_iou(d["boxes"], gt[i]["boxes"])
    ref = tv_box_iou(torch.tensor(d["boxes"]), torch.tensor(gt[i]["boxes"])).numpy()
    assert np.allclose(M, ref, atol=1e-5)
    print(f"    {i}: IoU matrix {M.shape} (predictions x ground truth), max |ours - torchvision| = {np.abs(M - ref).max():.1e}")
    for c in sorted(set(gt[i]["labels"])):
        gm, pm = gt[i]["labels"] == c, d["labels"] == c
        best = det.box_iou(d["boxes"][pm], gt[i]["boxes"][gm]).max(0) if pm.any() else np.zeros(gm.sum())
        print(f"    per-class best IoU of each ground-truth {c:>12}: {np.round(best, 2).tolist()}")

    # 2.2 TP / FP / FN
    rows, totals = [], {}
    for i in det.IDS:
        row = dict(image=i, GT=int((~gt[i]["difficult"]).sum()))
        for name, short in (("YOLOv8n", "Y"), ("Faster R-CNN", "F")):
            d = det.voc_only(det.filt(dets[name][i], det.CONF_OP))
            for thr in (0.5, 0.75):
                status, found = det.match(d, gt[i], thr)
                for key, value in ((f"{short}_TP@{thr}", (status == 1).sum()), (f"{short}_FP@{thr}", (status == 0).sum()),
                                   (f"{short}_FN@{thr}", (~found & ~gt[i]["difficult"]).sum())):
                    row[key] = int(value)
                    totals[key] = totals.get(key, 0) + int(value)
        rows.append(row)
    write_csv("task27_tp_fp_fn_per_image.csv", rows)
    print("\n2.2 TP / FP / FN at conf >= 0.40 (20 VOC classes):")
    for name, short in (("YOLOv8n", "Y"), ("Faster R-CNN", "F")):
        for thr in (0.5, 0.75):
            tp, fp, fn = totals[f"{short}_TP@{thr}"], totals[f"{short}_FP@{thr}"], totals[f"{short}_FN@{thr}"]
            print(f"   {name:>12} @IoU {thr}: TP {tp:3d}  FP {fp:3d}  FN {fn:3d} -> precision {tp / max(tp + fp, 1):.3f}, recall {tp / max(tp + fn, 1):.3f}")
    figure, axes = plt.subplots(2, 2, figsize=(18, 12))
    for row, i in zip(axes, ("003459", "008895")):
        for axis, name in zip(row, dets):
            out, tp, fp, fn = tp_fp_fn_image(images[i], dets[name][i], gt[i])
            show(axis, out, f"{i} {name} @IoU 0.50: TP {tp} (green), FP {fp} (red), FN {fn} (yellow dashed)")
    save(figure, "task27_tp_fp_fn.png")

    # 2.3 AP / PR / F1
    assert abs(average_precision(*pr_curve(np.array([.9, .8]), np.array([1, 1]), 2)[:2]) - 1.0) < 1e-9
    assert abs(average_precision(*pr_curve(np.array([.9, .8]), np.array([0, 1]), 2)[:2]) - 0.25) < 1e-9
    metrics, per_class = {}, []
    for name in dets:
        metrics[name] = {}
        for thr in (0.5, 0.75):
            S, T, C, n_gt = collect(dets[name], gt, thr)
            aps = {}
            for c in det.EVAL_CLASSES:
                if n_gt[c] == 0:
                    continue  # class absent from the test set -> no AP
                m = C == c
                rec, prec, _ = pr_curve(S[m], T[m], n_gt[c]) if m.any() else (np.array([0.0]), np.array([0.0]), None)
                aps[c] = average_precision(rec, prec)
                per_class.append(dict(detector=name, iou=thr, cls=c, objects=n_gt[c], AP=round(aps[c], 4)))
            rec, prec, _ = pr_curve(S, T, sum(n_gt.values()))
            metrics[name][thr] = dict(S=S, T=T, C=C, n_gt=n_gt, AP=aps, mAP=float(np.mean(list(aps.values()))),
                                      pooled=average_precision(rec, prec))
    write_csv("task27_per_class_ap.csv", per_class)
    present = list(metrics["YOLOv8n"][0.5]["AP"])
    n_gt = metrics["YOLOv8n"][0.5]["n_gt"]
    print(f"\n2.3 {'class':>12} | objects | YOLO AP@.5 | YOLO AP@.75 | FRCNN AP@.5 | FRCNN AP@.75")
    for c in present:
        print(f"    {c:>12} | {n_gt[c]:>7} | {metrics['YOLOv8n'][0.5]['AP'][c]:>10.3f} | {metrics['YOLOv8n'][0.75]['AP'][c]:>11.3f} | "
              f"{metrics['Faster R-CNN'][0.5]['AP'][c]:>11.3f} | {metrics['Faster R-CNN'][0.75]['AP'][c]:>12.3f}")
    for name in dets:
        print(f"   {name:>12}: mAP@0.50 = {metrics[name][0.5]['mAP']:.3f} | mAP@0.75 = {metrics[name][0.75]['mAP']:.3f} | "
              f"pooled AP (all objects in one ranking) @0.50 = {metrics[name][0.5]['pooled']:.3f}")
    single = [c for c in present if n_gt[c] == 1]
    print(f"   Note: {len(single)} of {len(present)} classes have ONE object ({', '.join(single)}); each moves mAP by up to {1 / len(present):.3f}")
    thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)
    prf = {}
    figure, axes = plt.subplots(1, 3, figsize=(19, 5))
    for name, style in (("YOLOv8n", "-"), ("Faster R-CNN", "--")):
        m = metrics[name][0.5]
        total = sum(m["n_gt"].values())
        P, R, F = [], [], []
        for t in thresholds:
            keep = m["S"] >= t
            tp = m["T"][keep].sum()
            P.append(tp / max(keep.sum(), 1))
            R.append(tp / total)
            F.append(2 * P[-1] * R[-1] / max(P[-1] + R[-1], 1e-12))
        best = int(np.argmax(F))
        prf[name] = dict(P=P, R=R, F=F, best=(float(thresholds[best]), float(F[best])))
        axes[0].plot(thresholds, P, style, label=name)
        axes[1].plot(thresholds, R, style, label=name)
        axes[2].plot(thresholds, F, style, label=f"{name} (best F1 {F[best]:.3f} at conf {thresholds[best]:.2f})")
        axes[2].plot(thresholds[best], F[best], "k*", ms=12)
        print(f"   {name:>12}: conf 0.15 / 0.40 / 0.70 -> P {P[2]:.3f}/{P[7]:.3f}/{P[13]:.3f}, R {R[2]:.3f}/{R[7]:.3f}/{R[13]:.3f}, "
              f"F1 {F[2]:.3f}/{F[7]:.3f}/{F[13]:.3f} | best F1 {F[best]:.3f} at conf {thresholds[best]:.2f}")
    for axis, title in zip(axes, ("Precision", "Recall", "F1-score")):
        axis.set_title(f"{title} vs confidence threshold (IoU 0.50)")
        axis.set_xlabel("confidence threshold")
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=9)
    save(figure, "task27_precision_recall_f1_vs_confidence.png")
    top4 = sorted(present, key=lambda c: -n_gt[c])[:4]
    figure, axes = plt.subplots(1, 5, figsize=(26, 5))
    for name, col in (("YOLOv8n", "tab:blue"), ("Faster R-CNN", "tab:orange")):
        m = metrics[name][0.5]
        rec, prec, scores = pr_curve(m["S"], m["T"], sum(m["n_gt"].values()))
        axes[0].plot(rec, prec, color=col, label=name)
        k = np.searchsorted(-scores, -det.CONF_OP)
        axes[0].plot(rec[k - 1], prec[k - 1], "o", color=col, ms=9)
        for axis, c in zip(axes[1:], top4):
            sel = m["C"] == c
            r_, p_, _ = pr_curve(m["S"][sel], m["T"][sel], m["n_gt"][c])
            axis.plot(r_, p_, color=col, label=f"{name}: AP {m['AP'][c]:.3f}")
    axes[0].set_title("All classes pooled (dot = conf 0.40)")
    for axis, c in zip(axes[1:], top4):
        axis.set_title(f'class "{c}" ({n_gt[c]} objects)')
    for axis in axes:
        axis.set_xlabel("recall")
        axis.set_ylabel("precision")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.03)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=9, loc="lower left")
    figure.suptitle("Precision-Recall curves at IoU 0.50", fontsize=14)
    save(figure, "task27_pr_curves.png")

    # 2.4 latency + summary + export
    reps = 1 if args.quick else 3
    image_list = [images[i] for i in det.IDS]
    latency = {"YOLOv8n": models.latency(lambda im: models.run_yolo(im, conf=0.001, iou=0.5), image_list, reps),
               "Faster R-CNN": models.latency(lambda im: models.frcnn_native(im, conf=0.001, nms=0.5, max_det=300), image_list, reps)}
    p_yolo, p_frcnn = models.params()
    summary = []
    for name in dets:
        tp, fp, fn = det.evaluate_set({i: det.filt(dets[name][i], det.CONF_OP) for i in det.IDS}, gt, 0.5)
        summary.append({"detector": name, "type": "single-stage" if name == "YOLOv8n" else "two-stage",
                        "params_M": round(p_yolo if name == "YOLOv8n" else p_frcnn, 1),
                        "mAP@0.50": round(metrics[name][0.5]["mAP"], 4), "mAP@0.75": round(metrics[name][0.75]["mAP"], 4),
                        "pooled_AP@0.50": round(metrics[name][0.5]["pooled"], 4), "pooled_AP@0.75": round(metrics[name][0.75]["pooled"], 4),
                        "precision@0.40": round(tp / max(tp + fp, 1), 4), "recall@0.40": round(tp / max(tp + fn, 1), 4),
                        "F1@0.40": round(2 * tp / max(2 * tp + fp + fn, 1), 4), "TP@0.40": tp, "FP@0.40": fp, "FN@0.40": fn,
                        "best_F1": round(prf[name]["best"][1], 4), "best_F1_conf": prf[name]["best"][0],
                        "latency_ms": round(latency[name][0], 1), "latency_std_ms": round(latency[name][1], 1),
                        "FPS": round(1000 / latency[name][0], 2), "device": models.device})
    write_csv("task27_metrics_summary.csv", summary)
    with open(OUTPUT_DIR / "task27_metrics.json", "w") as handle:
        json.dump({"test_set": {"source": "PASCAL VOC 2007 test", "images": det.IDS, "classes": present},
                   "summary": summary,
                   "per_class_AP": {n: {str(t): {c: round(v, 4) for c, v in metrics[n][t]["AP"].items()} for t in (0.5, 0.75)} for n in dets}},
                  handle, indent=2)
    print("Saved task27_metrics.json")
    print("\n2.4 Summary:")
    for key in summary[0]:
        print(f"   {key:>16}: {str(summary[0][key]):>14} | {summary[1][key]}")
    figure, axes = plt.subplots(1, 3, figsize=(20, 5), gridspec_kw=dict(width_ratios=[1, 1, 2.2]))
    colors = ["tab:blue", "tab:orange"]
    x, w = np.arange(2), 0.38
    for k, name in enumerate(dets):
        for dx, thr, alpha in ((-w / 2, 0.5, 1.0), (w / 2, 0.75, 0.45)):
            value = metrics[name][thr]["mAP"]
            axes[0].bar(x[k] + dx, value, w, color=colors[k], alpha=alpha, hatch=None if thr == 0.5 else "//")
            axes[0].text(x[k] + dx, value + 0.01, f"{value:.3f}", ha="center")
    axes[0].set_xticks(x, list(dets))
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("mAP (solid @0.50, hatched @0.75)")
    axes[1].bar(x, [latency[n][0] for n in dets], color=colors, yerr=[latency[n][1] for n in dets], capsize=6)
    for k, name in enumerate(dets):
        axes[1].text(x[k], latency[name][0] * 1.02, f"{latency[name][0]:.0f} ms\n{1000 / latency[name][0]:.1f} FPS", ha="center", va="bottom")
    axes[1].set_xticks(x, list(dets))
    axes[1].set_ylim(0, max(v[0] for v in latency.values()) * 1.35)
    axes[1].set_ylabel("ms per image")
    axes[1].set_title(f"Latency per image ({models.device})")
    xc = np.arange(len(present))
    for k, name in enumerate(dets):
        axes[2].bar(xc + (k - 0.5) * w, [metrics[name][0.5]["AP"][c] for c in present], w, label=name, color=colors[k])
    axes[2].set_xticks(xc, [f"{c}\n({n_gt[c]})" for c in present], rotation=60, fontsize=8)
    axes[2].set_ylim(0, 1.18)
    axes[2].legend(loc="upper center", ncol=2)
    axes[2].set_title("AP@0.50 per class (number of objects in brackets)")
    save(figure, "task27_detector_comparison.png")

    # 2.5 failure analysis
    errors = {name: [analyse(i, dets[name][i], gt) for i in det.IDS] for name in dets}
    print("\n2.5 Error breakdown (conf 0.40, IoU 0.50):")
    for name in dets:
        s = {k: sum(r[k] for r in errors[name]) for k in errors[name][0] if k != "image"}
        sizes = " | ".join(f"{z} {s[f'GT_{z}'] - s[f'FN_{z}']}/{s[f'GT_{z}']} = {(s[f'GT_{z}'] - s[f'FN_{z}']) / max(s[f'GT_{z}'], 1):.2f}" for z in SIZES)
        easy, hard = errors[name][:7], errors[name][7:]
        rate = lambda rs, a, b: sum(r[a] for r in rs) / max(sum(r[b] for r in rs), 1)
        print(f"   {name}: recall by size: {sizes}")
        print(f"      missed {s['FN']} ({s['FN_truncated']} truncated) | false positives: " + ", ".join(f"{k} {s[f'FP_{k}']}" for k in FP_KINDS))
        print(f"      easy images recall {rate(easy, 'TP', 'GT'):.3f} | hard images recall {rate(hard, 'TP', 'GT'):.3f}")
    hard_rows = [dict(detector=name, **r) for name in dets for r in errors[name] if r["image"] in det.HARD]
    write_csv("task27_failure_cases.csv", hard_rows)
    print("   Hard images:  detector | image | GT | TP | FP | FN | small missed | FP loc/cls/bkg/dup")
    for r in hard_rows:
        print(f"   {r['detector']:>12} | {r['image']} | {r['GT']:>2} | {r['TP']:>2} | {r['FP']:>2} | {r['FN']:>2} | "
              f"{r['FN_small']:>2}/{r['GT_small']:<2} | {r['FP_localization']}/{r['FP_classification']}/{r['FP_background']}/{r['FP_duplicate']}")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for k, name in enumerate(dets):
        s = {key: sum(r[key] for r in errors[name]) for key in errors[name][0] if key != "image"}
        values = [(s[f"GT_{z}"] - s[f"FN_{z}"]) / max(s[f"GT_{z}"], 1) for z in SIZES]
        axis.bar(np.arange(3) + (k - 0.5) * 0.38, values, 0.38, label=name, color=colors[k])
        for xx, vv in zip(np.arange(3) + (k - 0.5) * 0.38, values):
            axis.text(xx, vv + 0.02, f"{vv:.2f}", ha="center")
    axis.set_xticks(range(3), list(SIZES))
    axis.set_ylim(0, 1.1)
    axis.set_ylabel("recall (conf 0.40, IoU 0.50)")
    axis.set_title("Recall by object size")
    axis.legend()
    save(figure, "task27_recall_by_object_size.png")
    notes = dict(det.TEST_SET)
    figure, axes = plt.subplots(len(det.HARD), 2, figsize=(18, 5.2 * len(det.HARD)))
    for row, i in zip(axes, det.HARD):
        for axis, name in zip(row, dets):
            out, tp, fp, fn = tp_fp_fn_image(images[i], dets[name][i], gt[i])
            show(axis, out, f"{i} {name}: TP {tp}, FP {fp}, FN {fn} ({notes[i][7:]})")
    figure.suptitle("Failure cases: green = TP, red = FP, yellow dashed = missed (FN)", fontsize=14)
    save(figure, "task27_failure_cases.png")

    def recall_on(i, d_all, conf=det.CONF_OP):
        status, found = det.match(det.voc_only(det.filt(d_all, conf)), gt[i], 0.5)
        ok = ~gt[i]["difficult"]
        return int((found & ok).sum()), int(ok.sum()), int((status == 0).sum())

    print("\n   Fix 1 - small objects (YOLOv8n): 640 px conf 0.40 | 1280 px conf 0.40 | 640 px conf 0.15")
    for i in ("008910", "006471", "009854", "008895"):
        d640 = models.run_yolo(images[i], conf=0.001, iou=0.5)
        d1280 = models.run_yolo(images[i], conf=0.001, iou=0.5, imgsz=1280)
        (a, n, fa), (b, _, fb), (c, _, fc) = recall_on(i, d640), recall_on(i, d1280), recall_on(i, d640, 0.15)
        print(f"   {i}: found {a:2d}/{n} (FP {fa}) | {b:2d}/{n} (FP {fb}) | {c:2d}/{n} (FP {fc})"
              f"   [image {images[i].shape[1]} px wide -> 1280 px = {1280 / max(images[i].shape[:2]):.1f}x upscaling]")
    i = "003245"
    bright = cv2.LUT(images[i], np.array([255 * (k / 255) ** 0.5 for k in range(256)], np.uint8))  # gamma 0.5
    print(f"   Fix 2 - low light ({i}): mean brightness {images[i].mean():.0f} -> {bright.mean():.0f} after gamma 0.5")
    for name, fn in (("YOLOv8n", lambda im: models.run_yolo(im, conf=0.001, iou=0.5)),
                     ("Faster R-CNN", lambda im: models.frcnn_post(models.frcnn_raw(im), 0.001, 0.5))):
        (a, m, fa), (b, _, fb) = recall_on(i, fn(images[i])), recall_on(i, fn(bright))
        print(f"   {name:>12}: found {a}/{m} (FP {fa}) on the original -> {b}/{m} (FP {fb}) brightened")


if __name__ == "__main__":
    main()
