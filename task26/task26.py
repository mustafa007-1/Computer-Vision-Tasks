"""Lab 11 - Task 1: pretrained object detector inference, bounding-box visualization and threshold filtering.

Steps: load 12 multi-object PASCAL VOC 2007 test images + Pascal VOC XML ground truth (images/voc2007) ->
YOLOv8n (ultralytics) and Faster R-CNN ResNet-50 FPN (torchvision), both COCO-pretrained -> parse boxes
[xmin, ymin, xmax, ymax], class names and scores from the raw outputs -> colour-coded boxes with
class + confidence tags, ground truth vs predictions side by side -> confidence {0.15, 0.40, 0.70} x
NMS IoU {0.30, 0.50, 0.75}: total detections, duplicate boxes left after NMS, TP / FP / recall.

    pip install -r requirements-detection.txt   # torch, torchvision, ultralytics
    python task26/task26.py                      # downloads yolov8n.pt (6 MB) and the Faster R-CNN weights (160 MB) once
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detection as det  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent
CONFS, NMSS = [0.15, 0.40, 0.70], [0.30, 0.50, 0.75]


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


def main():
    print("--- Task 26 (Lab 11 Task 1): detector inference, visualization and thresholds ---")
    images, gt = det.load_test_set()

    # 1.1 test set
    print(f"{'image':>6} | {'size':>7} | {'objects':>7} | {'difficult':>9} | small/medium/large | truncated | classes")
    totals = np.zeros(3, int)
    for i, note in det.TEST_SET:
        g = gt[i]
        keep = ~g["difficult"]
        sizes = det.size_bucket(g["boxes"][keep])
        counts = [(sizes == s).sum() for s in ("small", "medium", "large")]
        totals += counts
        print(f"{i:>6} | {images[i].shape[1]:>3}x{images[i].shape[0]:<3} | {keep.sum():>7} | {g['difficult'].sum():>9} | "
              f"{counts[0]:>5}/{counts[1]:>2}/{counts[2]:<9} | {g['truncated'][keep].sum():>9} | {', '.join(sorted(set(g['labels'][keep])))}")
    n_obj = sum((~gt[i]["difficult"]).sum() for i in det.IDS)
    print(f"{len(det.IDS)} images | {n_obj} evaluated objects | small/medium/large = {totals[0]}/{totals[1]}/{totals[2]}")
    figure, axes = plt.subplots(3, 4, figsize=(20, 12))
    for axis, (i, note) in zip(axes.ravel(), det.TEST_SET):
        g = gt[i]
        labels = [l + (" (difficult)" if d else "") for l, d in zip(g["labels"], g["difficult"])]
        show(axis, det.draw_boxes(images[i], g["boxes"], labels), f"{i}: {note}\nground truth: {len(labels)} boxes")
    figure.suptitle("Test set with ground-truth boxes (PASCAL VOC 2007 test)", fontsize=14)
    save(figure, "task26_test_set.png")

    # 1.2 detectors
    models = det.Detectors()
    p_yolo, p_frcnn = models.params()
    print(f"\nDevice: {models.device} | YOLOv8n {p_yolo:.1f} M parameters (single-stage) | "
          f"Faster R-CNN {p_frcnn:.1f} M parameters (two-stage)")
    heads = models.frcnn.roi_heads
    print(f"Faster R-CNN defaults: score threshold {heads.score_thresh}, NMS IoU {heads.nms_thresh}, "
          f"max {heads.detections_per_img} detections")

    # 1.3 raw output -> parsed arrays
    i = det.IDS[0]
    r = models.yolo_raw(images[i])
    print(f"\nYOLOv8n raw output for {i}: boxes.xyxy {tuple(r.boxes.xyxy.shape)}, boxes.cls {tuple(r.boxes.cls.shape)}, "
          f"boxes.conf {tuple(r.boxes.conf.shape)}; first row (x1, y1, x2, y2, conf, class): "
          f"{np.round(r.boxes.data[0].cpu().numpy(), 2).tolist()}")
    o = models.frcnn_native(images[i], conf=0.40, nms=0.50)
    print(f"Faster R-CNN raw output for {i}: " + ", ".join(f"'{k}' {tuple(v.shape)}" for k, v in o.items()))
    start = time.time()
    det_y = {k: models.run_yolo(images[k], conf=0.001, iou=0.50) for k in det.IDS}
    raw_f = {k: models.frcnn_raw(images[k]) for k in det.IDS}
    det_f = {k: models.frcnn_post(raw_f[k], 0.001, 0.50) for k in det.IDS}
    print(f"Inference on {len(det.IDS)} images with both detectors: {time.time() - start:.1f} s")
    for k in det.IDS[:3]:  # our re-implemented post-processing must equal torchvision's built-in one
        a, b = models.frcnn_native(images[k], conf=0.40, nms=0.50, max_det=300), models.frcnn_post(raw_f[k], 0.40, 0.50)
        assert len(a["boxes"]) == len(b["boxes"]) and np.allclose(a["boxes"].cpu().numpy(), b["boxes"], atol=1e-3)
    print("Check passed: one raw Faster R-CNN pass + our post-processing == torchvision's own post-processing")
    d = det.filt(det_f[i], 0.40)
    print(f"\nParsed Faster R-CNN detections for {i} (conf >= 0.40):")
    print(f"{'xmin':>8} {'ymin':>8} {'xmax':>8} {'ymax':>8}  {'class':<14} score")
    for box, label, score in zip(d["boxes"], d["labels"], d["scores"]):
        print(f"{box[0]:8.1f} {box[1]:8.1f} {box[2]:8.1f} {box[3]:8.1f}  {label:<14} {score:.2f}")

    # 1.4 side by side: ground truth | YOLOv8n | Faster R-CNN
    for part, ids in ((1, det.IDS[:6]), (2, det.IDS[6:])):
        figure, axes = plt.subplots(len(ids), 3, figsize=(18, 4.6 * len(ids)))
        for row, k in zip(axes, ids):
            g = gt[k]
            show(row[0], det.draw_boxes(images[k], g["boxes"], g["labels"]), f"{k} GROUND TRUTH ({len(g['labels'])} boxes)")
            for axis, (name, dets) in zip(row[1:], (("YOLOv8n", det_y), ("Faster R-CNN", det_f))):
                d = det.filt(dets[k], 0.40)
                show(axis, det.draw_boxes(images[k], d["boxes"], d["labels"], d["scores"]),
                     f"{k} {name}: {len(d['labels'])} detections (conf >= 0.40, NMS 0.50)")
        save(figure, f"task26_gt_vs_predictions_{part}.png")

    # 1.5 confidence x NMS experiment
    rows = []
    for conf in CONFS:
        for nms in NMSS:
            for name in ("YOLOv8n", "Faster R-CNN"):
                dets = ({k: models.run_yolo(images[k], conf=conf, iou=nms) for k in det.IDS} if name == "YOLOv8n"
                        else {k: models.frcnn_post(raw_f[k], conf, nms) for k in det.IDS})
                tp, fp, fn = det.evaluate_set(dets, gt, 0.5)
                rows.append(dict(detector=name, conf=conf, nms_iou=nms, detections=sum(len(x["scores"]) for x in dets.values()),
                                 duplicate_pairs=sum(det.count_dup_pairs(x) for x in dets.values()), TP=tp, FP=fp, FN=fn,
                                 precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3)))
    with open(OUTPUT_DIR / "task26_threshold_experiment.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ("YOLOv8n", "Faster R-CNN"):
        print(f"\n{name}: conf | NMS IoU | detections | duplicate pairs | TP | FP | FN | precision | recall")
        for r in rows:
            if r["detector"] == name:
                print(f"   {r['conf']:.2f} | {r['nms_iou']:.2f} | {r['detections']:>10} | {r['duplicate_pairs']:>15} | "
                      f"{r['TP']:>2} | {r['FP']:>3} | {r['FN']:>2} | {r['precision']:.3f} | {r['recall']:.3f}")
    print("Saved task26_threshold_experiment.csv")
    figure, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    for axis, col, title in zip(axes, ("detections", "duplicate_pairs", "recall"),
                                ("total detections", "duplicate pairs left after NMS", "recall at IoU 0.50")):
        for name, style in (("YOLOv8n", "-"), ("Faster R-CNN", "--")):
            for nms, marker in zip(NMSS, "os^"):
                sel = [r for r in rows if r["detector"] == name and r["nms_iou"] == nms]
                axis.plot([r["conf"] for r in sel], [r[col] for r in sel], style, marker=marker, label=f"{name}, NMS {nms}")
        axis.set_xlabel("confidence threshold")
        axis.set_xticks(CONFS)
        axis.set_title(title)
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    save(figure, "task26_threshold_effects.png")
    k = "009854"
    figure, axes = plt.subplots(3, 3, figsize=(18, 13))
    for r_, conf in enumerate(CONFS):
        for c_, nms in enumerate(NMSS):
            d = models.run_yolo(images[k], conf=conf, iou=nms)
            show(axes[r_, c_], det.draw_boxes(images[k], d["boxes"], d["labels"], d["scores"]),
                 f"conf {conf:.2f}, NMS IoU {nms:.2f}: {len(d['scores'])} boxes, {det.count_dup_pairs(d)} duplicate pairs")
    figure.suptitle(f"YOLOv8n on {k} (dense restaurant crowd): rows = confidence threshold, columns = NMS IoU threshold", fontsize=14)
    save(figure, "task26_conf_nms_grid.png")


if __name__ == "__main__":
    main()
