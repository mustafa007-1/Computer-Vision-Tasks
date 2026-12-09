"""Shared object-detection code for tasks 26-27 (Lab 11).

Test set: 12 PASCAL VOC 2007 *test* images with their Pascal VOC XML annotations (images/voc2007/).
Neither detector saw these images during training (both were trained on COCO). The 20 VOC classes all exist
in COCO under slightly different names (aeroplane = airplane, tvmonitor = tv, ...), so evaluation uses them.
VOC "difficult" objects are ignored: finding one is not rewarded and missing one is not a false negative.

Detectors: YOLOv8n (ultralytics, single-stage) and Faster R-CNN ResNet-50 FPN (torchvision, two-stage),
both COCO-pretrained. Needs: pip install -r requirements-detection.txt
"""
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VOC_DIR = PROJECT_ROOT / "images" / "voc2007"
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt"

VOC2COCO = {"aeroplane": "airplane", "bicycle": "bicycle", "bird": "bird", "boat": "boat", "bottle": "bottle",
            "bus": "bus", "car": "car", "cat": "cat", "chair": "chair", "cow": "cow", "diningtable": "dining table",
            "dog": "dog", "horse": "horse", "motorbike": "motorcycle", "person": "person",
            "pottedplant": "potted plant", "sheep": "sheep", "sofa": "couch", "train": "train", "tvmonitor": "tv"}
EVAL_CLASSES = sorted(VOC2COCO.values())

TEST_SET = [  # (VOC image id, what makes it interesting)
    ("008259", "street: horse cart, cars, people (occlusion)"),
    ("008895", "street: bus, cars, cyclist (small distant cars)"),
    ("003459", "dinner party: people, bottles, chairs (heavy occlusion)"),
    ("001419", "kids on the floor with stacking cups (unusual objects)"),
    ("007835", "living room: tv, chairs (indoor clutter)"),
    ("009768", "farm: horses, cows, rider (small animals)"),
    ("002242", "city street: car, bus, people (busy scene)"),
    ("009854", "HARD - dense crowd in a restaurant"),
    ("006471", "HARD - crowd seen from above (tiny people, unusual viewpoint)"),
    ("008910", "HARD - highway with many small distant cars"),
    ("008055", "HARD - tiny aeroplanes in a cloudy sky"),
    ("003245", "HARD - low-light stage"),
]
IDS = [i for i, _ in TEST_SET]
HARD = [i for i, d in TEST_SET if d.startswith("HARD")]
CONF_OP = 0.40  # operating point for counts and pictures


# ------------------------------------------------------------------ data
def parse_voc(path):
    root = ET.parse(path).getroot()
    boxes, labels, difficult, truncated = [], [], [], []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        boxes.append([float(b.find(k).text) - 1 for k in ("xmin", "ymin", "xmax", "ymax")])  # 1-based -> 0-based
        labels.append(VOC2COCO[obj.find("name").text])
        difficult.append(obj.find("difficult").text == "1")
        truncated.append(obj.find("truncated").text == "1")
    return dict(boxes=np.array(boxes, np.float32).reshape(-1, 4), labels=np.array(labels), difficult=np.array(difficult),
                truncated=np.array(truncated))


def load_test_set():
    images = {i: cv2.imread(str(VOC_DIR / f"{i}.jpg")) for i in IDS}
    gt = {i: parse_voc(VOC_DIR / f"{i}.xml") for i in IDS}
    return images, gt


def size_bucket(boxes):
    """COCO convention: small < 32^2, medium < 96^2, large >= 96^2 pixels."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return np.where(area < 32 ** 2, "small", np.where(area < 96 ** 2, "medium", "large"))


# ------------------------------------------------------------------ drawing
def _palette():
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    return {c: tuple(int(255 * v) for v in cmap(k % 20)[:3][::-1]) for k, c in enumerate(EVAL_CLASSES)}


CLASS_COLOR = _palette()


def color_of(name):
    if name not in CLASS_COLOR:  # non-VOC COCO classes (cup, handbag, ...): stable extra colour
        rng = np.random.default_rng(sum(map(ord, name)))
        CLASS_COLOR[name] = tuple(int(v) for v in rng.integers(60, 230, 3))
    return CLASS_COLOR[name]


def draw_boxes(image, boxes, labels, scores=None, colors=None, thick=2, dashed=None):
    """Colour-coded boxes; each gets a filled tag with the class name (+ confidence %)."""
    output = image.copy()
    font_scale = max(0.4, output.shape[0] / 900)
    for k, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        col = colors[k] if colors is not None else color_of(label)
        if dashed is not None and dashed[k]:  # dashed rectangle (missed objects)
            for p, q in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
                n = max(1, int(np.hypot(q[0] - p[0], q[1] - p[1]) // 8))
                for s in range(0, n, 2):
                    a = (int(p[0] + (q[0] - p[0]) * s / n), int(p[1] + (q[1] - p[1]) * s / n))
                    e = (int(p[0] + (q[0] - p[0]) * min(s + 1, n) / n), int(p[1] + (q[1] - p[1]) * min(s + 1, n) / n))
                    cv2.line(output, a, e, col, thick)
        else:
            cv2.rectangle(output, (x1, y1), (x2, y2), col, thick)
        text = label if scores is None or scores[k] is None else f"{label} {100 * scores[k]:.0f}%"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = y1 - 2 if y1 - th - 4 > 0 else y1 + th + 4  # tag above the box, inside if there is no room
        cv2.rectangle(output, (x1, ty - th - 2), (x1 + tw + 2, ty + base - 1), col, -1)
        luminance = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
        cv2.putText(output, text, (x1 + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0) if luminance > 140 else (255, 255, 255), 1, cv2.LINE_AA)
    return output


# ------------------------------------------------------------------ detectors
class Detectors:
    """YOLOv8n + Faster R-CNN. Every detection is returned as dict(boxes Nx4 xyxy, scores N, labels N)."""

    def __init__(self):
        import torch
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
        from ultralytics import YOLO

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = DATA_DIR / "yolov8n.pt"
        if not weights.exists():
            DATA_DIR.mkdir(exist_ok=True)
            print(f"Downloading {YOLO_URL}")
            urllib.request.urlretrieve(YOLO_URL, weights)
        self.yolo = YOLO(str(weights))
        fr_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT  # COCO, box mAP 37.0 (downloads ~160 MB once)
        self.frcnn = fasterrcnn_resnet50_fpn(weights=fr_weights).eval().to(self.device)
        self.fr_cats = fr_weights.meta["categories"]  # 91 entries incl. '__background__' and 'N/A' gaps

    def params(self):
        count = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
        return count(self.yolo.model), count(self.frcnn)

    def yolo_raw(self, image, conf=0.40, iou=0.50):
        return self.yolo.predict(image, conf=conf, iou=iou, device=self.device, verbose=False)[0]

    def run_yolo(self, image, conf=0.25, iou=0.50, max_det=300, imgsz=640):
        r = self.yolo.predict(image, conf=conf, iou=iou, max_det=max_det, imgsz=imgsz, device=self.device, verbose=False)[0]
        return dict(boxes=r.boxes.xyxy.cpu().numpy(), scores=r.boxes.conf.cpu().numpy(),
                    labels=np.array([r.names[int(c)] for c in r.boxes.cls.cpu().numpy()], dtype=object).astype(str))

    def to_tensor(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)

    def frcnn_native(self, image, conf=0.05, nms=0.5, max_det=100):
        """torchvision's own post-processing with the given score threshold / NMS IoU / max detections."""
        heads = self.frcnn.roi_heads
        old = (heads.score_thresh, heads.nms_thresh, heads.detections_per_img)
        heads.score_thresh, heads.nms_thresh, heads.detections_per_img = conf, nms, max_det
        with self.torch.no_grad():
            out = self.frcnn([self.to_tensor(image)])[0]
        heads.score_thresh, heads.nms_thresh, heads.detections_per_img = old
        return out

    def frcnn_raw(self, image):
        """One heavy pass: every class-specific box with score >= 0.001, NMS switched off (IoU 1.0)."""
        return self.frcnn_native(image, conf=0.001, nms=1.0, max_det=100000)

    def frcnn_post(self, raw, conf, nms, max_det=300):
        """Same steps as torchvision's postprocess_detections: score filter -> class-wise NMS -> top boxes."""
        from torchvision.ops import batched_nms
        keep = self.torch.where(raw["scores"] >= conf)[0]
        b, s, l = raw["boxes"][keep], raw["scores"][keep], raw["labels"][keep]
        keep = batched_nms(b, s, l, nms)[:max_det]
        return dict(boxes=b[keep].cpu().numpy(), scores=s[keep].cpu().numpy(),
                    labels=np.array([self.fr_cats[int(i)] for i in l[keep].cpu().numpy()]))

    def sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def latency(self, fn, images, reps=3):
        """Mean and std of end-to-end ms per image after 2 warm-up runs."""
        for image in images[:2]:
            fn(image)
        times = []
        for _ in range(reps):
            for image in images:
                self.sync()
                start = time.perf_counter()
                fn(image)
                self.sync()
                times.append(1000 * (time.perf_counter() - start))
        return float(np.mean(times)), float(np.std(times))


# ------------------------------------------------------------------ evaluation
def filt(det, conf):
    keep = det["scores"] >= conf
    return {k: v[keep] for k, v in det.items()}


def voc_only(det):
    keep = np.isin(det["labels"], EVAL_CLASSES)
    return {k: v[keep] for k, v in det.items()}


def box_iou(A, B):
    """Vectorized pairwise IoU: A (N, 4), B (M, 4) as [xmin, ymin, xmax, ymax] -> (N, M) matrix."""
    A = np.asarray(A, np.float64).reshape(-1, 4)
    B = np.asarray(B, np.float64).reshape(-1, 4)
    ix1, iy1 = np.maximum(A[:, None, 0], B[None, :, 0]), np.maximum(A[:, None, 1], B[None, :, 1])
    ix2, iy2 = np.minimum(A[:, None, 2], B[None, :, 2]), np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def match(det, gt, thr=0.5):
    """Greedy matching for one image, highest score first: each detection takes the unmatched, non-difficult
    ground-truth box of the SAME class with the highest IoU if that IoU >= thr (TP); otherwise FP, or ignored
    (-1) if it overlaps a 'difficult' object. Returns status per detection and a 'found' flag per GT box."""
    n = len(det["scores"])
    status, found = np.zeros(n, int), np.zeros(len(gt["labels"]), bool)
    if n == 0:
        return status, found
    iou = box_iou(det["boxes"], gt["boxes"]) if len(gt["labels"]) else np.zeros((n, 0))
    for k in np.argsort(-det["scores"], kind="stable"):
        same = gt["labels"] == det["labels"][k]
        cand = np.where(same & ~gt["difficult"] & ~found, iou[k], -1.0)
        j = int(np.argmax(cand)) if cand.size else -1
        if j >= 0 and cand[j] >= thr:
            status[k], found[j] = 1, True
        elif cand.size and np.any(same & gt["difficult"] & (iou[k] >= thr)):
            status[k] = -1
    return status, found


def count_dup_pairs(det, thr=0.5):
    """Pairs of boxes of the same class with IoU >= thr (duplicates left after NMS)."""
    iou = box_iou(det["boxes"], det["boxes"])
    same = det["labels"][:, None] == det["labels"][None, :]
    return int(np.triu((iou >= thr) & same, 1).sum())


def evaluate_set(dets, gt, thr=0.5):
    tp = fp = fn = 0
    for i in IDS:
        status, found = match(voc_only(dets[i]), gt[i], thr)
        tp += (status == 1).sum()
        fp += (status == 0).sum()
        fn += (~found & ~gt[i]["difficult"]).sum()
    return int(tp), int(fp), int(fn)
