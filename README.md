# Computer Vision Labs

This repository contains the Computer Vision Lab 6 – Lab 11 task implementations, numbered as one continuous series of tasks (`task1` – `task27`).

| Tasks | Lab | Topic |
|---|---|---|
| `task1` – `task7` | Lab 6 (journal) | Feature detection, description, RANSAC matching, panorama |
| `task8` – `task12` | Lab 7 (journal) | Feature matching, homography and RANSAC |
| `task13` – `task17` | Lab 7 (manual) | Staged SIFT alignment walkthrough |
| `task18` – `task20` | Lab 8 | Image classification, camera calibration, video analytics |
| `task21` – `task22` | Lab 9 | Stereo vision: rectification, disparity, depth, point cloud, depth video |
| `task23` – `task25` | Lab 10 | Structure from Motion: matching graph, incremental SfM, bundle adjustment, outlier test |
| `task26` – `task27` | Lab 11 | Object detection: YOLOv8n vs Faster R-CNN, IoU, PR curves, mAP, failure analysis |

## Setup Instructions

1. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   Lab 11 (`task26`, `task27`) also needs PyTorch and Ultralytics:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the GPU build
   pip install -r requirements-detection.txt
   ```
   Optional: `opencv-contrib-python` instead of `opencv-python` enables the WLS disparity filter in `task22` (without it the task falls back to median filtering).

2. Generate the necessary images to test the code. Since we don't have the original lab images, this script generates different synthetic test images as required by the tasks:
   ```bash
   python create_synthetic_images.py
   ```
   This creates the test images in `images/`. Alternatively, run `python download_images.py` to fetch the sample images used by the tasks. Choose one source; both scripts write to the same filenames.

   The Lab 8 calibration images (`images/calibration/right01–right14.jpg`, OpenCV's stereo sample set; `right10` does not exist) are committed to the repository.

3. Run any task from the project root or another working directory. For example:
   ```bash
   python task1/task1.py
   python task2/task2.py
   # ... similarly for task3 through task27
   ```
   Each task reads inputs from the project `images/` directory and saves generated visualizations alongside its script.

4. Run the integration tests:
   ```bash
   python -m unittest discover -s tests -v
   ```
   The tests verify that every task runs from outside the project directory, that synthetic fixtures are repeatable and that the camera calibration reproduces the reference values. Tasks 21–25 are tested on their offline `--synthetic` data. Tasks 26–27 are tested when PyTorch and Ultralytics are installed (skipped otherwise). GitHub Actions installs everything and runs the same test suite on pushes and pull requests.

## Task Implementations

Each task is implemented in its own file.

### Lab 6
- **`task1.py`:** Compares keypoints from Harris and ORB across 3 distinct images.
- **`task2.py`:** Identifies keypoints under scale/rotation transformations.
- **`task3.py`:** Extracts and reports ORB descriptor counts and dimensions.
- **`task4.py`:** Visualizes the strongest ORB keypoints comparing `nfeatures=50` and `nfeatures=500`.
- **`task5.py`:** Tests feature detection on a low-texture image and high-texture image to show practical differences.
- **`task6.py`:** Performs Robust Feature Matching with Lowe's Ratio test and RANSAC outlier rejection.
- **`task7.py`:** Multi-Image Panorama Stitching of a sequence of 3 images (left, center, right) using homographies and overlap blending.

### Lab 7 — journal
- **`task8.py`:** Feature matching under rotation — ORB descriptors and Hamming-distance matching (top 100 matches).
- **`task9.py`:** Homography with and without RANSAC — compares transforms when seeded synthetic outliers are added.
- **`task10.py`:** Planar object localization — locates the box image in the scene and draws its projected boundary.
- **`task11.py`:** BF vs. FLANN matching — compares SIFT matching strategies on a transformed image.
- **`task12.py`:** Image alignment pipeline — estimates a RANSAC homography and aligns a shifted image.

### Lab 7 — manual (staged SIFT alignment)
- **`task13.py`:** Detect SIFT keypoints and find initial FLANN descriptor matches.
- **`task14.py`:** Filter descriptor matches with Lowe's ratio test.
- **`task15.py`:** Estimate the homography with RANSAC (saved as `task15_homography.npy`).
- **`task16.py`:** Visualize RANSAC inliers and outliers.
- **`task17.py`:** Warp the source image into alignment with the target.

### Lab 8 — Image Classification, Camera Calibration & Video Analytics
- **`task18.py`:** Classical image classification. Images resized to 128×128, 80/20 stratified split, HSV colour histogram (512-D) and HOG (1764-D) features, SVM (RBF) and Random Forest, accuracy chart, confusion matrix, classification report and the most-confused class pair.
  ```bash
  python task18/task18.py                    # Imagenette subset: church, garbage truck, golf ball, parachute (~94 MB download)
  python task18/task18.py --dataset my_data  # your own dataset, one sub-folder per class
  python task18/task18.py --synthetic        # generated shapes dataset, no download
  ```
- **`task19.py`:** Camera calibration on 13 checkerboard views (9×6 inner corners) with sub-pixel corner refinement, `calibrateCamera` (K, distortion D), re-projection error, distortion field, `getOptimalNewCameraMatrix` + undistortion, and a homography that turns the tilted board into a top-down view. Reference result: fx ≈ 542.35, fy ≈ 541.62, k1 ≈ −0.28 (barrel), mean re-projection error ≈ 0.26 px.
- **`task20.py`:** Video analytics. MOG2 background subtraction, shadow removal, morphology, contour filtering, centroid tracking with IDs and trails, a count/FPS overlay and an annotated output video (plus an H.264 copy when `ffmpeg` is installed).
  ```bash
  python task20/task20.py                    # Intel sample street video (~6 MB download)
  python task20/task20.py --video clip.mp4   # your own video
  python task20/task20.py --synthetic        # generated moving shapes, no download
  ```
  Reference result on the sample video: 647 frames, 0.69 moving objects per frame on average (max 5), 19 track IDs.

### Lab 9 — Stereo Vision & 3D Reconstruction
Follows the 10 steps from class: frames → features → F → epipolar lines → rectification (task 21), then disparity → filtering → depth → point cloud → video (task 22).
- **`task21.py`:** Reads a side-by-side (SBS) stereo video with `cv2.VideoCapture` and samples a pair every 12 frames. It then:
  - matches SIFT features with FLANN + Lowe's ratio test, pooled over all sampled pairs;
  - estimates F with RANSAC (1 px), refitted on the inliers;
  - draws epipolar lines and reports the epipoles;
  - rectifies with `stereoRectifyUncalibrated` + `warpPerspective`, plus an x-only correction that keeps the true disparity scale;
  - saves the homographies to `task21_rectification.npz`.
- **`task22.py`:** Uses the same video and task 21's rectification. It then:
  - computes disparity with `StereoSGBM` (3-way), with the search range taken from the matches;
  - filters with WLS (needs `opencv-contrib-python`; otherwise median only) + a median filter;
  - converts to depth with Z = f·B/d, with invalid disparities (d ≤ 0) set to NaN;
  - builds a point cloud with `reprojectImageTo3D` and exports it as `.ply`;
  - writes a 3-panel video (rectified | disparity | depth) with temporal smoothing, plus an H.264 copy when `ffmpeg` is installed;
  - checks the result against the ground-truth disparity.
  ```bash
  python task21/task21.py                    # demo SBS video built from the Middlebury "Cones" pair (~1 MB download)
  python task21/task21.py --video sbs.mp4    # your own SBS video (--swap if left/right are swapped)
  python task21/task21.py --synthetic        # generated stereo pair, no download
  python task22/task22.py                    # same options as task21
  ```
  The demo video shows a textured ball moving towards the cameras (true disparity 22 → 70 px), with the right camera tilted by 1° pitch and 1° roll. Reference result:
  - rows aligned to 0.18 px after rectification (8.3 px before);
  - with WLS, disparity matches the Middlebury ground truth with r = 0.98, 92.6 % of pixels within 2 px;
  - the ball is measured at 22.0 / 46.1 / 69.0 px against the true 22 / 46.3 / 70 px.

### Lab 10 — Structure from Motion
The shared pipeline code is in `task23/sfm.py`.
- **`task23.py`:** Task 1, on Fountain-P11 (11 views, known K and ground-truth cameras). It:
  - matches SIFT features (8000 per image) with FLANN + ratio test across all pairs;
  - runs F + RANSAC per pair and builds the image connectivity graph (edge = ≥ 50 inliers);
  - picks the initial pair (most points triangulated at an angle ≥ 3°);
  - computes E = KᵀFK and `recoverPose`, cross-checked against the 5-point solver;
  - triangulates with `triangulatePoints` and reports the initial reprojection error.
  Reference: initial pair 4–5, 1815 inliers, 0.250 px.
- **`task24.py`:** Task 2. It:
  - builds feature tracks with union-find, dropping inconsistent tracks;
  - registers views incrementally with `solvePnPRansac` + LM refinement and triangulates new points;
  - runs bundle adjustment with `scipy.optimize.least_squares` (sparse Jacobian), reporting the error before and after;
  - plots the 3D points with camera frustums and exports a `.ply`;
  - checks the cameras against the ground truth;
  - runs the doppelganger test on Sceaux Castle: the left and right halves of one photo are matched, so every match is false.
  Reference: all 11 views registered, 7501 points, BA error 0.154 px. Camera centres are within 0.24 cm (mean) of the ground truth over a 17 m path. Doppelganger: 0 of 11 false pairs pass the edge rules, and track consistency removes the damage (inconsistent tracks 92 → 317).
- **`task25.py`:** Extra outlier test. Five unrelated images (OpenCV samples) are added to both datasets and the full pipeline is re-run. The task checks the outliers, the connectivity graph and the 3D result, and includes a stress test with the edge threshold switched off. Reference:
  - 13/13 checks pass;
  - outliers keep at most 17 (Fountain) and 22 (Sceaux) F inliers, so they get no graph edges and no cameras;
  - the Fountain cameras are unchanged against the ground truth.
  ```bash
  python task23/task23.py                    # Fountain-P11 (~25 MB download); task24/task25 also download Sceaux Castle
  python task24/task24.py --synthetic        # offline: textured room ray-cast from known cameras + a repeated-window facade
  python task25/task25.py --synthetic
  ```

### Lab 11 — Object Detection
Test set: 12 PASCAL VOC 2007 test images with Pascal VOC XML annotations, committed in `images/voc2007/`. Both detectors were trained on COCO and never saw them. The 20 VOC classes are mapped to their COCO names, and VOC "difficult" objects are ignored. The shared code is in `task26/detection.py`.
- **`task26.py`:** Task 1. It:
  - runs YOLOv8n (`ultralytics`, single-stage) and Faster R-CNN ResNet-50 FPN (`torchvision`, two-stage);
  - parses boxes, class names and scores from the raw outputs;
  - draws colour-coded boxes with class + confidence tags, next to the ground truth;
  - runs the confidence {0.15, 0.40, 0.70} × NMS IoU {0.30, 0.50, 0.75} experiment (detections, duplicate pairs, TP/FP, recall → `task26_threshold_experiment.csv`).
  Faster R-CNN runs once with NMS off, and its post-processing is re-applied per setting; this is checked to equal torchvision's own.
- **`task27.py`:** Task 2. It computes:
  - vectorized IoU, checked against `torchvision.ops.box_iou`;
  - greedy matching at IoU ≥ 0.50 / 0.75 → TP/FP/FN;
  - Precision, Recall and F1 vs confidence, AP (all-point), PR curves, mAP@0.50 / @0.75 and pooled AP;
  - latency / FPS for both detectors;
  - failure analysis: misses by object size, false positives by type, the 5 hard images, and two fixes tested (larger input, brightening).
  Metrics are exported to `task27_metrics_summary.csv` and `task27_metrics.json`.
  ```bash
  python task26/task26.py                    # downloads yolov8n.pt (6 MB) + Faster R-CNN weights (160 MB) once
  python task27/task27.py                    # --quick: one timed pass for the latency
  ```
  Reference (conf 0.40, IoU 0.50):

  | | YOLOv8n | Faster R-CNN |
  |---|---|---|
  | TP / FP / FN | 74 / 6 / 20 | 88 / 61 / 6 |
  | mAP@0.50 | 0.905 | 0.981 |
  | mAP@0.75 | 0.698 | 0.698 |
  | Pooled AP@0.50 | 0.923 | 0.889 |
  | Speed (CPU) | ≈ 60–100 ms/image | ≈ 3.3 s/image |
  | Small-object recall | 0.67 | 0.93 |

Downloaded datasets and model weights go to `data/`. Task outputs are generated when the scripts run. Both are excluded from version control.
