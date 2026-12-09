"""Shared Structure-from-Motion code for tasks 23-25 (Lab 10).

Datasets
    load_fountain()            Fountain-P11 (Strecha/EPFL): 11 views, K and ground-truth cameras (~25 MB download)
    load_sceaux()              Sceaux Castle (openMVG): 11 views of a symmetric facade with repeated windows
    load_distractors()         5 unrelated OpenCV sample images (outlier test)
    synthetic_scene()          offline stand-in: a textured room with a box, ray-cast from known cameras
    synthetic_facade()         offline stand-in for Sceaux: a wall made of one window tile repeated many times
    synthetic_distractors()    offline unrelated images
Pipeline
    extract_features -> match_all_pairs (FLANN + ratio test) -> ransac_all_pairs (F + RANSAC)
    -> build_graph -> choose_initial_pair -> build_tracks (union-find) -> SfM (PnP + triangulation + BA)
"""
import itertools
import time
import urllib.request
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
STRECHA = "https://raw.githubusercontent.com/openMVG/SfM_quality_evaluation/master/Benchmarking_Camera_Calibration_2008/"
SCEAUX = "https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/images/"
OPENCV_SAMPLES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DISTRACTORS = ["fruits.jpg", "baboon.jpg", "starry_night.jpg", "building.jpg", "home.jpg"]

RATIO = 0.75  # Lowe's ratio test
MIN_EDGE_INLIERS = 50  # an image pair is an edge of the connectivity graph if F-RANSAC keeps >= 50 matches
FLANN = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))


# ------------------------------------------------------------------ data
def download(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def resize_to(image, width):
    s = width / image.shape[1]
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR), s


def scale_K(K, s):
    """K for an image resized by s (pixel-centre convention for the principal point)."""
    K = K.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] = (K[0, 2] + 0.5) * s - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * s - 0.5
    return K


def load_fountain(width=1536):
    """Returns images, K and ground truth [(R camera-to-world, centre C), ...]."""
    base, folder = STRECHA + "fountain-P11/", DATA_DIR / "fountain"
    images, gt = [], []
    for i in range(11):
        image, s = resize_to(cv2.imread(str(download(base + f"images/{i:04d}.jpg", folder / f"{i:04d}.jpg"))), width)
        images.append(image)
        cam = np.loadtxt(download(base + f"gt_dense_cameras/{i:04d}.jpg.camera", folder / f"{i:04d}.camera"), max_rows=8)
        gt.append((cam[4:7], cam[7]))  # rows: K (3), distortion (1), R camera-to-world (3), centre C (1)
    K = scale_K(np.loadtxt(download(base + "images/K.txt", folder / "K.txt")), s)
    return images, K, gt


def load_sceaux(width=1416):
    images = []
    for k in range(11):
        name = f"100_71{k:02d}.JPG"
        image, s = resize_to(cv2.imread(str(download(SCEAUX + name, DATA_DIR / "sceaux" / name))), width)
        images.append(image)
    K = scale_K(np.array([[2905.88, 0, 1416.0], [0, 2905.88, 1064.0], [0, 0, 1]]), s)  # Kodak Z612, 2832x2128
    return images, K


def load_distractors(width=1024):
    images = [resize_to(cv2.imread(str(download(OPENCV_SAMPLES + n, DATA_DIR / "outliers" / n))), width)[0] for n in DISTRACTORS]
    return images, list(DISTRACTORS)


def random_texture(rng, h, w):
    """Multi-scale coloured noise + random shapes: rich, non-repeating SIFT texture."""
    tex = np.zeros((h, w, 3), np.float32)
    for cell in (4, 12, 40):
        small = rng.integers(0, 256, (h // cell + 2, w // cell + 2, 3)).astype(np.float32)
        tex += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) / 3
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    for _ in range(40):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y, r = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(6, 40))
        if rng.random() < 0.5:
            cv2.circle(tex, (x, y), r, color, -1)
        else:
            cv2.rectangle(tex, (x, y), (x + r, y + int(rng.integers(6, 40))), color, -1)
    return tex


def look_at(C, target):
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross(z, [0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])  # world -> camera rotation (camera y points down)


def render(planes, K, R, C, size):
    """Ray-cast textured rectangles. plane = (origin o, edge u, edge v, texture); nearest hit wins."""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = (R.T @ (np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)]))).T
    best_t = np.full(len(rays), np.inf)
    out = np.zeros((len(rays), 3), np.uint8)
    for o, eu, ev, tex in planes:
        n = np.cross(eu, ev)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((o - C) @ n) / (rays @ n)  # ray parameter where it meets the plane
            p = C + t[:, None] * rays - o
            a, b = p @ eu / (eu @ eu), p @ ev / (ev @ ev)  # position inside the rectangle (0..1)
            hit = (t > 1e-6) & (a >= 0) & (a < 1) & (b >= 0) & (b < 1) & (t < best_t)
        if not hit.any():
            continue
        th, tw = tex.shape[:2]
        n_hit, cols = int(hit.sum()), 4096  # remap maps must stay below 32767 rows: sample in 4096-wide rows
        pad = (-n_hit) % cols
        map_x = np.r_[a[hit] * (tw - 1), np.zeros(pad)].astype(np.float32).reshape(-1, cols)
        map_y = np.r_[b[hit] * (th - 1), np.zeros(pad)].astype(np.float32).reshape(-1, cols)
        out[hit] = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR).reshape(-1, 3)[:n_hit]
        best_t[hit] = t[hit]
    return out.reshape(h, w, 3)


def _room_planes(rng, facade_tile=None):
    P = lambda *xyz: np.array(xyz, float)
    tex = lambda: random_texture(rng, 512, 512)
    back = tex() if facade_tile is None else np.tile(facade_tile, (3, 8, 1))  # facade: one tile repeated 8 x 3
    planes = [(P(-5, -3, 9), P(10, 0, 0), P(0, 5, 0), back),
              (P(-5, 2, 1), P(10, 0, 0), P(0, 0, 8), tex())]  # back wall, floor
    if facade_tile is None:
        planes += [(P(-5, -3, 1), P(0, 0, 8), P(0, 5, 0), tex()), (P(5, -3, 9), P(0, 0, -8), P(0, 5, 0), tex()),
                   (P(-1, 0, 5), P(2, 0, 0), P(0, 2, 0), tex()), (P(-1, 0, 7), P(2, 0, 0), P(0, 0, -2), tex()),
                   (P(-1, 0, 7), P(0, 0, -2), P(0, 2, 0), tex()), (P(1, 0, 5), P(0, 0, 2), P(0, 2, 0), tex())]
    return planes


def synthetic_scene(n_views=9, seed=0, size=(800, 600), spread_deg=40):
    """A room (walls, floor) with a box in the middle, seen from an arc of cameras. Returns images, K, gt."""
    rng = np.random.default_rng(seed)
    planes = _room_planes(rng)
    K = np.array([[650.0, 0, size[0] / 2 - 0.5], [0, 650.0, size[1] / 2 - 0.5], [0, 0, 1]])
    target = np.array([0.0, 0.5, 6.0])
    images, gt = [], []
    for theta in np.radians(np.linspace(-spread_deg / 2, spread_deg / 2, n_views)):
        C = target + 5.5 * np.array([np.sin(theta), -0.35, -np.cos(theta)])
        R = look_at(C, target)
        images.append(render(planes, K, R, C, size))
        gt.append((R.T, C))
    return images, K, gt


def synthetic_facade(n_views=8, seed=5, size=(800, 600)):
    """Stand-in for Sceaux: a wall built from ONE window tile repeated 8 x 3, plus a random floor."""
    rng = np.random.default_rng(seed)
    tile = np.full((170, 64, 3), 200, np.uint8)
    tile[:] = random_texture(rng, 170, 64) // 3 + 150
    cv2.rectangle(tile, (14, 30), (50, 120), (60, 50, 40), -1)  # window
    cv2.rectangle(tile, (18, 34), (46, 116), (150, 170, 190), -1)
    cv2.line(tile, (32, 34), (32, 116), (60, 50, 40), 3)
    cv2.line(tile, (18, 75), (46, 75), (60, 50, 40), 3)
    planes = _room_planes(rng, facade_tile=tile)
    K = np.array([[650.0, 0, size[0] / 2 - 0.5], [0, 650.0, size[1] / 2 - 0.5], [0, 0, 1]])
    target = np.array([0.0, -0.5, 9.0])
    images = []
    for theta in np.radians(np.linspace(-20, 20, n_views)):
        C = target + 7.0 * np.array([np.sin(theta), -0.15, -np.cos(theta)])
        images.append(render(planes, K, look_at(C, target), C, size))
    return images, K


def synthetic_distractors(n=5, seed=100, size=(640, 480)):
    images, names = [], []
    for k in range(n):
        rng = np.random.default_rng(seed + k)
        images.append(random_texture(rng, size[1], size[0]))
        names.append(f"random_{k}.png")
    return images, names


# ------------------------------------------------------------------ geometry
def extract_features(images, n_features=8000):
    sift = cv2.SIFT_create(nfeatures=n_features)
    kps, descs, pts, colors = [], [], [], []
    for image in images:
        k, d = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        p = np.float32([kp.pt for kp in k]).reshape(-1, 2)
        ij = np.round(p).astype(int)
        h, w = image.shape[:2]
        colors.append(image[np.clip(ij[:, 1], 0, h - 1), np.clip(ij[:, 0], 0, w - 1)][:, ::-1])  # RGB per keypoint
        kps.append(k)
        descs.append(d)
        pts.append(p)
    return kps, descs, pts, colors


def match_all_pairs(descs, ratio=RATIO):
    out = {}
    for i, j in itertools.combinations(range(len(descs)), 2):
        knn = FLANN.knnMatch(descs[i], descs[j], k=2)
        out[(i, j)] = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return out


def ransac_all_pairs(pts, ratio_matches, thresh=1.0):
    n = len(pts)
    inliers, inlier_mat = {}, np.zeros((n, n), int)
    for (i, j), good in ratio_matches.items():
        inliers[(i, j)] = np.empty((0, 2), int)
        if len(good) < 15:
            continue
        a, b = pts[i][[m.queryIdx for m in good]], pts[j][[m.trainIdx for m in good]]
        F, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, thresh, 0.999)
        if F is None or mask is None:
            continue
        mask = mask.ravel().astype(bool)
        inliers[(i, j)] = np.array([(m.queryIdx, m.trainIdx) for m, ok in zip(good, mask) if ok], int).reshape(-1, 2)
        inlier_mat[i, j] = inlier_mat[j, i] = mask.sum()
    return inliers, inlier_mat


def build_graph(n, inliers, min_inliers=MIN_EDGE_INLIERS):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for (i, j), m in inliers.items():
        if len(m) >= min_inliers:
            G.add_edge(i, j, weight=len(m))
    return G


def essential_from_F(F, K):
    """E = K^T F K, projected onto the essential-matrix space (singular values 1, 1, 0)."""
    U, _, Vt = np.linalg.svd(K.T @ F @ K)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def triangulate(P1, P2, x1, x2):
    X = cv2.triangulatePoints(P1, P2, x1.T.astype(float), x2.T.astype(float))  # 4 x N homogeneous
    return (X[:3] / X[3]).T  # -> Euclidean


def project(X, R, t, K):
    x = (K @ (R @ X.T + t.reshape(3, 1))).T
    return x[:, :2] / x[:, 2:3]


def ray_angles(X, C1, C2):
    v1, v2 = X - C1, X - C2
    c = np.sum(v1 * v2, 1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def relative_pose(a, b, K):
    """Calibrated 5-point E (RANSAC, 1 px) + cheirality check -> R, t and a mask of points in front of both cameras."""
    E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    _, R, t, pose_mask = cv2.recoverPose(E[:3], a, b, K, mask=mask.copy())
    return R, t, pose_mask.ravel() > 0


def choose_initial_pair(inliers, pts, K, allowed, min_inliers=100, min_angle=3.0):
    """Rank pairs by the number of points that triangulate in front of both cameras with a ray angle >= 3 deg."""
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    candidates = []
    for (i, j), m in inliers.items():
        if len(m) < min_inliers or i not in allowed or j not in allowed:
            continue
        a, b = pts[i][m[:, 0]], pts[j][m[:, 1]]
        R, t, front = relative_pose(a, b, K)
        X = triangulate(P0, K @ np.hstack([R, t]), a, b)
        angle = ray_angles(X, np.zeros(3), (-R.T @ t).ravel())
        candidates.append(dict(pair=(i, j), inliers=len(m), good=int(np.sum(front & (angle >= min_angle))),
                               med_angle=float(np.median(angle[front])) if front.any() else 0.0))
    return sorted(candidates, key=lambda c: -c["good"])


def build_tracks(pair_matches, min_inliers=MIN_EDGE_INLIERS):
    """Union-find over (view, keypoint) nodes. A track with two keypoints of one image is inconsistent: dropped."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (i, j), matches in pair_matches.items():
        if len(matches) < min_inliers:
            continue
        for qa, qb in matches:
            ra, rb = find((i, int(qa))), find((j, int(qb)))
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    good, n_conflict = [], 0
    for group in groups.values():
        views = [v for v, _ in group]
        if len(set(views)) != len(views):
            n_conflict += 1
            continue
        good.append(dict(group))  # {view: keypoint index}
    return good, n_conflict


class SfM:
    """Incremental SfM state: cameras {view: (R, t)} and 3D points {track id: X}."""

    def __init__(self, K, pts, tracks, n_views):
        self.K, self.pts, self.tracks = K, pts, tracks
        self.obs = [dict() for _ in range(n_views)]  # obs[view][keypoint] = track id
        for tid, track in enumerate(tracks):
            for v, kp in track.items():
                self.obs[v][kp] = tid
        self.cams, self.order, self.X3, self.log = {}, [], {}, []

    def P(self, v):
        return self.K @ np.hstack([self.cams[v][0], self.cams[v][1].reshape(3, 1)])

    def center(self, v):
        return -self.cams[v][0].T @ self.cams[v][1]

    def correspondences(self, v):
        return sum(t in self.X3 for t in self.obs[v].values())

    def try_triangulate(self, tid, va, vb, max_err=4.0, min_ang=2.0):
        track = self.tracks[tid]
        pa, pb = self.pts[va][track[va]][None], self.pts[vb][track[vb]][None]
        X = triangulate(self.P(va), self.P(vb), pa, pb)[0]
        for v, p in ((va, pa), (vb, pb)):
            R, t = self.cams[v]
            if (R @ X + t)[2] <= 0 or np.linalg.norm(project(X[None], R, t, self.K) - p) > max_err:
                return None, 0
        angle = ray_angles(X[None], self.center(va), self.center(vb))[0]
        return (X, angle) if angle >= min_ang else (None, 0)

    def initialise(self, i0, j0, R, t):
        self.cams = {i0: (np.eye(3), np.zeros(3)), j0: (R, t.ravel())}
        self.order = [i0, j0]
        for tid in set(self.obs[i0].values()) & set(self.obs[j0].values()):
            X, _ = self.try_triangulate(tid, i0, j0)
            if X is not None:
                self.X3[tid] = X
        self.log.append(dict(view=f"{i0}+{j0} (init)", corr="-", pnp_inliers="-", new=len(self.X3), total=len(self.X3)))

    def register_all(self, candidates, min_corr=30):
        """Add views one by one (most 2D-3D correspondences first): PnP-RANSAC -> refine -> triangulate new points."""
        rejected = {}
        while True:
            todo = [v for v in candidates if v not in self.cams and v not in rejected]
            if not todo:
                break
            n_corr, v = max((self.correspondences(u), u) for u in todo)
            if n_corr < min_corr:
                for u in todo:
                    rejected[u] = self.correspondences(u)
                break
            corr = [(kp, tid) for kp, tid in self.obs[v].items() if tid in self.X3]
            obj = np.array([self.X3[tid] for _, tid in corr])
            img = np.array([self.pts[v][kp] for kp, _ in corr])
            ok, rvec, tvec, pin = cv2.solvePnPRansac(obj, img, self.K, None, iterationsCount=2000, reprojectionError=4.0,
                                                     confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
            if not ok or pin is None or len(pin) < min_corr:
                rejected[v] = 0 if pin is None else len(pin)
                continue
            pin = pin.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(obj[pin], img[pin], self.K, None, rvec, tvec)
            self.cams[v] = (cv2.Rodrigues(rvec)[0], tvec.ravel())
            self.order.append(v)
            new = 0
            for kp, tid in self.obs[v].items():
                if tid in self.X3:
                    continue
                best_X, best_angle = None, 0
                for other in self.tracks[tid]:
                    if other in self.cams and other != v:
                        X, angle = self.try_triangulate(tid, v, other)
                        if X is not None and angle > best_angle:
                            best_X, best_angle = X, angle
                if best_X is not None:
                    self.X3[tid] = best_X
                    new += 1
            self.log.append(dict(view=v, corr=n_corr, pnp_inliers=len(pin), new=new, total=len(self.X3)))
        return rejected

    def remove_bad_points(self, max_err):
        bad = [tid for tid, X in self.X3.items()
               if any((self.cams[v][0] @ X + self.cams[v][1])[2] <= 0
                      or np.linalg.norm(project(X[None], *self.cams[v], self.K) - self.pts[v][kp]) > max_err
                      for v, kp in self.tracks[tid].items() if v in self.cams)]
        for tid in bad:
            del self.X3[tid]
        return len(bad)

    def bundle_adjust(self):
        """Joint refinement of all poses (first camera fixed) and points; sparse Jacobian. Returns errors + time."""
        K = self.K
        cam_list = self.order[:]
        cidx = {c: k for k, c in enumerate(cam_list)}
        pt_ids = list(self.X3)
        pidx = {t: k for k, t in enumerate(pt_ids)}
        ci, pi, uv = [], [], []
        for tid in pt_ids:
            for v, kp in self.tracks[tid].items():
                if v in self.cams:
                    ci.append(cidx[v])
                    pi.append(pidx[tid])
                    uv.append(self.pts[v][kp])
        ci, pi, uv = np.array(ci), np.array(pi), np.array(uv, float)
        n_cam, n_pt = len(cam_list), len(pt_ids)
        cp = np.array([np.r_[cv2.Rodrigues(self.cams[c][0])[0].ravel(), self.cams[c][1]] for c in cam_list])

        def residuals(x):
            cams = np.vstack([cp[:1], x[:(n_cam - 1) * 6].reshape(-1, 6)])
            Xp = x[(n_cam - 1) * 6:].reshape(-1, 3)
            R = np.array([cv2.Rodrigues(r)[0] for r in cams[:, :3]])
            Xc = np.einsum("nij,nj->ni", R[ci], Xp[pi]) + cams[ci, 3:]
            proj = (K @ Xc.T).T
            return (proj[:, :2] / proj[:, 2:3] - uv).ravel()

        A = lil_matrix((ci.size * 2, (n_cam - 1) * 6 + n_pt * 3), dtype=int)
        rows, sel = np.arange(ci.size), ci > 0
        for s in range(6):
            A[2 * rows[sel], (ci[sel] - 1) * 6 + s] = 1
            A[2 * rows[sel] + 1, (ci[sel] - 1) * 6 + s] = 1
        for s in range(3):
            A[2 * rows, (n_cam - 1) * 6 + pi * 3 + s] = 1
            A[2 * rows + 1, (n_cam - 1) * 6 + pi * 3 + s] = 1
        x0 = np.r_[cp[1:].ravel(), np.array([self.X3[t] for t in pt_ids]).ravel()]
        e_before = np.linalg.norm(residuals(x0).reshape(-1, 2), axis=1)
        start = time.time()
        result = least_squares(residuals, x0, jac_sparsity=A, x_scale="jac", ftol=1e-6, method="trf")
        e_after = np.linalg.norm(result.fun.reshape(-1, 2), axis=1)
        cams = np.vstack([cp[:1], result.x[:(n_cam - 1) * 6].reshape(-1, 6)])
        Xn = result.x[(n_cam - 1) * 6:].reshape(-1, 3)
        for k, c in enumerate(cam_list):
            self.cams[c] = (cv2.Rodrigues(cams[k, :3])[0], cams[k, 3:])
        for k, t in enumerate(pt_ids):
            self.X3[t] = Xn[k]
        return e_before, e_after, time.time() - start


def run_sfm(images, K):
    """Complete pipeline on one image set (used by task25)."""
    kps, descs, pts, colors = extract_features(images)
    ratio_m = match_all_pairs(descs)
    inl, inl_mat = ransac_all_pairs(pts, ratio_m)
    G = build_graph(len(images), inl)
    main = max(nx.connected_components(G), key=len)  # reconstruct the largest connected component
    i0, j0 = choose_initial_pair(inl, pts, K, main)[0]["pair"]
    m = inl[(i0, j0)]
    R, t, _ = relative_pose(pts[i0][m[:, 0]], pts[j0][m[:, 1]], K)
    tracks, n_conflict = build_tracks(inl)
    sfm = SfM(K, pts, tracks, len(images))
    sfm.initialise(i0, j0, R, t)
    rejected = sfm.register_all(range(len(images)))
    sfm.remove_bad_points(8.0)
    e_before, _, _ = sfm.bundle_adjust()
    sfm.remove_bad_points(3.0)
    _, e_after, _ = sfm.bundle_adjust()
    return dict(kps=kps, pts=pts, colors=colors, ratio_m=ratio_m, inl=inl, inl_mat=inl_mat, G=G, main=main,
                init=(i0, j0), tracks=tracks, n_conflict=n_conflict, sfm=sfm, rejected=rejected,
                e_before=e_before, e_after=e_after)


# ------------------------------------------------------------------ evaluation and output
def umeyama(src, dst):
    """Similarity transform dst ~ s R src + t (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    sign = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        sign[2, 2] = -1
    R = U @ sign @ Vt
    s = np.trace(np.diag(sig) @ sign) / (S ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def ground_truth_error(sfm, gt, views):
    """Camera centre error (same units as gt) and rotation error (deg) after similarity alignment."""
    est = np.array([sfm.center(v) for v in views])
    true = np.array([gt[v][1] for v in views])
    s, R, t = umeyama(est, true)
    aligned = (s * (R @ est.T)).T + t
    centre_err = np.linalg.norm(aligned - true, axis=1)
    rot_err = []
    for v in views:
        dR = (R @ sfm.cams[v][0].T).T @ gt[v][0]
        rot_err.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    path = np.linalg.norm(np.diff(true, axis=0), axis=1).sum()
    return centre_err, np.array(rot_err), aligned, true, s, path


def model_arrays(sfm, tracks, colors):
    ids = list(sfm.X3)
    XYZ = np.array([sfm.X3[t] for t in ids])
    RGB = np.array([colors[min(tracks[t])][tracks[t][min(tracks[t])]] for t in ids])
    lo, hi = np.percentile(XYZ, 1, axis=0), np.percentile(XYZ, 99, axis=0)
    inside = np.all((XYZ >= lo - 0.2 * (hi - lo)) & (XYZ <= hi + 0.2 * (hi - lo)), axis=1)  # drop far strays for plots
    return XYZ, RGB, inside, float(np.linalg.norm(hi - lo))


def frustum(sfm, v, image_size, size):
    R, t = sfm.cams[v]
    C = -R.T @ t
    w, h = image_size[0] / sfm.K[0, 0] * size / 2, image_size[1] / sfm.K[1, 1] * size / 2
    corners = np.array([[-w, -h, size], [w, -h, size], [w, h, size], [-w, h, size]])
    return C, (R.T @ corners.T).T + C  # camera -> world


def plot_model(axis, sfm, tracks, colors, image_size, elev=20, azim=-60, title=""):
    XYZ, RGB, inside, scene = model_arrays(sfm, tracks, colors)
    P = XYZ[inside]
    sub = np.random.RandomState(0).choice(len(P), min(20000, len(P)), replace=False)
    axis.scatter(P[sub, 0], P[sub, 2], -P[sub, 1], c=RGB[inside][sub] / 255.0, s=1)
    for v in sorted(sfm.cams):
        C, cn = frustum(sfm, v, image_size, 0.06 * scene)
        for q in range(4):
            axis.plot(*zip((C[0], C[2], -C[1]), (cn[q, 0], cn[q, 2], -cn[q, 1])), color="red", lw=1)
            nxt = cn[(q + 1) % 4]
            axis.plot(*zip((cn[q, 0], cn[q, 2], -cn[q, 1]), (nxt[0], nxt[2], -nxt[1])), color="red", lw=1)
        axis.text(C[0], C[2], -C[1], str(v), color="darkred", fontsize=8)
    axis.set_xlabel("X")
    axis.set_ylabel("Z")
    axis.set_zlabel("-Y")
    axis.view_init(elev, azim)
    axis.set_title(title, fontsize=10)


def save_ply(path, sfm, tracks, colors, image_size):
    """ASCII PLY: coloured points + red camera frustums (vertices + edges)."""
    XYZ, RGB, inside, scene = model_arrays(sfm, tracks, colors)
    verts = [(*p, *c) for p, c in zip(XYZ[inside], RGB[inside])]
    edges = []
    for v in sorted(sfm.cams):
        C, cn = frustum(sfm, v, image_size, 0.06 * scene)
        base = len(verts)
        verts.append((*C, 255, 0, 0))
        verts += [(*q, 255, 0, 0) for q in cn]
        edges += [(base, base + 1 + q) for q in range(4)] + [(base + 1 + q, base + 1 + (q + 1) % 4) for q in range(4)]
    with open(path, "w") as handle:
        handle.write(f"ply\nformat ascii 1.0\nelement vertex {len(verts)}\nproperty float x\nproperty float y\n"
                     f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
                     f"element edge {len(edges)}\nproperty int vertex1\nproperty int vertex2\nend_header\n")
        for x, y, z, r, g, b in verts:
            handle.write(f"{x:.5f} {y:.5f} {z:.5f} {int(r)} {int(g)} {int(b)}\n")
        for a, b in edges:
            handle.write(f"{a} {b}\n")
    return int(inside.sum())
