"""Turn Waymo Open Dataset (Perception v2) segments into small arrays for training.

    python src/prepare.py                 # every segment under data/raw/<split>/ that has no output yet
    python src/prepare.py --probe         # only the probe segment under data/probe/, writes data/probe/out.npz

For each kept frame (5 Hz) one file per segment stores:
  bev      (T, 128, 128, 3) uint8   the true overhead image: lidar points colored by the camera pixel they project to;
                                    points outside labeled object boxes are pooled over 1 s either side (prereg.md, addendum 2)
  mask     (T, 128, 128)    bool    cells that have at least one colored lidar point
  src      (T, 128, 128)    uint8   bit c-1 set if camera c colored a point in the cell
  cams     (T, 5, 128, 192, 3) uint8  the five camera images, width 192 (side cameras are shorter and padded below)
  intr     (5, 4)  f_u, f_v, c_u, c_v at the stored image size;  extr (5, 4, 4) camera to car;  cam_h (5,) valid rows
  pose     (T, 4, 4) world from car;  boxes (N, 8): frame, x, y, length, width, heading, type, lidar points
The overhead grid is 38.4 m square, 0.3 m cells, car at the center, forward is up.
"""
import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GRID, CELL = 128, 0.3
HALF = GRID * CELL / 2                      # 19.2 m
Z_MAX = 2.5                                 # points higher than this above the car frame are left out (trees, bridges)
IMG_W, IMG_H = 192, 128
STRIDE = 2                                  # 10 Hz -> 5 Hz
WINDOW = 5                                  # kept frames either side (1 s) used to fill in things that do not move
REACH = 60.0                                # lidar points kept this far from the car, so they can serve nearby frames
COMPONENTS = ["camera_image", "camera_calibration", "lidar", "lidar_calibration", "lidar_camera_projection", "lidar_pose",
              "lidar_box", "vehicle_pose"]
K = "key.frame_timestamp_micros"


def rows(path, columns, keep_ts=None, batch=8):
    """Yield dict rows of a parquet file, a few at a time (the image and lidar tables are large)."""
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=batch, columns=columns):
        cols = {c: b.column(c) for c in columns}
        for i in range(b.num_rows):
            if keep_ts is not None and cols[K][i].as_py() not in keep_ts:
                continue
            yield {c: cols[c][i] for c in columns}


def arr(scalar, dtype=np.float32):
    return scalar.values.to_numpy(zero_copy_only=False).astype(dtype, copy=False)


def rot_rpy(roll, pitch, yaw):
    """Rotation matrices Rz(yaw) Ry(pitch) Rx(roll) for arrays of angles -> (..., 3, 3)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    R = np.empty(roll.shape + (3, 3), np.float64)
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -sp, cp * sr, cp * cr
    return R


def lidar_points(rng, extr, incl, pixel_pose=None, frame_pose=None):
    """Range image (H, W) in meters -> points (H, W, 3) in the car frame. Follows the Waymo range image definition:
    row 0 is the highest beam, column 0 looks backward and the azimuth decreases with the column index."""
    H, W = rng.shape
    az_corr = np.arctan2(extr[1, 0], extr[0, 0])
    az = ((W - np.arange(W) - 0.5) / W * 2 - 1) * np.pi - az_corr
    incl = incl[::-1]
    ci, si = np.cos(incl)[:, None], np.sin(incl)[:, None]
    p = np.stack([np.cos(az)[None] * ci * rng, np.sin(az)[None] * ci * rng, si * rng], -1).astype(np.float64)
    p = p @ extr[:3, :3].T + extr[:3, 3]
    if pixel_pose is not None:                                   # the top lidar spins for 0.1 s while the car moves
        pixel_pose = pixel_pose.astype(np.float64)
        R = rot_rpy(pixel_pose[..., 0], pixel_pose[..., 1], pixel_pose[..., 2])
        world = np.einsum("hwij,hwj->hwi", R, p) + pixel_pose[..., 3:6]
        inv = np.linalg.inv(frame_pose)
        p = world @ inv[:3, :3].T + inv[:3, 3]
    return p


def in_boxes(xy, boxes, margin=0.3):
    """True for points (N, 2) inside any box footprint (rows: frame, x, y, length, width, heading, ...), grown by a margin."""
    inside = np.zeros(len(xy), bool)
    for b in boxes:
        d = xy - b[1:3]
        c, s = np.cos(b[5]), np.sin(b[5])
        inside |= (np.abs(d[:, 0] * c + d[:, 1] * s) < b[3] / 2 + margin) & (np.abs(-d[:, 0] * s + d[:, 1] * c) < b[4] / 2 + margin)
    return inside


def beam_inclinations(cal, H):
    v = cal["values"]
    if v is not None:
        return np.asarray(v, np.float64)
    return (np.arange(H) + 0.5) / H * (cal["max"] - cal["min"]) + cal["min"]


def process_segment(files, out):
    """files: {component: path}."""
    pose = {r[K].as_py(): np.array(r["[VehiclePoseComponent].world_from_vehicle.transform"].as_py()).reshape(4, 4)
            for r in rows(files["vehicle_pose"], [K, "[VehiclePoseComponent].world_from_vehicle.transform"], batch=512)}
    ts = sorted(pose)[::STRIDE]
    keep, T = set(ts), len(ts)
    ti = {t: i for i, t in enumerate(ts)}

    P = "[CameraCalibrationComponent]."
    cc = pq.read_table(files["camera_calibration"]).to_pylist()
    intr, extr, cam_h, scale = np.zeros((5, 4), np.float32), np.zeros((5, 4, 4), np.float32), np.zeros(5, np.int32), {}
    for r in cc:
        c = r["key.camera_name"] - 1
        s = IMG_W / r[P + "width"]
        scale[c] = s
        intr[c] = [r[P + "intrinsic.f_u"] * s, r[P + "intrinsic.f_v"] * s, r[P + "intrinsic.c_u"] * s, r[P + "intrinsic.c_v"] * s]
        extr[c] = np.array(r[P + "extrinsic.transform"]).reshape(4, 4)
        cam_h[c] = min(IMG_H, round(r[P + "height"] * s))

    L = "[LiDARCalibrationComponent]."
    lcal = {r["key.laser_name"]: {"extr": np.array(r[L + "extrinsic.transform"]).reshape(4, 4), "min": r[L + "beam_inclination.min"],
                                  "max": r[L + "beam_inclination.max"], "values": r[L + "beam_inclination.values"]}
            for r in pq.read_table(files["lidar_calibration"]).to_pylist()}

    # camera images: a quarter-size copy for coloring lidar points, and a 192-wide copy as model input
    cams = np.zeros((T, 5, IMG_H, IMG_W, 3), np.uint8)
    quarter, qscale = {}, {}
    for r in rows(files["camera_image"], [K, "key.camera_name", "[CameraImageComponent].image"], keep):
        t, c = ti[r[K].as_py()], r["key.camera_name"].as_py() - 1
        im = Image.open(io.BytesIO(r["[CameraImageComponent].image"].as_py()))
        full_w = im.size[0]
        im.draft("RGB", (full_w // 4, im.size[1] // 4))
        im = im.convert("RGB")
        quarter[t, c], qscale[c] = np.asarray(im), im.size[0] / full_w
        small = np.asarray(im.resize((IMG_W, cam_h[c]), Image.BILINEAR))
        cams[t, c, :cam_h[c]] = small

    R1 = "range_image_return1."
    proj, ppose = {}, {}
    for r in rows(files["lidar_camera_projection"], [K, "key.laser_name", "[LiDARCameraProjectionComponent]." + R1 + "values",
                                                     "[LiDARCameraProjectionComponent]." + R1 + "shape"], keep):
        sh = r["[LiDARCameraProjectionComponent]." + R1 + "shape"].as_py()
        proj[ti[r[K].as_py()], r["key.laser_name"].as_py()] = arr(r["[LiDARCameraProjectionComponent]." + R1 + "values"]).reshape(sh)[..., :3].astype(np.int16)
    for r in rows(files["lidar_pose"], [K, "key.laser_name", "[LiDARPoseComponent]." + R1 + "values", "[LiDARPoseComponent]." + R1 + "shape"], keep):
        sh = r["[LiDARPoseComponent]." + R1 + "shape"].as_py()
        ppose[ti[r[K].as_py()], r["key.laser_name"].as_py()] = arr(r["[LiDARPoseComponent]." + R1 + "values"]).reshape(sh)

    B = "[LiDARBoxComponent]."
    bc = [K, B + "box.center.x", B + "box.center.y", B + "box.size.x", B + "box.size.y", B + "box.heading", B + "type", B + "num_lidar_points_in_box"]
    tb = pq.read_table(files["lidar_box"], columns=bc).to_pydict()
    allb = np.array([[ti[tb[K][i]]] + [tb[c][i] for c in bc[1:]] for i in range(len(tb[K])) if tb[K][i] in keep], np.float32).reshape(-1, 8)
    obj = allb[np.isin(allb[:, 6], (1, 2, 4))]                             # vehicles, pedestrians, cyclists (3 = signs)
    boxes = allb[(np.abs(allb[:, 1]) < HALF + 5) & (np.abs(allb[:, 2]) < HALF + 5)]
    # colored lidar points per frame, in world coordinates (relative to the first pose so float32 keeps millimeters)
    origin = pose[ts[0]][:3, 3].copy()
    stat, dyn = [[] for _ in range(T)], [[] for _ in range(T)]            # per frame: lists of (xyz world, rgb, camera)
    for r in rows(files["lidar"], [K, "key.laser_name", "[LiDARComponent]." + R1 + "values", "[LiDARComponent]." + R1 + "shape"], keep):
        t, las = ti[r[K].as_py()], r["key.laser_name"].as_py()
        sh = r["[LiDARComponent]." + R1 + "shape"].as_py()
        rng = arr(r["[LiDARComponent]." + R1 + "values"]).reshape(sh)[..., 0]
        pr = proj.get((t, las))
        if pr is None:
            continue
        cal = lcal[las]
        pts = lidar_points(rng, cal["extr"], beam_inclinations(cal, sh[0]), ppose.get((t, las)), pose[ts[t]])
        ok = (rng > 0) & (pr[..., 0] > 0) & (np.abs(pts[..., 0]) < REACH) & (np.abs(pts[..., 1]) < REACH) & (pts[..., 2] < Z_MAX)
        p, q = pts[ok], pr[ok]
        rgb = np.zeros((len(p), 3), np.uint8)
        got = np.zeros(len(p), bool)
        for c in range(5):
            m = q[:, 0] == c + 1
            if not m.any() or (t, c) not in quarter:
                continue
            img = quarter[t, c]
            u = np.clip((q[m, 1] * qscale[c]).astype(int), 0, img.shape[1] - 1)
            v = np.clip((q[m, 2] * qscale[c]).astype(int), 0, img.shape[0] - 1)
            rgb[m], got[m] = img[v, u], True
        inb = in_boxes(p[:, :2], obj[obj[:, 0] == t])
        world = (p @ pose[ts[t]][:3, :3].T + pose[ts[t]][:3, 3] - origin).astype(np.float32)
        cam = q[:, 0].astype(np.uint8)
        stat[t].append((world[got & ~inb], rgb[got & ~inb], cam[got & ~inb]))
        dyn[t].append((world[got & inb], rgb[got & inb], cam[got & inb]))
    del proj, ppose, quarter

    bev = np.zeros((T, GRID, GRID, 3), np.uint8)
    mask = np.zeros((T, GRID, GRID), bool)
    src = np.zeros((T, GRID, GRID), np.uint8)
    cat = lambda parts: [np.concatenate([x[i] for x in parts]) if parts else np.zeros((0, 3) if i < 2 else (0,), np.float32) for i in range(3)]
    for t in range(T):
        # things that do not move: this frame and the kept frames within 1 s either side; labeled objects: this frame only
        parts = [x for u in range(max(0, t - WINDOW), min(T, t + WINDOW + 1)) for x in stat[u]] + dyn[t]
        w, rgb, cam = cat(parts)
        inv = np.linalg.inv(pose[ts[t]])
        p = (w.astype(np.float64) + origin) @ inv[:3, :3].T + inv[:3, 3]
        ok = (np.abs(p[:, 0]) < HALF) & (np.abs(p[:, 1]) < HALF) & (p[:, 2] < Z_MAX)
        row = ((HALF - p[ok, 0]) / CELL).astype(int).clip(0, GRID - 1)
        col = ((HALF - p[ok, 1]) / CELL).astype(int).clip(0, GRID - 1)
        flat = row * GRID + col
        n = np.bincount(flat, minlength=GRID * GRID)
        for ch in range(3):
            bev[t, ..., ch] = (np.bincount(flat, rgb[ok, ch].astype(np.float64), GRID * GRID) / np.maximum(n, 1)).round().reshape(GRID, GRID)
        mask[t] = (n > 0).reshape(GRID, GRID)
        for c in range(5):
            src[t] |= (np.bincount(flat[cam[ok] == c + 1], minlength=GRID * GRID) > 0).reshape(GRID, GRID).astype(np.uint8) << c

    np.savez_compressed(out, bev=bev, mask=mask, src=src, cams=cams, intr=intr, extr=extr, cam_h=cam_h,
                        pose=np.stack([pose[t] for t in ts]), boxes=boxes, ts=np.array(ts))
    return T, float(mask.mean())


def one(args):
    split, name = args
    out = ROOT / "data" / "processed" / split / name.replace(".parquet", ".npz")
    if out.exists():
        return name, "skip"
    files = {c: ROOT / "data" / "raw" / split / c / name for c in COMPONENTS}
    tmp = out.with_suffix(".tmp.npz")
    try:
        r = process_segment(files, tmp)
        tmp.rename(out)
        return name, r
    except Exception as e:                                    # one bad segment must not stop the others
        return name, f"FAILED {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.probe:
        name = next((ROOT / "data" / "probe" / "lidar").glob("*.parquet")).name
        print(name, process_segment({c: ROOT / "data" / "probe" / c / name for c in COMPONENTS}, ROOT / "data" / "probe" / "out.npz"))
        return
    jobs = []
    for split in ("training", "validation"):
        (ROOT / "data" / "processed" / split).mkdir(parents=True, exist_ok=True)
        jobs += [(split, f.name) for f in sorted((ROOT / "data" / "raw" / split / "lidar").glob("*.parquet"))]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (name, r) in enumerate(ex.map(one, jobs), 1):
            print(i, len(jobs), name, r, flush=True)


if __name__ == "__main__":
    main()
