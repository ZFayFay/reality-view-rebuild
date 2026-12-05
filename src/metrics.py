"""Scoring helpers shared by the reader, the rollouts and the analysis."""
import numpy as np
from scipy import ndimage

GRID, CELL, HALF = 128, 0.3, 19.2
MATCH_M = 2.0            # a read vehicle and a labeled one match if their centers are within 2 m (prereg.md)
MIN_POINTS = 5           # labeled vehicles need at least 5 lidar points to count
MIN_CELLS = 6            # a read blob needs at least 6 cells (about 0.5 square meters)
EARLY = slice(5, 26)     # seconds 1 to 5 at 5 Hz
LATE = slice(-25, None)  # the last 5 seconds

_c = HALF - (np.arange(GRID) + 0.5) * CELL
XC, YC = np.meshgrid(_c, _c, indexing="ij")      # forward (rows) and left (columns) position of every cell center


def vehicles(boxes, t, min_points=MIN_POINTS):
    """Labeled vehicles of frame t whose center is on the grid: rows of x, y, length, width, heading."""
    b = boxes[(boxes[:, 0] == t) & (boxes[:, 6] == 1) & (boxes[:, 7] >= min_points)]
    return b[(np.abs(b[:, 1]) < HALF) & (np.abs(b[:, 2]) < HALF)][:, 1:6]


def footprint(veh):
    """Rows of x, y, length, width, heading -> bool (GRID, GRID) mask of cells inside any box."""
    m = np.zeros((GRID, GRID), bool)
    for x, y, l, w, h in veh:
        dx, dy = XC - x, YC - y
        c, s = np.cos(h), np.sin(h)
        m |= (np.abs(dx * c + dy * s) <= l / 2) & (np.abs(-dx * s + dy * c) <= w / 2)
    return m


def read_centers(prob):
    """Reader output (GRID, GRID) of probabilities -> centers (n, 2) in meters of the blobs it calls vehicles."""
    lab, n = ndimage.label(prob > 0.5)
    out = []
    for k in range(1, n + 1):
        r, c = np.nonzero(lab == k)
        if len(r) >= MIN_CELLS:
            out.append((XC[r, c].mean(), YC[r, c].mean()))
    return np.array(out, np.float64).reshape(-1, 2)


def match_counts(centers, veh):
    """Returns (labeled vehicles, labeled vehicles that were read, read blobs, read blobs with no labeled vehicle)."""
    if len(veh) == 0 or len(centers) == 0:
        return len(veh), 0, len(centers), len(centers)
    d = np.linalg.norm(centers[:, None] - veh[None, :, :2], axis=-1)
    return len(veh), int((d.min(0) <= MATCH_M).sum()), len(centers), int((d.min(1) > MATCH_M).sum())


def image_error(pred, bev, mask, cells=None):
    """Mean absolute color error on cells that have a true color, on a 0-1 scale. pred (T, 4, G, G) uint8 as saved by
    the rollout; bev (T, G, G, 3) uint8; mask (T, G, G) bool; cells: optional extra bool (T, G, G). Returns (T,)."""
    m = mask if cells is None else mask & cells
    err = np.abs(pred[:, :3].astype(np.float32).transpose(0, 2, 3, 1) - bev.astype(np.float32)).mean(-1) / 255.0
    return (err * m).sum((1, 2)) / np.maximum(m.sum((1, 2)), 1)
