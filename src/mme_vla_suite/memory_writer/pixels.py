"""Pixel-level object evidence for RoboMME front-camera images (NumPy/SciPy only).

RoboMME renders cubes in saturated primary colours, targets as purple rings, and containers, buttons
and highlight discs in neutral grey/white, all on an orange wooden table. These colour classes are
separable with fixed RGB rules (checked on training-split frames), which makes per-frame tracking
cheap enough to run on every observed frame online. Category names that colour cannot separate
(containers vs. buttons vs. robot links) are resolved by blob size, position and motion.
For future work we can replace this with peception module such as OWL, SAM2/3.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# Front camera calibration at 256x256: fx = fy = 128, cx = cy = 128.
FRONT_INTRINSIC = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])

CUBE_COLORS = ("red", "green", "blue", "cyan")


def color_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    neutral = (np.abs(r - g) < 12) & (np.abs(g - b) < 12)
    return {
        "red": (r > 70) & (g < 50) & (b < 50),
        "green": (g > 80) & (g > r + 30) & (g > b + 15),
        "blue": (b > 80) & (r < 60) & (g < 60),
        "cyan": (g > 150) & (b > 150) & (g > r + 50) & (b > r + 50),
        "purple": (b > 150) & (r > 120) & (b > g + 40) & (r > g + 20),
        "neutral": neutral & (r > 100),
        "white": neutral & (r > 215),
        # Anything that is neither table wood, neutral grey/white, nor dark shadow (pegs, sticks, cubes).
        "object": ~((r > g + 25) & (g > b + 10)) & ~neutral & (np.maximum(np.maximum(r, g), b) > 60),
    }


@dataclass(frozen=True)
class Blob:
    row: float
    col: float
    area: int
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 (pixels, exclusive end)

    def distance(self, row: float, col: float) -> float:
        return float(np.hypot(self.row - row, self.col - col))

    @property
    def compact(self) -> bool:
        """Roughly square bounding box (cubes, containers), not elongated (sticks, pegs)."""
        w, h = self.box[2] - self.box[0], self.box[3] - self.box[1]
        return 0.55 <= w / h <= 1.8


def blobs(mask: np.ndarray, min_area: int = 12) -> list[Blob]:
    labels, n = ndimage.label(mask)
    if n == 0:
        return []
    out = []
    for index, sl in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[sl] == index
        area = int(component.sum())
        if area < min_area:
            continue
        rows, cols = np.nonzero(component)
        out.append(Blob(float(rows.mean() + sl[0].start), float(cols.mean() + sl[1].start), area,
                        (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)))
    return out


def target_rings(purple: np.ndarray) -> list[Blob]:
    """Targets are concentric purple rings: merge ring fragments and drop solid purple objects (cubes)."""
    labels, n = ndimage.label(purple)
    rings = []
    for index, sl in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[sl] == index
        area = int(component.sum())
        if area >= 20 and ndimage.binary_fill_holes(component).sum() > 1.15 * area:
            rows, cols = np.nonzero(component)
            rings.append(Blob(float(rows.mean() + sl[0].start), float(cols.mean() + sl[1].start), area,
                              (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)))
    merged: list[Blob] = []
    for ring in sorted(rings, key=lambda b: -b.area):  # the outer ring encloses the inner fragments
        if not any(ring.distance(m.row, m.col) < 10 for m in merged):
            merged.append(ring)
    return merged


def project(world: np.ndarray, extrinsic: np.ndarray) -> tuple[float, float]:
    """(row, col) of a world point in the 256x256 front image (OpenCV world->camera extrinsic)."""
    camera = extrinsic[:, :3] @ np.asarray(world, dtype=np.float64)[:3] + extrinsic[:, 3]
    uvw = FRONT_INTRINSIC @ camera
    return float(uvw[1] / uvw[2]), float(uvw[0] / uvw[2])


def table_points(rows: np.ndarray, cols: np.ndarray, extrinsic: np.ndarray, height: float = 0.01) -> np.ndarray:
    """World xy where the camera rays through pixels (row, col) meet the horizontal plane z = height."""
    rotation, translation = extrinsic[:, :3].astype(np.float64), extrinsic[:, 3].astype(np.float64)
    centre = -rotation.T @ translation
    rays = rotation.T @ (np.linalg.inv(FRONT_INTRINSIC) @ np.stack([cols + 0.5, rows + 0.5, np.ones(len(rows))]))
    scale = (height - centre[2]) / rays[2]
    return (centre[:, None] + rays * scale)[:2].T


def component_points(mask: np.ndarray, row: float, col: float, min_area: int = 15):
    """Pixel coordinates of the connected component of `mask` closest to (row, col), with its distance."""
    labels, n = ndimage.label(mask)
    best = None
    for index, sl in enumerate(ndimage.find_objects(labels), start=1):
        rows, cols = np.nonzero(labels[sl] == index)
        if len(rows) < min_area:
            continue
        rows, cols = rows + sl[0].start, cols + sl[1].start
        d = float(np.min(np.hypot(rows - row, cols - col)))
        if best is None or d < best[0]:
            best = (d, rows.astype(np.float64), cols.astype(np.float64))
    return best


def crop_box(row: float, col: float, half: int = 20, size: int = 256) -> tuple[float, float, float, float]:
    """Normalized xyxy crop centred on (row, col), clipped to the image (same size as reference crops)."""
    r, c = int(round(min(max(row, 0), size - 1))), int(round(min(max(col, 0), size - 1)))
    x1, y1, x2, y2 = max(0, c - half), max(0, r - half), min(size, c + half), min(size, r + half)
    return (x1 / size, y1 / size, x2 / size, y2 / size)


class Tracker:
    """Multi-object blob tracker: joint nearest assignment with a distance gate and an area-ratio gate.

    Two objects that touch merge into one blob of roughly twice the area; the area gate refuses that
    match, so neither identity follows the merged blob. Unmatched tracks coast on their last velocity for
    a few frames and then hold their last supported position (a missed detection does not delete an
    object).
    """

    def __init__(self, gate: float = 16.0, coast: int = 6):
        self.gate, self.coast = gate, coast
        self.tracks: dict[int, dict] = {}
        self._next = 0

    def spawn(self, blob: Blob) -> int:
        self.tracks[self._next] = {"row": blob.row, "col": blob.col, "area": float(blob.area), "vel": (0.0, 0.0),
                                   "missed": 0, "still": 0, "seen": 1}
        self._next += 1
        return self._next - 1

    def update(self, found: list[Blob], *, spawn: bool = True) -> dict[int, Blob]:
        from scipy.optimize import linear_sum_assignment

        ids = list(self.tracks)
        matched: dict[int, Blob] = {}
        if ids and found:
            cost = np.full((len(ids), len(found)), 1e6)
            for i, k in enumerate(ids):
                tr = self.tracks[k]
                row, col = tr["row"] + tr["vel"][0], tr["col"] + tr["vel"][1]
                for j, b in enumerate(found):
                    d = b.distance(row, col)
                    ratio = b.area / max(tr["area"], 1.0)
                    if d < self.gate and 0.55 < ratio < 1.7:
                        cost[i, j] = d
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    matched[ids[i]] = found[j]
        for k in ids:
            tr = self.tracks[k]
            if k in matched:
                b = matched[k]
                dr, dc = b.row - tr["row"], b.col - tr["col"]
                tr["still"] = tr["still"] + 1 if np.hypot(dr, dc) < 1.0 else 0
                tr.update(row=b.row, col=b.col, vel=(0.5 * tr["vel"][0] + 0.5 * dr, 0.5 * tr["vel"][1] + 0.5 * dc),
                          area=0.8 * tr["area"] + 0.2 * b.area, missed=0, seen=tr["seen"] + 1)
            else:
                tr["missed"] += 1
                tr["still"] = 0
                if tr["missed"] <= self.coast:
                    tr["row"] += tr["vel"][0]
                    tr["col"] += tr["vel"][1]
                else:
                    tr["vel"] = (0.0, 0.0)
        if spawn:
            used = {id(b) for b in matched.values()}
            for b in found:
                if id(b) not in used and all(b.distance(t["row"], t["col"]) > self.gate for t in self.tracks.values()):
                    self.spawn(b)
        return matched


def cube_blobs(mask: np.ndarray, min_area: int = 10, typical: float = 120.0) -> list[Blob]:
    """Cube blobs of one colour; touching same-colour cubes (one blob of ~k cube areas) are split by k-means."""
    found = blobs(mask, min_area)
    singles = sorted(b.area for b in found if b.compact and b.area >= 40)
    unit = float(np.median(singles[: max(1, len(singles) // 2 + 1)])) if len(singles) >= 2 else typical
    out = []
    for b in found:
        k = int(round(b.area / unit))
        if k < 2 or b.area < 1.6 * unit:
            out.append(b)
            continue
        x1, y1, x2, y2 = b.box
        rows, cols = np.nonzero(mask[y1:y2, x1:x2])
        points = np.stack([rows + y1, cols + x1], axis=1).astype(np.float64)
        # Deterministic k-means: start from mutually distant points.
        centres = [points[np.argmin(points[:, 0] + points[:, 1])]]
        for _ in range(k - 1):
            d = np.min([np.sum((points - c) ** 2, axis=1) for c in centres], axis=0)
            centres.append(points[int(np.argmax(d))])
        centres = np.array(centres)
        for _ in range(10):
            assign = np.argmin(((points[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
            centres = np.array([points[assign == i].mean(0) if np.any(assign == i) else centres[i] for i in range(k)])
        for i in range(k):
            part = points[assign == i]
            if len(part) < min_area:
                continue
            r1, c1 = part.min(0).astype(int)
            r2, c2 = part.max(0).astype(int) + 1
            out.append(Blob(float(part[:, 0].mean()), float(part[:, 1].mean()), len(part), (int(c1), int(r1), int(c2), int(r2))))
    return out


def ring_fraction(mask: np.ndarray, row: float, col: float, inner: float = 5.0, outer: float = 11.0) -> float:
    """Fraction of `mask` pixels in an annulus around (row, col)."""
    r0, r1 = max(0, int(row - outer)), min(mask.shape[0], int(row + outer) + 1)
    c0, c1 = max(0, int(col - outer)), min(mask.shape[1], int(col + outer) + 1)
    rows, cols = np.ogrid[r0:r1, c0:c1]
    d2 = (rows - row) ** 2 + (cols - col) ** 2
    ring = (d2 >= inner ** 2) & (d2 <= outer ** 2)
    return float(mask[r0:r1, c0:c1][ring].mean()) if ring.any() else 0.0
