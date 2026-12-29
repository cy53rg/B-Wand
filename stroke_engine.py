"""Stroke smoothing, curve beautification, and geometric shape autocorrect for B-Wand Whiteboard."""

from dataclasses import dataclass, field
import math
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass
class Stroke:
    points: List[Point] = field(default_factory=list)
    color: Tuple[int, int, int] = (25, 28, 35)  # BGR
    thickness: int = 4
    shape_type: str = "freehand"  # freehand, line, circle, ellipse, rectangle, triangle
    is_eraser: bool = False


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def stroke_length(points: Sequence[Point]) -> float:
    if len(points) < 2:
        return 0.0
    return sum(_dist(points[i - 1], points[i]) for i in range(1, len(points)))


def _point_line_distance(pt: Point, start: Point, end: Point) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    denom = math.hypot(dx, dy)
    if denom < 1e-6:
        return _dist(pt, start)
    return abs(dy * pt[0] - dx * pt[1] + end[0] * start[1] - end[1] * start[0]) / denom


def rdp_simplify(points: Sequence[Point], epsilon: float = 2.5) -> List[Point]:
    """Ramer-Douglas-Peucker simplification to remove micro-jitter while preserving corners."""
    if len(points) <= 2:
        return list(points)

    start, end = points[0], points[-1]
    max_dist = -1.0
    max_idx = 0
    for i in range(1, len(points) - 1):
        d = _point_line_distance(points[i], start, end)
        if d > max_dist:
            max_dist = d
            max_idx = i

    if max_dist > epsilon:
        left = rdp_simplify(points[: max_idx + 1], epsilon)
        right = rdp_simplify(points[max_idx:], epsilon)
        return left[:-1] + right
    return [start, end]


def resample_stroke(points: Sequence[Point], spacing: float = 4.0) -> List[Point]:
    """Resamples a polyline at uniform arc-length intervals for even ink flow."""
    if len(points) <= 1:
        return list(points)
    out: List[Point] = [points[0]]
    accum = 0.0
    prev = points[0]
    for curr in points[1:]:
        seg_len = _dist(prev, curr)
        if seg_len < 1e-6:
            continue
        while accum + seg_len >= spacing:
            t = (spacing - accum) / seg_len
            nx = prev[0] + t * (curr[0] - prev[0])
            ny = prev[1] + t * (curr[1] - prev[1])
            out.append((nx, ny))
            prev = (nx, ny)
            seg_len = _dist(prev, curr)
            accum = 0.0
        accum += seg_len
        prev = curr
    if _dist(out[-1], points[-1]) > 0.5:
        out.append(points[-1])
    return out


def chaikin_smooth(points: Sequence[Point], iterations: int = 2, preserve_sharp_deg: float = 75.0) -> List[Point]:
    """Corner-preserving Chaikin curve subdivision for smooth handwriting & organic curves."""
    if len(points) < 3:
        return list(points)

    pts = list(points)
    for _ in range(iterations):
        new_pts: List[Point] = [pts[0]]
        for i in range(1, len(pts) - 1):
            p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
            # Check turn angle so sharp letter corners (like A, M, Z, L) stay crisp
            v1x, v1y = p0[0] - p1[0], p0[1] - p1[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            n1 = math.hypot(v1x, v1y)
            n2 = math.hypot(v2x, v2y)
            is_sharp = False
            if n1 > 1e-4 and n2 > 1e-4:
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                angle = math.degrees(math.acos(cos_a))
                if angle < preserve_sharp_deg:
                    is_sharp = True

            if is_sharp:
                new_pts.append(p1)
            else:
                q = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
                r = (0.75 * p1[0] + 0.25 * p2[0], 0.75 * p1[1] + 0.25 * p2[1])
                new_pts.append(q)
                new_pts.append(r)
        new_pts.append(pts[-1])
        pts = new_pts
    return pts


def _generate_circle_points(cx: float, cy: float, rx: float, ry: float, segments: int = 64) -> List[Point]:
    return [
        (
            cx + rx * math.cos(2.0 * math.pi * i / segments),
            cy + ry * math.sin(2.0 * math.pi * i / segments),
        )
        for i in range(segments + 1)
    ]


def _try_snap_line(points: Sequence[Point]) -> Optional[Tuple[List[Point], str]]:
    """Snaps nearly straight strokes to crisp lines (and snaps near-horizontal/vertical)."""
    total_len = stroke_length(points)
    if total_len < 45.0:
        return None
    start, end = points[0], points[-1]
    direct = _dist(start, end)
    if direct < 40.0:
        return None

    # Straightness ratio + max perpendicular deviation (handles real webcam hand wobble)
    if direct / total_len < 0.88:
        return None
    max_dev = max(_point_line_distance(p, start, end) for p in points)
    if max_dev > max(12.0, direct * 0.06):
        return None

    # Optional axis alignment if within 6 degrees of horizontal or vertical
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    angle_deg = abs(math.degrees(math.atan2(dy, dx)))
    snapped_end = end
    if angle_deg < 6.0 or angle_deg > 174.0:
        mid_y = (start[1] + end[1]) * 0.5
        start = (start[0], mid_y)
        snapped_end = (end[0], mid_y)
    elif abs(angle_deg - 90.0) < 6.0:
        mid_x = (start[0] + end[0]) * 0.5
        start = (mid_x, start[1])
        snapped_end = (mid_x, end[1])

    return ([start, snapped_end], "line")


def _try_snap_closed_shape(points: Sequence[Point]) -> Optional[Tuple[List[Point], str]]:
    """Snaps deliberate closed geometric loops to clean circle, ellipse, rectangle, or triangle."""
    total_len = stroke_length(points)
    if total_len < 140.0 or len(points) < 12:
        return None

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    w = max_x - min_x
    h = max_y - min_y
    diag = math.hypot(w, h)
    if diag < 55.0 or w < 25.0 or h < 25.0:
        return None

    # Must be reasonably closed (start and end near each other)
    closure_dist = _dist(points[0], points[-1])
    if closure_dist > max(32.0, diag * 0.24):
        return None

    # 1. Check Circle / Ellipse fit first
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    rx = w * 0.5
    ry = h * 0.5

    # Normalized ellipse radial error: |(x-cx)^2/rx^2 + (y-cy)^2/ry^2 - 1|
    radial_errors = []
    for x, y in points:
        r_norm = math.sqrt(((x - cx) / max(rx, 1.0)) ** 2 + ((y - cy) / max(ry, 1.0)) ** 2)
        radial_errors.append(abs(r_norm - 1.0))
    mean_radial_err = sum(radial_errors) / len(radial_errors)
    max_radial_err = max(radial_errors)

    # Check angular coverage around centroid (must go nearly 360 deg, not a C-shape)
    angles = sorted(math.atan2(y - cy, x - cx) for x, y in points)
    max_gap = 0.0
    for i in range(1, len(angles)):
        max_gap = max(max_gap, angles[i] - angles[i - 1])
    wrap_gap = (angles[0] + 2.0 * math.pi) - angles[-1]
    max_gap = max(max_gap, wrap_gap)

    if mean_radial_err < 0.13 and max_radial_err < 0.32 and max_gap < 0.95:
        aspect = min(rx, ry) / max(rx, ry)
        if aspect >= 0.80:
            r = (rx + ry) * 0.5
            return (_generate_circle_points(cx, cy, r, r), "circle")
        return (_generate_circle_points(cx, cy, rx, ry), "ellipse")

    # 2. Check Polygon (Triangle or Rectangle) via RDP on closed loop
    poly = rdp_simplify(points, epsilon=max(10.0, diag * 0.055))
    # Drop duplicate closing vertex if present
    if len(poly) >= 2 and _dist(poly[0], poly[-1]) < max(28.0, diag * 0.22):
        poly = poly[:-1]

    if len(poly) == 3:
        return (poly + [poly[0]], "triangle")

    if len(poly) == 4:
        # Verify corners are roughly 90 degrees (within 28 deg)
        angles_ok = True
        for i in range(4):
            p_prev = poly[(i - 1) % 4]
            p_curr = poly[i]
            p_next = poly[(i + 1) % 4]
            v1x, v1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if n1 < 15.0 or n2 < 15.0:
                angles_ok = False
                break
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
            deg = math.degrees(math.acos(cos_a))
            if abs(deg - 90.0) > 28.0:
                angles_ok = False
                break
        if angles_ok:
            # Snap to clean axis-aligned rectangle if edges are nearly horizontal/vertical
            rect = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y), (min_x, min_y)]
            return (rect, "rectangle")

    return None


def beautify_stroke(
    raw_points: Sequence[Point],
    autocorrect_shapes: bool = True,
) -> Tuple[List[Point], str]:
    """Converts raw finger-tracked points into a clean, fluid stroke or snapped shape.

    Returns (beautified_points, shape_type).
    """
    if len(raw_points) < 2:
        return (list(raw_points), "freehand")

    # Deduplicate near-identical consecutive samples
    cleaned: List[Point] = [raw_points[0]]
    for pt in raw_points[1:]:
        if _dist(cleaned[-1], pt) >= 1.5:
            cleaned.append(pt)
    if len(cleaned) < 2:
        return (cleaned, "freehand")

    if autocorrect_shapes:
        snapped_line = _try_snap_line(cleaned)
        if snapped_line is not None:
            return snapped_line

        snapped_closed = _try_snap_closed_shape(cleaned)
        if snapped_closed is not None:
            return snapped_closed

    # Freehand & Handwriting beautification:
    # 1. Gentle RDP removes webcam micro-tremor without rounding off letter corners
    # 2. Corner-preserving Chaikin subdivision creates silky calligraphic curves
    simplified = rdp_simplify(cleaned, epsilon=2.2)
    if len(simplified) >= 3:
        smoothed = chaikin_smooth(simplified, iterations=2, preserve_sharp_deg=75.0)
        return (smoothed, "freehand")
    return (simplified, "freehand")
