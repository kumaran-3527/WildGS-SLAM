"""
Offline showcase video renderer and HUD utilities for WildGS-SLAM.

Produces a 1920x1080 poster-ready showcase_video.mp4 with:
  - Left pane: EMA-smoothed 3rd-person chase camera rendering the refined static
    3DGS map with time-colored trajectory ribbon, historical & active camera
    frustums, and a top-down 2D trajectory mini-map inset.
  - Right pane: Full-height 3x2 dark-slate dashboard with dedicated card headers:
      Row 1: Input RGB (Dynamic Scene)        | Static 3DGS Reconstruction
      Row 2: Rendered 3D Depth (Turbo)        | Removed Distractors (|Input - Static|)
      Row 3: Mapping Uncertainty (Shared MLP) | Tracking Uncertainty (BA Weight)
    plus a shared [0, 1] dynamic rejection legend bar and bottom timeline HUD.
"""

import os
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# Dark-slate UI palette (RGB)
BG_COLOR = (16, 18, 24)
PANEL_BG = (22, 25, 34)
HEADER_BG = (26, 30, 41)
BORDER_COLOR = (46, 53, 68)
TEXT_PRIMARY = (242, 245, 250)
TEXT_MUTED = (165, 174, 192)
ACCENT_TEAL = (56, 224, 194)
ACCENT_AMBER = (255, 176, 56)


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6 or not np.isfinite(n):
        return fallback.copy()
    return v / n


def compute_world_up(poses_c2w: np.ndarray) -> np.ndarray:
    """
    Estimate global world-up vector from camera poses (OpenCV convention: +Y down).
    """
    if poses_c2w is None or len(poses_c2w) == 0:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)
    cam_ups = -poses_c2w[:, :3, 1].astype(np.float64)
    mean_up = np.mean(cam_ups, axis=0)
    return _normalize(mean_up, np.array([0.0, -1.0, 0.0], dtype=np.float64))


def build_lookat_c2w(
    eye: np.ndarray,
    target: np.ndarray,
    world_up: np.ndarray,
    prev_right: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Construct a right-handed OpenCV camera-to-world matrix (+X right, +Y down, +Z forward).
    """
    z_axis = _normalize(target - eye, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    raw_right = np.cross(z_axis, world_up)
    if np.linalg.norm(raw_right) < 1e-4:
        fallback_r = (
            prev_right
            if prev_right is not None
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        # Re-orthogonalize fallback against z_axis
        raw_right = fallback_r - np.dot(fallback_r, z_axis) * z_axis
    x_axis = _normalize(raw_right, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    y_axis = _normalize(np.cross(z_axis, x_axis), np.array([0.0, 1.0, 0.0], dtype=np.float64))
    # Re-orthogonalize x_axis for exact SO(3)
    x_axis = _normalize(np.cross(y_axis, z_axis), x_axis)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = x_axis
    c2w[:3, 1] = y_axis
    c2w[:3, 2] = z_axis
    c2w[:3, 3] = eye
    return c2w


class ChaseCameraSmoother:
    """
    EMA-smoothed 3rd-person chase camera auto-scaled to the sequence trajectory.
    """

    def __init__(self, poses_c2w: np.ndarray, stride: int = 1):
        positions = poses_c2w[:, :3, 3].astype(np.float64)
        if len(positions) > 1:
            extent = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
        else:
            extent = 2.0
        self.traj_extent = max(0.8, extent)
        self.world_up = compute_world_up(poses_c2w)

        # Auto-scale trailing distance, elevation, and look-ahead to scene scale
        self.back_dist = float(np.clip(0.22 * self.traj_extent, 0.70, 2.20))
        self.up_dist = float(np.clip(0.10 * self.traj_extent, 0.28, 0.90))
        self.look_ahead = float(np.clip(0.32 * self.traj_extent, 0.75, 2.60))
        self.frustum_scale = float(np.clip(0.055 * self.traj_extent, 0.06, 0.24))

        # Scale EMA alpha with stride so responsiveness stays consistent across sequences
        self.alpha = float(np.clip(0.08 * max(1, stride), 0.07, 0.28))

        self._eye_smooth: Optional[np.ndarray] = None
        self._target_smooth: Optional[np.ndarray] = None
        self._prev_right: Optional[np.ndarray] = None

    def step(self, c2w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c2w_f64 = c2w.astype(np.float64)
        cam_pos = c2w_f64[:3, 3]
        cam_fwd = _normalize(c2w_f64[:3, 2], np.array([0.0, 0.0, 1.0], dtype=np.float64))

        eye_raw = cam_pos - self.back_dist * cam_fwd + self.up_dist * self.world_up
        target_raw = cam_pos + self.look_ahead * cam_fwd

        if self._eye_smooth is None:
            self._eye_smooth = eye_raw.copy()
            self._target_smooth = target_raw.copy()
        else:
            a = self.alpha
            self._eye_smooth = (1.0 - a) * self._eye_smooth + a * eye_raw
            self._target_smooth = (1.0 - a) * self._target_smooth + a * target_raw

        spec_c2w = build_lookat_c2w(
            self._eye_smooth, self._target_smooth, self.world_up, self._prev_right
        )
        self._prev_right = spec_c2w[:3, 0].copy()
        spec_w2c = np.linalg.inv(spec_c2w)
        return spec_c2w, spec_w2c


def clip_and_project_segment(
    p0_cam: np.ndarray,
    p1_cam: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    w: int,
    h: int,
    z_near: float = 0.05,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    Clip a 3D line segment in camera coordinates against z >= z_near before projecting.
    Prevents exploding screen coordinates when a vertex crosses behind the camera.
    """
    z0, z1 = float(p0_cam[2]), float(p1_cam[2])
    if z0 < z_near and z1 < z_near:
        return None

    a = p0_cam.copy()
    b = p1_cam.copy()
    if z0 < z_near:
        t = (z_near - z0) / max(z1 - z0, 1e-8)
        a = p0_cam + t * (p1_cam - p0_cam)
    elif z1 < z_near:
        t = (z_near - z1) / max(z0 - z1, 1e-8)
        b = p1_cam + t * (p0_cam - p1_cam)

    u0 = a[0] * fx / a[2] + cx
    v0 = a[1] * fy / a[2] + cy
    u1 = b[0] * fx / b[2] + cx
    v1 = b[1] * fy / b[2] + cy

    if not (np.isfinite(u0) and np.isfinite(v0) and np.isfinite(u1) and np.isfinite(v1)):
        return None

    # Clip projected coordinates generously so OpenCV never overflows int32
    margin = max(w, h) * 2
    if (
        (u0 < -margin and u1 < -margin)
        or (u0 > w + margin and u1 > w + margin)
        or (v0 < -margin and v1 < -margin)
        or (v0 > h + margin and v1 > h + margin)
    ):
        return None

    pt0 = (int(np.clip(round(u0), -margin, w + margin)), int(np.clip(round(v0), -margin, h + margin)))
    pt1 = (int(np.clip(round(u1), -margin, w + margin)), int(np.clip(round(v1), -margin, h + margin)))
    return pt0, pt1


def _draw_frustum(
    img: np.ndarray,
    c2w: np.ndarray,
    spec_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    scale: float,
    color: Tuple[int, int, int],
    thickness: int = 2,
    aspect: float = 1.333,
) -> None:
    h, w = img.shape[:2]
    sx = scale * 0.65 * min(1.6, max(0.8, aspect))
    sy = scale * 0.65
    sz = scale * 1.45
    corners_local = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [sx, sy, sz, 1.0],
            [-sx, sy, sz, 1.0],
            [-sx, -sy, sz, 1.0],
            [sx, -sy, sz, 1.0],
        ],
        dtype=np.float64,
    )
    rel = spec_w2c @ c2w.astype(np.float64)
    pts_cam = (rel @ corners_local.T).T[:, :3]

    edges = (
        (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 2), (2, 3), (3, 4), (4, 1),
    )
    for i0, i1 in edges:
        seg = clip_and_project_segment(pts_cam[i0], pts_cam[i1], fx, fy, cx, cy, w, h)
        if seg is not None:
            cv2.line(img, seg[0], seg[1], color, thickness, cv2.LINE_AA)


def _traj_color(frac: float) -> Tuple[int, int, int]:
    """Cool sky-blue -> vibrant teal -> bright gold gradient in RGB."""
    f = float(np.clip(frac, 0.0, 1.0))
    if f < 0.65:
        t = f / 0.65
        c0 = np.array([64.0, 156.0, 255.0])
        c1 = np.array([46.0, 230.0, 178.0])
    else:
        t = (f - 0.65) / 0.35
        c0 = np.array([46.0, 230.0, 178.0])
        c1 = np.array([255.0, 200.0, 64.0])
    c = (1.0 - t) * c0 + t * c1
    return (int(c[0]), int(c[1]), int(c[2]))


def draw_3d_overlays(
    canvas_rgb: np.ndarray,
    spec_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    traj_pts_so_far: np.ndarray,
    kf_c2ws_so_far: List[np.ndarray],
    curr_c2w: np.ndarray,
    frustum_scale: float,
    cam_aspect: float = 1.333,
) -> None:
    """Draw historical keyframe frustums, time-colored trajectory ribbon, and active frustum."""
    h, w = canvas_rgb.shape[:2]

    # 1. Subtle translucent historical keyframe frustums (thinned to <= 32 to avoid clutter)
    if len(kf_c2ws_so_far) > 0:
        overlay = canvas_rgb.copy()
        step = max(1, len(kf_c2ws_so_far) // 32)
        for kf_c2w in kf_c2ws_so_far[::step]:
            _draw_frustum(
                overlay,
                kf_c2w,
                spec_w2c,
                fx,
                fy,
                cx,
                cy,
                scale=frustum_scale * 0.72,
                color=(88, 172, 255),
                thickness=1,
                aspect=cam_aspect,
            )
        cv2.addWeighted(overlay, 0.36, canvas_rgb, 0.64, 0.0, dst=canvas_rgb)

    # 2. Time-colored trajectory ribbon with dark casing for contrast on any background
    n_pts = len(traj_pts_so_far)
    if n_pts > 1:
        pts_h = np.hstack([traj_pts_so_far.astype(np.float64), np.ones((n_pts, 1), dtype=np.float64)])
        pts_cam = (spec_w2c @ pts_h.T).T[:, :3]
        segments = []
        for i in range(1, n_pts):
            seg = clip_and_project_segment(pts_cam[i - 1], pts_cam[i], fx, fy, cx, cy, w, h)
            if seg is not None:
                segments.append((seg[0], seg[1], i / max(1, n_pts - 1)))
        for p0, p1, _ in segments:
            cv2.line(canvas_rgb, p0, p1, (10, 14, 20), 5, cv2.LINE_AA)
        for p0, p1, frac in segments:
            cv2.line(canvas_rgb, p0, p1, _traj_color(frac), 2, cv2.LINE_AA)

    # 3. Highlighted active camera frustum + center beacon
    _draw_frustum(
        canvas_rgb,
        curr_c2w,
        spec_w2c,
        fx,
        fy,
        cx,
        cy,
        scale=frustum_scale,
        color=(10, 12, 18),
        thickness=4,
        aspect=cam_aspect,
    )
    _draw_frustum(
        canvas_rgb,
        curr_c2w,
        spec_w2c,
        fx,
        fy,
        cx,
        cy,
        scale=frustum_scale,
        color=ACCENT_AMBER,
        thickness=2,
        aspect=cam_aspect,
    )
    center_cam = (spec_w2c @ np.append(curr_c2w[:3, 3].astype(np.float64), 1.0))[:3]
    if center_cam[2] > 0.05:
        uc = int(round(center_cam[0] * fx / center_cam[2] + cx))
        vc = int(round(center_cam[1] * fy / center_cam[2] + cy))
        if 0 <= uc < w and 0 <= vc < h:
            cv2.circle(canvas_rgb, (uc, vc), 5, (10, 12, 18), -1, cv2.LINE_AA)
            cv2.circle(canvas_rgb, (uc, vc), 3, ACCENT_AMBER, -1, cv2.LINE_AA)


class TopDownMiniMap:
    """Precomputes horizontal-plane projection for a jitter-free 2D trajectory inset."""

    def __init__(self, all_positions: np.ndarray, world_up: np.ndarray, size: int = 184):
        self.size = int(size)
        self.world_up = _normalize(world_up, np.array([0.0, -1.0, 0.0], dtype=np.float64))

        # Construct orthonormal horizontal basis (u_axis, v_axis) orthogonal to world_up
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(np.dot(ref, self.world_up)) > 0.9:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.u_axis = _normalize(np.cross(self.world_up, ref), np.array([1.0, 0.0, 0.0]))
        self.v_axis = _normalize(np.cross(self.world_up, self.u_axis), np.array([0.0, 0.0, 1.0]))

        pts = all_positions.astype(np.float64)
        if len(pts) == 0:
            self.pts_2d = np.zeros((0, 2), dtype=np.float64)
            self.center = np.zeros(2, dtype=np.float64)
            self.scale = 1.0
            return

        # Align primary horizontal variance along x-axis so elongated paths fit cleanly
        raw_2d = np.stack([pts @ self.u_axis, pts @ self.v_axis], axis=-1)
        if len(pts) > 2:
            centered = raw_2d - raw_2d.mean(axis=0, keepdims=True)
            cov = centered.T @ centered
            eigvals, eigvecs = np.linalg.eigh(cov)
            # eigvecs[:, 1] is largest variance direction
            rot = np.stack([eigvecs[:, 1], eigvecs[:, 0]], axis=0)
            if np.linalg.det(rot) < 0:
                rot[1] = -rot[1]
            u_new = rot[0, 0] * self.u_axis + rot[0, 1] * self.v_axis
            v_new = rot[1, 0] * self.u_axis + rot[1, 1] * self.v_axis
            self.u_axis = _normalize(u_new, self.u_axis)
            self.v_axis = _normalize(v_new, self.v_axis)
            raw_2d = np.stack([pts @ self.u_axis, pts @ self.v_axis], axis=-1)

        pmin = raw_2d.min(axis=0)
        pmax = raw_2d.max(axis=0)
        self.center = 0.5 * (pmin + pmax)
        span = float(max(pmax[0] - pmin[0], pmax[1] - pmin[1], 1e-3))
        inner = self.size - 44  # leave room for header & padding
        self.scale = inner / span
        self.pts_2d = raw_2d

    def _to_px(self, xy: np.ndarray, x0: int, y0: int) -> Tuple[int, int]:
        cx = x0 + self.size * 0.5
        cy = y0 + 22 + (self.size - 22) * 0.5
        px = cx + (xy[0] - self.center[0]) * self.scale
        py = cy - (xy[1] - self.center[1]) * self.scale
        return int(round(px)), int(round(py))

    def draw(self, canvas_rgb: np.ndarray, cur_idx: int, curr_c2w: np.ndarray, margin: int = 16) -> None:
        if len(self.pts_2d) < 2:
            return
        h, w = canvas_rgb.shape[:2]
        s = self.size
        x0 = margin
        y0 = h - s - margin
        if y0 < 40 or x0 + s >= w:
            return

        # Translucent dark card
        roi = canvas_rgb[y0 : y0 + s, x0 : x0 + s]
        bg = np.full_like(roi, (14, 17, 24), dtype=np.uint8)
        canvas_rgb[y0 : y0 + s, x0 : x0 + s] = cv2.addWeighted(bg, 0.78, roi, 0.22, 0.0)
        cv2.rectangle(canvas_rgb, (x0, y0), (x0 + s - 1, y0 + s - 1), BORDER_COLOR, 1, cv2.LINE_AA)

        # Header
        cv2.putText(
            canvas_rgb,
            "Top-Down Trajectory",
            (x0 + 10, y0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        # Full planned trajectory (faint)
        all_px = [self._to_px(p, x0, y0) for p in self.pts_2d]
        for i in range(1, len(all_px)):
            cv2.line(canvas_rgb, all_px[i - 1], all_px[i], (58, 66, 84), 1, cv2.LINE_AA)

        # Traveled trajectory up to cur_idx (bright gradient)
        end_i = min(cur_idx, len(all_px) - 1)
        for i in range(1, end_i + 1):
            frac = i / max(1, end_i)
            cv2.line(canvas_rgb, all_px[i - 1], all_px[i], _traj_color(frac), 2, cv2.LINE_AA)

        # Start marker & current heading arrow
        cv2.circle(canvas_rgb, all_px[0], 3, (96, 178, 255), -1, cv2.LINE_AA)
        cur_pt = all_px[end_i]
        fwd_3d = curr_c2w[:3, 2].astype(np.float64)
        fwd_2d = np.array([float(np.dot(fwd_3d, self.u_axis)), float(np.dot(fwd_3d, self.v_axis))])
        fn = float(np.linalg.norm(fwd_2d))
        if fn > 1e-4:
            fwd_2d /= fn
            tip = (int(round(cur_pt[0] + fwd_2d[0] * 14)), int(round(cur_pt[1] - fwd_2d[1] * 14)))
            cv2.arrowedLine(canvas_rgb, cur_pt, tip, ACCENT_AMBER, 2, cv2.LINE_AA, tipLength=0.45)
        cv2.circle(canvas_rgb, cur_pt, 4, ACCENT_AMBER, -1, cv2.LINE_AA)


def colorize_depth_turbo(depth_np: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    """Render depth map with perceptually uniform TURBO colormap and consistent sequence range."""
    d = np.nan_to_num(depth_np.astype(np.float32), nan=0.0, posinf=d_max, neginf=0.0)
    valid = d > 1e-4
    denom = max(d_max - d_min, 1e-3)
    norm = np.clip((d - d_min) / denom, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~valid] = BG_COLOR
    return rgb


def colorize_distractor_diff(gt_rgb: np.ndarray, rend_rgb: np.ndarray) -> np.ndarray:
    """
    Visualize |Input RGB - Static Render| using INFERNO so static background remains
    quiet dark purple/black while erased moving distractors glow brightly.
    """
    diff = np.abs(gt_rgb.astype(np.float32) - rend_rgb.astype(np.float32)).mean(axis=-1) / 255.0
    # Soft noise floor suppresses minor static shading variance without hiding actors
    norm = np.clip((diff - 0.03) / 0.35, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def blend_uncertainty_overlay(gt_rgb: np.ndarray, rej_01: np.ndarray) -> np.ndarray:
    """
    Blend a [0, 1] dynamic rejection map (0 = static, 1 = rejected dynamic) with INFERNO
    over dimmed grayscale GT RGB so object boundaries stay crisp and immediately legible.
    """
    h, w = gt_rgb.shape[:2]
    if rej_01.shape[:2] != (h, w):
        rej = cv2.resize(rej_01.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        rej = rej_01.astype(np.float32)
    rej = np.clip(np.nan_to_num(rej, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    gray = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dim_bg = np.repeat((gray * 0.48)[..., None], 3, axis=-1)

    heat_bgr = cv2.applyColorMap((rej * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Adaptive alpha: static background shows crisp dimmed scene; dynamic actors pop vividly
    alpha = (0.18 + 0.74 * rej)[..., None]
    out = dim_bg * (1.0 - alpha) + heat_rgb * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def fit_image_to_box(img_rgb: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    """Resize preserving aspect ratio and center cleanly inside (box_h, box_w)."""
    src_h, src_w = img_rgb.shape[:2]
    if src_w == box_w and src_h == box_h:
        return img_rgb
    scale = min(box_w / max(1, src_w), box_h / max(1, src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)
    if new_w == box_w and new_h == box_h:
        return resized
    out = np.full((box_h, box_w, 3), BG_COLOR, dtype=np.uint8)
    y0 = (box_h - new_h) // 2
    x0 = (box_w - new_w) // 2
    out[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return out


def draw_pill_badge(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    accent: Tuple[int, int, int] = ACCENT_TEAL,
    font_scale: float = 0.52,
) -> None:
    """Draw a legible translucent dark pill badge with a left accent dot."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 12, 7
    dot_space = 16
    bx0, by0 = x, y
    bx1 = min(img.shape[1] - 1, x + pad_x * 2 + dot_space + tw)
    by1 = min(img.shape[0] - 1, y + pad_y * 2 + th)
    if bx1 <= bx0 or by1 <= by0:
        return

    roi = img[by0:by1, bx0:bx1]
    dark = np.full_like(roi, (12, 14, 20), dtype=np.uint8)
    img[by0:by1, bx0:bx1] = cv2.addWeighted(dark, 0.76, roi, 0.24, 0.0)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), BORDER_COLOR, 1, cv2.LINE_AA)
    cy = (by0 + by1) // 2
    cv2.circle(img, (bx0 + pad_x + 3, cy), 4, accent, -1, cv2.LINE_AA)
    cv2.putText(
        img,
        text,
        (bx0 + pad_x + dot_space, by0 + pad_y + th),
        font,
        font_scale,
        TEXT_PRIMARY,
        1,
        cv2.LINE_AA,
    )


def compute_dashboard_layout(img_w: int, img_h: int, out_w: int = 1920, out_h: int = 1080) -> Dict[str, int]:
    """Compute pixel-exact non-overlapping geometry for 1920x1080 showcase canvas."""
    header_h = 48
    footer_h = 38
    pad = 12
    gap = 8
    card_hdr_h = 26
    legend_h = 26
    legend_gap = 8

    content_y0 = header_h + 8
    content_h = out_h - footer_h - 8 - content_y0  # 978 px

    ar = max(0.5, float(img_w) / max(1.0, float(img_h)))
    max_tile_h = (content_h - legend_h - legend_gap - 2 * gap) // 3 - card_hdr_h

    ideal_right_w = int(round(2.0 * (max_tile_h * ar) + gap))
    right_w = int(np.clip(ideal_right_w, 740, 920))
    if right_w % 2 != 0:
        right_w += 1

    tile_w = (right_w - gap) // 2
    tile_h = min(max_tile_h, int(round(tile_w / ar)))
    card_h = tile_h + card_hdr_h
    grid_total_h = 3 * card_h + 2 * gap + legend_gap + legend_h
    right_y0 = content_y0 + max(0, (content_h - grid_total_h) // 2)

    spec_w = out_w - 3 * pad - right_w
    spec_h = content_h

    return {
        "out_w": out_w,
        "out_h": out_h,
        "header_h": header_h,
        "footer_h": footer_h,
        "pad": pad,
        "gap": gap,
        "content_y0": content_y0,
        "spec_x0": pad,
        "spec_y0": content_y0,
        "spec_w": spec_w,
        "spec_h": spec_h,
        "right_x0": pad + spec_w + pad,
        "right_y0": right_y0,
        "right_w": right_w,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "card_hdr_h": card_hdr_h,
        "card_h": card_h,
        "legend_h": legend_h,
        "legend_gap": legend_gap,
    }


def _make_inferno_bar(width: int, height: int) -> np.ndarray:
    grad = np.linspace(0, 255, max(2, width), dtype=np.uint8)[None, :]
    grad = np.repeat(grad, max(1, height), axis=0)
    bgr = cv2.applyColorMap(grad, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def compose_showcase_frame(
    layout: Dict[str, int],
    spec_rgb: np.ndarray,
    tiles: List[Tuple[str, np.ndarray, Tuple[int, int, int]]],
    scene_name: str,
    frame_idx: int,
    total_frames: int,
    kf_count: int,
    num_gaussians: int,
    kf_fracs: List[float],
    fps_label: str = "",
) -> np.ndarray:
    """
    Assemble the 1920x1080 composite showcase frame (RGB uint8).
    tiles must contain 6 tuples of (title, rgb_image, accent_color) in row-major 3x2 order.
    """
    out_w, out_h = layout["out_w"], layout["out_h"]
    canvas = np.full((out_h, out_w, 3), BG_COLOR, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # --- 1. Top Header Bar ---
    hdr_h = layout["header_h"]
    canvas[0:hdr_h, :] = HEADER_BG
    cv2.line(canvas, (0, hdr_h - 1), (out_w - 1, hdr_h - 1), BORDER_COLOR, 1)

    cv2.putText(canvas, "WildGS-SLAM", (18, 32), font, 0.72, ACCENT_TEAL, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "|  Uncertainty-Aware 3DGS SLAM",
        (186, 31),
        font,
        0.54,
        TEXT_PRIMARY,
        1,
        cv2.LINE_AA,
    )
    if scene_name:
        cv2.putText(
            canvas,
            f"Scene: {scene_name}",
            (545, 31),
            font,
            0.50,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

    right_stats = f"Gaussians: {num_gaussians:,}   |   Keyframes: {kf_count}   |   Frame {frame_idx + 1}/{total_frames}"
    if fps_label:
        right_stats += f"   |   {fps_label}"
    (rw, _), _ = cv2.getTextSize(right_stats, font, 0.48, 1)
    cv2.putText(canvas, right_stats, (out_w - rw - 18, 30), font, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)

    # --- 2. Left 3D Spectator Pane ---
    sx0, sy0, sw, sh = layout["spec_x0"], layout["spec_y0"], layout["spec_w"], layout["spec_h"]
    if spec_rgb.shape[:2] != (sh, sw):
        spec_rgb = cv2.resize(spec_rgb, (sw, sh), interpolation=cv2.INTER_LINEAR)
    canvas[sy0 : sy0 + sh, sx0 : sx0 + sw] = spec_rgb
    cv2.rectangle(canvas, (sx0, sy0), (sx0 + sw - 1, sy0 + sh - 1), BORDER_COLOR, 1)
    draw_pill_badge(canvas, "3D Static Map  (Chase Camera)", sx0 + 14, sy0 + 14, accent=ACCENT_TEAL)

    # --- 3. Right 3x2 Structured Dashboard ---
    rx0, ry0 = layout["right_x0"], layout["right_y0"]
    tw, th = layout["tile_w"], layout["tile_h"]
    ch_h, card_h, gap = layout["card_hdr_h"], layout["card_h"], layout["gap"]

    for idx, (title, img, accent) in enumerate(tiles[:6]):
        row = idx // 2
        col = idx % 2
        cx0 = rx0 + col * (tw + gap)
        cy0 = ry0 + row * (card_h + gap)

        # Card background & header strip
        canvas[cy0 : cy0 + ch_h, cx0 : cx0 + tw] = HEADER_BG
        cv2.circle(canvas, (cx0 + 11, cy0 + ch_h // 2), 4, accent, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            title,
            (cx0 + 22, cy0 + ch_h - 8),
            font,
            0.44,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )

        fitted = fit_image_to_box(img, tw, th)
        canvas[cy0 + ch_h : cy0 + ch_h + th, cx0 : cx0 + tw] = fitted
        cv2.rectangle(canvas, (cx0, cy0), (cx0 + tw - 1, cy0 + card_h - 1), BORDER_COLOR, 1)

    # Shared uncertainty rejection legend bar under Row 3
    leg_y = ry0 + 3 * card_h + 2 * gap + layout["legend_gap"]
    leg_h = layout["legend_h"]
    rw_tot = layout["right_w"]
    canvas[leg_y : leg_y + leg_h, rx0 : rx0 + rw_tot] = PANEL_BG
    cv2.rectangle(canvas, (rx0, leg_y), (rx0 + rw_tot - 1, leg_y + leg_h - 1), BORDER_COLOR, 1)

    cv2.putText(canvas, "Static (0.0)", (rx0 + 10, leg_y + 17), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
    bar_x0 = rx0 + 102
    bar_x1 = rx0 + rw_tot - 150
    if bar_x1 > bar_x0 + 20:
        bar = _make_inferno_bar(bar_x1 - bar_x0, 10)
        canvas[leg_y + 8 : leg_y + 18, bar_x0:bar_x1] = bar
        cv2.rectangle(canvas, (bar_x0, leg_y + 8), (bar_x1 - 1, leg_y + 17), BORDER_COLOR, 1)
    cv2.putText(
        canvas,
        "Rejected / Dynamic (1.0)",
        (bar_x1 + 10, leg_y + 17),
        font,
        0.40,
        TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    # --- 4. Bottom Timeline HUD ---
    fy0 = out_h - layout["footer_h"]
    canvas[fy0:out_h, :] = HEADER_BG
    cv2.line(canvas, (0, fy0), (out_w - 1, fy0), BORDER_COLOR, 1)

    bar_margin = 20
    track_x0 = bar_margin
    track_x1 = out_w - bar_margin
    track_y0 = fy0 + 14
    track_y1 = fy0 + 24
    cv2.rectangle(canvas, (track_x0, track_y0), (track_x1, track_y1), (36, 42, 56), -1)

    prog = float(np.clip(frame_idx / max(1, total_frames - 1), 0.0, 1.0))
    fill_x = int(round(track_x0 + prog * (track_x1 - track_x0)))
    if fill_x > track_x0:
        cv2.rectangle(canvas, (track_x0, track_y0), (fill_x, track_y1), ACCENT_TEAL, -1)

    # Subtle keyframe ticks along timeline
    for kf_f in kf_fracs:
        tx = int(round(track_x0 + np.clip(kf_f, 0.0, 1.0) * (track_x1 - track_x0)))
        cv2.line(canvas, (tx, track_y0 - 3), (tx, track_y1 + 3), (120, 134, 160), 1)

    cv2.circle(canvas, (fill_x, (track_y0 + track_y1) // 2), 6, ACCENT_AMBER, -1, cv2.LINE_AA)
    return canvas


def finalize_mp4_h264(raw_path: str, final_path: str) -> str:
    """
    If ffmpeg is installed, transcode raw OpenCV mp4v to H.264 (yuv420p + faststart)
    for universal playback in PowerPoint, Keynote, QuickTime, and browsers.
    Falls back cleanly to moving raw_path -> final_path if ffmpeg is unavailable.
    """
    if not os.path.exists(raw_path):
        return final_path

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        tmp_h264 = final_path + ".h264.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            raw_path,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            tmp_h264,
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(tmp_h264) and os.path.getsize(tmp_h264) > 0:
                os.replace(tmp_h264, final_path)
                if os.path.exists(raw_path) and os.path.abspath(raw_path) != os.path.abspath(final_path):
                    os.remove(raw_path)
                return final_path
        except Exception:
            if os.path.exists(tmp_h264):
                try:
                    os.remove(tmp_h264)
                except OSError:
                    pass

    if os.path.abspath(raw_path) != os.path.abspath(final_path):
        os.replace(raw_path, final_path)
    return final_path
