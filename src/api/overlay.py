"""
overlay.py - Mesh-based garment compositor.

This version improves on the earlier pose-anchored quad warp by using a small
triangle mesh driven by shoulders, elbows, hips, and torso center. That gives
the sleeves and torso their own shape while keeping the implementation within
plain opencv-python.
"""

import json
import os

import cv2
import numpy as np


print("Mesh garment overlay started")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
USER_IMAGE = os.path.join(BASE_DIR, "data", "user.jpg")
SHIRT_CLEAN = os.path.join(BASE_DIR, "results", "cloth_clean.png")
USER_MASK = os.path.join(BASE_DIR, "results", "user_mask.png")
DEBUG_FINAL_MASK = os.path.join(BASE_DIR, "results", "debug_final_mask.png")
DEBUG_REPAIRED_TORSO_MASK = os.path.join(BASE_DIR, "results", "debug_repaired_torso_mask.png")
DEBUG_REPAIRED_SHIRT_MASK = os.path.join(BASE_DIR, "results", "debug_repaired_shirt_mask.png")
KEYPOINT_FILE = os.path.join(BASE_DIR, "results", "user_pose_keypoints.json")
OUTPUT_IMAGE = os.path.join(BASE_DIR, "results", "final_overlay.jpg")


def read_image(path, flags, label):
    image = cv2.imread(path, flags)
    if image is None:
        raise FileNotFoundError(f"{label} not found: {path}")
    return image


def sort_pair(points):
    return tuple(sorted(points, key=lambda point: point[0]))


def unit_vector(vector, fallback):
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return np.array(fallback, dtype=np.float32)
    return vector / length


def smooth_mask(mask, kernel_size):
    size = max(3, int(kernel_size))
    if size % 2 == 0:
        size += 1
    return cv2.GaussianBlur(mask, (size, size), 0)


def refine_binary_mask(mask, close_size=15, open_size=7):
    mask = (mask > 127).astype(np.uint8) * 255
    close_kernel = np.ones((close_size, close_size), dtype=np.uint8)
    open_kernel = np.ones((open_size, open_size), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    return mask


def fill_small_holes(mask, max_area):
    binary = (mask > 0).astype(np.uint8)
    inverted = (1 - binary) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    height, width = mask.shape[:2]
    filled = binary.copy()

    for label_index in range(1, num_labels):
        x, y, region_width, region_height, area = stats[label_index]
        touches_border = (
            x == 0
            or y == 0
            or x + region_width >= width
            or y + region_height >= height
        )
        if not touches_border and area <= max_area:
            filled[labels == label_index] = 1

    return (filled * 255).astype(np.uint8)


def load_optional_mask(path, image_width, image_height):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape[:2] != (image_height, image_width):
        mask = cv2.resize(mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)
    return fill_small_holes(refine_binary_mask(mask), 1800)


def crop_to_alpha(rgba):
    alpha = rgba[:, :, 3]
    non_zero = cv2.findNonZero(alpha)
    if non_zero is None:
        raise ValueError("Garment alpha is empty after preprocessing")

    x, y, width, height = cv2.boundingRect(non_zero)
    return rgba[y:y + height, x:x + width]


def premultiply_rgba(rgba):
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    color = rgba[:, :, :3].astype(np.float32) * alpha
    return np.dstack([color, rgba[:, :, 3].astype(np.float32)])


def unpremultiply_rgba(rgba):
    alpha = rgba[:, :, 3:4]
    factor = np.maximum(alpha / 255.0, 1e-5)
    color = rgba[:, :, :3] / factor
    return np.dstack([np.clip(color, 0, 255), np.clip(alpha, 0, 255)])


def clip_points(points, width, height):
    clipped = {}
    for name, point in points.items():
        clipped[name] = np.array(
            [
                float(np.clip(point[0], 0, width - 1)),
                float(np.clip(point[1], 0, height - 1)),
            ],
            dtype=np.float32,
        )
    return clipped


def blend_point(original, target, weight):
    return original * (1.0 - weight) + target * weight


def span_width(span):
    if span is None:
        return 0.0
    return float(span[1] - span[0])


def anchored_mask_span(mask, y, anchor_x, band):
    height, width = mask.shape[:2]
    anchor_x = int(np.clip(round(anchor_x), 0, width - 1))
    y0 = max(0, int(y - band))
    y1 = min(height, int(y + band + 1))

    left_edges = []
    right_edges = []

    for row_index in range(y0, y1):
        row = mask[row_index] > 0
        non_zero = np.flatnonzero(row)
        if non_zero.size == 0:
            continue

        anchor = anchor_x
        if not row[anchor]:
            anchor = int(non_zero[np.argmin(np.abs(non_zero - anchor_x))])

        left = anchor
        while left > 0 and row[left - 1]:
            left -= 1

        right = anchor
        while right < width - 1 and row[right + 1]:
            right += 1

        left_edges.append(left)
        right_edges.append(right)

    if not left_edges:
        return None

    return float(np.mean(left_edges)), float(np.mean(right_edges))


def centered_mask_span(mask, y, center_x, band):
    return anchored_mask_span(mask, y, center_x, band)


def estimate_background_color(image):
    height, width = image.shape[:2]
    patch_h = max(12, height // 10)
    patch_w = max(12, width // 10)
    patches = [
        image[:patch_h, :patch_w],
        image[:patch_h, width - patch_w:],
        image[height - patch_h:, :patch_w],
        image[height - patch_h:, width - patch_w:],
    ]
    pixels = np.concatenate([patch.reshape(-1, 3) for patch in patches], axis=0)
    return np.median(pixels, axis=0).astype(np.float32)


def average_row_bounds(mask, y, band):
    height, width = mask.shape[:2]
    y0 = max(0, int(y - band))
    y1 = min(height, int(y + band + 1))

    left_edges = []
    right_edges = []

    for row_index in range(y0, y1):
        non_zero = np.flatnonzero(mask[row_index] > 0)
        if non_zero.size == 0:
            continue
        left_edges.append(non_zero[0])
        right_edges.append(non_zero[-1])

    if not left_edges:
        return 0.0, float(width - 1)

    return float(np.mean(left_edges)), float(np.mean(right_edges))


def nearest_row_bounds(mask, y, max_offset):
    height = mask.shape[0]
    y_int = int(np.clip(round(y), 0, height - 1))

    for offset in range(max(0, int(max_offset)) + 1):
        candidates = [y_int] if offset == 0 else [y_int - offset, y_int + offset]
        for candidate in candidates:
            if candidate < 0 or candidate >= height:
                continue
            non_zero = np.flatnonzero(mask[candidate] > 0)
            if non_zero.size > 0:
                return float(non_zero[0]), float(non_zero[-1]), float(candidate)

    return 0.0, float(mask.shape[1] - 1), float(y_int)


def average_center(mask, y, band):
    left, right = average_row_bounds(mask, y, band)
    return (left + right) * 0.5


def row_runs(row):
    non_zero = np.flatnonzero(row > 0)
    if non_zero.size == 0:
        return []

    breaks = np.where(np.diff(non_zero) > 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, non_zero.size - 1]
    return [(int(non_zero[start]), int(non_zero[end])) for start, end in zip(starts, ends)]


def average_outer_run(mask, y, band, side):
    y0 = max(0, int(y - band))
    y1 = min(mask.shape[0], int(y + band + 1))

    centers = []
    rows = []

    for row_index in range(y0, y1):
        runs = row_runs(mask[row_index])
        if not runs:
            continue

        start, end = runs[0] if side == "left" else runs[-1]
        if side == "left":
            centers.append(start * 0.72 + end * 0.28)
        else:
            centers.append(start * 0.28 + end * 0.72)
        rows.append(row_index)

    if not centers:
        left, right = average_row_bounds(mask, y, band)
        x = left if side == "left" else right
        return np.array([x, float(y)], dtype=np.float32)

    return np.array([float(np.mean(centers)), float(np.mean(rows))], dtype=np.float32)


def lowest_protrusion_row(mask, reference_edge, y_start, y_end, side, threshold, band=3):
    height = mask.shape[0]
    y0 = max(0, int(y_start))
    y1 = min(height - 1, int(y_end))
    if y1 < y0:
        return None

    best_y = None
    for row_index in range(y0, y1 + 1):
        left, right = average_row_bounds(mask, row_index, band)
        protrusion = reference_edge - left if side == "left" else right - reference_edge
        if protrusion > threshold:
            best_y = float(row_index)

    return best_y


def top_mask_point(mask, center_x, y_min, y_max, x_radius, side):
    height, width = mask.shape[:2]
    y0 = max(0, int(y_min))
    y1 = min(height, int(y_max))
    if y1 <= y0:
        return None

    x_center = int(np.clip(round(center_x), 0, width - 1))
    x0 = max(0, x_center - int(x_radius))
    x1 = min(width, x_center + int(x_radius) + 1)

    best = None
    best_score = None

    for x in range(x0, x1):
        non_zero = np.flatnonzero(mask[y0:y1, x] > 0)
        if non_zero.size == 0:
            continue

        y = int(y0 + non_zero[0])
        outer_bias = (x - x_center) if side == "right" else (x_center - x)
        score = y * 10.0 - outer_bias

        if best_score is None or score < best_score:
            best_score = score
            best = np.array([float(x), float(y)], dtype=np.float32)

    return best


def neckline_anchor(mask):
    height, width = mask.shape[:2]
    x0 = int(width * 0.32)
    x1 = int(width * 0.68)
    top_hits = []

    for x in range(x0, max(x0 + 1, x1)):
        non_zero = np.flatnonzero(mask[:, x] > 0)
        if non_zero.size > 0:
            top_hits.append((x, non_zero[0]))

    if not top_hits:
        return np.array([width * 0.5, height * 0.08], dtype=np.float32)

    xs = np.array([entry[0] for entry in top_hits], dtype=np.float32)
    ys = np.array([entry[1] for entry in top_hits], dtype=np.float32)
    return np.array([float(np.mean(xs)), float(np.percentile(ys, 60))], dtype=np.float32)


def build_source_points(shirt_rgba):
    alpha = shirt_rgba[:, :, 3]
    mask = (alpha > 12).astype(np.uint8) * 255
    height, width = mask.shape[:2]

    non_zero = cv2.findNonZero(mask)
    if non_zero is None:
        raise ValueError("Garment mask is empty")

    _, top, _, box_height = cv2.boundingRect(non_zero)
    bottom = top + box_height - 1
    span_height = max(1, bottom - top)

    shoulder_y = top + span_height * 0.11
    chest_y = top + span_height * 0.35
    elbow_y = top + span_height * 0.50
    waist_y = top + span_height * 0.63
    lower_y = top + span_height * 0.79
    hem_y = top + span_height * 0.97
    mid_y = chest_y * 0.42 + waist_y * 0.58

    shoulder_left, shoulder_right = average_row_bounds(mask, shoulder_y, 4)
    chest_left, chest_right = average_row_bounds(mask, chest_y, 4)
    elbow_left, elbow_right = average_row_bounds(mask, elbow_y, 6)
    waist_left, waist_right = average_row_bounds(mask, waist_y, 5)
    lower_left, lower_right = average_row_bounds(mask, lower_y, 4)
    hem_left, hem_right = average_row_bounds(mask, hem_y, 3)
    left_torso_edge = chest_left * 0.46 + waist_left * 0.54
    right_torso_edge = chest_right * 0.46 + waist_right * 0.54
    sleeve_threshold = max(6.0, width * 0.03)
    left_cuff_y = lowest_protrusion_row(
        mask,
        left_torso_edge,
        elbow_y - span_height * 0.06,
        lower_y,
        "left",
        sleeve_threshold,
    )
    right_cuff_y = lowest_protrusion_row(
        mask,
        right_torso_edge,
        elbow_y - span_height * 0.06,
        lower_y,
        "right",
        sleeve_threshold,
    )
    if left_cuff_y is None:
        left_cuff_y = min(lower_y, elbow_y + span_height * 0.10)
    if right_cuff_y is None:
        right_cuff_y = min(lower_y, elbow_y + span_height * 0.10)

    left_cuff = average_outer_run(mask, left_cuff_y, 8, "left")
    right_cuff = average_outer_run(mask, right_cuff_y, 8, "right")
    shoulder_x_band = max(10, int(width * 0.12))
    left_shoulder_top = top_mask_point(
        mask,
        shoulder_left,
        top + span_height * 0.02,
        chest_y,
        shoulder_x_band,
        "left",
    )
    right_shoulder_top = top_mask_point(
        mask,
        shoulder_right,
        top + span_height * 0.02,
        chest_y,
        shoulder_x_band,
        "right",
    )

    collar = neckline_anchor(mask)
    chest_center_x = average_center(mask, chest_y, 4)
    lower_center_x = average_center(mask, lower_y, 4)
    left_shoulder_point = np.array([shoulder_left, shoulder_y], dtype=np.float32)
    right_shoulder_point = np.array([shoulder_right, shoulder_y], dtype=np.float32)

    if left_shoulder_top is not None:
        left_shoulder_point = blend_point(
            left_shoulder_point,
            np.array(
                [
                    left_shoulder_top[0] + width * 0.006,
                    left_shoulder_top[1] + span_height * 0.040,
                ],
                dtype=np.float32,
            ),
            0.78,
        )

    if right_shoulder_top is not None:
        right_shoulder_point = blend_point(
            right_shoulder_point,
            np.array(
                [
                    right_shoulder_top[0] - width * 0.006,
                    right_shoulder_top[1] + span_height * 0.040,
                ],
                dtype=np.float32,
            ),
            0.78,
        )

    left_yoke_top = top_mask_point(
        mask,
        collar[0] * 0.32 + left_shoulder_point[0] * 0.68,
        top + span_height * 0.02,
        chest_y,
        shoulder_x_band,
        "left",
    )
    right_yoke_top = top_mask_point(
        mask,
        collar[0] * 0.32 + right_shoulder_point[0] * 0.68,
        top + span_height * 0.02,
        chest_y,
        shoulder_x_band,
        "right",
    )
    left_yoke_point = collar * 0.38 + left_shoulder_point * 0.62 + np.array([width * 0.004, span_height * 0.012], dtype=np.float32)
    right_yoke_point = collar * 0.38 + right_shoulder_point * 0.62 + np.array([-width * 0.004, span_height * 0.012], dtype=np.float32)

    if left_yoke_top is not None:
        left_yoke_point = blend_point(
            left_yoke_point,
            np.array(
                [
                    left_yoke_top[0] + width * 0.004,
                    left_yoke_top[1] + span_height * 0.028,
                ],
                dtype=np.float32,
            ),
            0.70,
        )

    if right_yoke_top is not None:
        right_yoke_point = blend_point(
            right_yoke_point,
            np.array(
                [
                    right_yoke_top[0] - width * 0.004,
                    right_yoke_top[1] + span_height * 0.028,
                ],
                dtype=np.float32,
            ),
            0.70,
        )

    return {
        "collar": collar,
        "left_yoke": left_yoke_point,
        "right_yoke": right_yoke_point,
        "left_shoulder": left_shoulder_point,
        "right_shoulder": right_shoulder_point,
        "left_chest": np.array([chest_left, chest_y], dtype=np.float32),
        "right_chest": np.array([chest_right, chest_y], dtype=np.float32),
        "left_mid": np.array([chest_left * 0.45 + waist_left * 0.55, mid_y], dtype=np.float32),
        "right_mid": np.array([chest_right * 0.45 + waist_right * 0.55, mid_y], dtype=np.float32),
        "left_elbow": np.array([elbow_left, elbow_y], dtype=np.float32),
        "right_elbow": np.array([elbow_right, elbow_y], dtype=np.float32),
        "left_cuff": left_cuff,
        "right_cuff": right_cuff,
        "chest_center": np.array([chest_center_x, chest_y], dtype=np.float32),
        "left_waist": np.array([waist_left, waist_y], dtype=np.float32),
        "right_waist": np.array([waist_right, waist_y], dtype=np.float32),
        "lower_center": np.array([lower_center_x, lower_y], dtype=np.float32),
        "left_hem": np.array([lower_left * 0.35 + hem_left * 0.65, hem_y], dtype=np.float32),
        "right_hem": np.array([lower_right * 0.35 + hem_right * 0.65, hem_y], dtype=np.float32),
    }


def build_destination_points(keypoints, user_mask, image_width, image_height):
    nose = np.array([keypoints["nose"]["x"], keypoints["nose"]["y"]], dtype=np.float32)
    neck = np.array([keypoints["neck"]["x"], keypoints["neck"]["y"]], dtype=np.float32)
    torso_center = np.array(
        [keypoints["torso_center"]["x"], keypoints["torso_center"]["y"]],
        dtype=np.float32,
    )

    shoulder_left, shoulder_right = sort_pair(
        [
            np.array([keypoints["left_shoulder"]["x"], keypoints["left_shoulder"]["y"]], dtype=np.float32),
            np.array([keypoints["right_shoulder"]["x"], keypoints["right_shoulder"]["y"]], dtype=np.float32),
        ]
    )
    hip_left, hip_right = sort_pair(
        [
            np.array([keypoints["left_hip"]["x"], keypoints["left_hip"]["y"]], dtype=np.float32),
            np.array([keypoints["right_hip"]["x"], keypoints["right_hip"]["y"]], dtype=np.float32),
        ]
    )
    elbow_left, elbow_right = sort_pair(
        [
            np.array([keypoints["left_elbow"]["x"], keypoints["left_elbow"]["y"]], dtype=np.float32),
            np.array([keypoints["right_elbow"]["x"], keypoints["right_elbow"]["y"]], dtype=np.float32),
        ]
    )

    shoulder_center = (shoulder_left + shoulder_right) / 2.0
    hip_center = (hip_left + hip_right) / 2.0
    torso_height = max(float(np.linalg.norm(hip_center - shoulder_center)), 1.0)
    shoulder_span = max(float(np.linalg.norm(shoulder_right - shoulder_left)), 1.0)
    hip_span = max(float(np.linalg.norm(hip_right - hip_left)), shoulder_span * 0.72)

    left_shoulder = (
        shoulder_left
        + unit_vector(shoulder_left - shoulder_center, (-1.0, 0.0)) * shoulder_span * 0.04
        + np.array([0.0, -torso_height * 0.03], dtype=np.float32)
    )
    right_shoulder = (
        shoulder_right
        + unit_vector(shoulder_right - shoulder_center, (1.0, 0.0)) * shoulder_span * 0.04
        + np.array([0.0, -torso_height * 0.03], dtype=np.float32)
    )

    left_waist = (
        hip_left
        + unit_vector(hip_left - hip_center, (-1.0, 0.0)) * hip_span * 0.04
        + np.array([0.0, -torso_height * 0.03], dtype=np.float32)
    )
    right_waist = (
        hip_right
        + unit_vector(hip_right - hip_center, (1.0, 0.0)) * hip_span * 0.04
        + np.array([0.0, -torso_height * 0.03], dtype=np.float32)
    )

    left_elbow = elbow_left.copy()
    left_elbow[1] = np.clip(
        left_elbow[1],
        left_shoulder[1] + torso_height * 0.18,
        left_waist[1] + torso_height * 0.08,
    )
    left_elbow += unit_vector(left_elbow - shoulder_center, (-1.0, 0.0)) * shoulder_span * 0.05
    left_elbow[0] = min(left_elbow[0], left_shoulder[0] - shoulder_span * 0.05)

    right_elbow = elbow_right.copy()
    right_elbow[1] = np.clip(
        right_elbow[1],
        right_shoulder[1] + torso_height * 0.18,
        right_waist[1] + torso_height * 0.08,
    )
    right_elbow += unit_vector(right_elbow - shoulder_center, (1.0, 0.0)) * shoulder_span * 0.05
    right_elbow[0] = max(right_elbow[0], right_shoulder[0] + shoulder_span * 0.05)

    hem_inset = shoulder_span * 0.24
    hem_drop = torso_height * 0.15
    left_hem = left_waist + np.array([hem_inset, hem_drop], dtype=np.float32)
    right_hem = right_waist + np.array([-hem_inset, hem_drop], dtype=np.float32)

    left_chest = left_shoulder * 0.55 + left_waist * 0.45 + np.array([shoulder_span * 0.03, -torso_height * 0.08], dtype=np.float32)
    right_chest = right_shoulder * 0.55 + right_waist * 0.45 + np.array([-shoulder_span * 0.03, -torso_height * 0.08], dtype=np.float32)
    left_mid = left_chest * 0.46 + left_waist * 0.54 + np.array([shoulder_span * 0.015, torso_height * 0.02], dtype=np.float32)
    right_mid = right_chest * 0.46 + right_waist * 0.54 + np.array([-shoulder_span * 0.015, torso_height * 0.02], dtype=np.float32)
    chest_center = shoulder_center * 0.52 + torso_center * 0.48 + np.array([0.0, -torso_height * 0.05], dtype=np.float32)
    lower_center = torso_center * 0.42 + hip_center * 0.58 + np.array([0.0, torso_height * 0.18], dtype=np.float32)

    mask_band = max(3, int(torso_height * 0.03))
    span_center_x = torso_center[0]
    shoulder_row = shoulder_center[1] + torso_height * 0.04
    chest_row = shoulder_center[1] + torso_height * 0.32
    mid_row = shoulder_center[1] + torso_height * 0.45
    waist_row = shoulder_center[1] + torso_height * 0.58
    hem_row = shoulder_center[1] + torso_height * 0.76

    shoulder_mask_span = centered_mask_span(user_mask, shoulder_row, span_center_x, mask_band)
    chest_mask_span = centered_mask_span(user_mask, chest_row, span_center_x, mask_band)
    mid_mask_span = centered_mask_span(user_mask, mid_row, span_center_x, mask_band)
    waist_mask_span = centered_mask_span(user_mask, waist_row, span_center_x, mask_band)
    hem_mask_span = centered_mask_span(user_mask, hem_row, span_center_x, mask_band)
    left_elbow_mask_span = anchored_mask_span(user_mask, left_elbow[1], left_elbow[0], mask_band)
    right_elbow_mask_span = anchored_mask_span(user_mask, right_elbow[1], right_elbow[0], mask_band)
    shoulder_top_min = neck[1] - torso_height * 0.14
    shoulder_top_max = shoulder_center[1] + torso_height * 0.05
    shoulder_x_band = max(10, int(shoulder_span * 0.22))
    left_shoulder_top = top_mask_point(
        user_mask,
        left_shoulder[0],
        shoulder_top_min,
        shoulder_top_max,
        shoulder_x_band,
        "left",
    )
    right_shoulder_top = top_mask_point(
        user_mask,
        right_shoulder[0],
        shoulder_top_min,
        shoulder_top_max,
        shoulder_x_band,
        "right",
    )

    if span_width(shoulder_mask_span) > shoulder_span * 0.55:
        left_shoulder = blend_point(
            left_shoulder,
            np.array(
                [shoulder_mask_span[0] + shoulder_span * 0.02, shoulder_row - torso_height * 0.03],
                dtype=np.float32,
            ),
            0.58,
        )
        right_shoulder = blend_point(
            right_shoulder,
            np.array(
                [shoulder_mask_span[1] - shoulder_span * 0.02, shoulder_row - torso_height * 0.03],
                dtype=np.float32,
            ),
            0.58,
        )

    if left_shoulder_top is not None:
        left_shoulder = blend_point(
            left_shoulder,
            np.array(
                [
                    left_shoulder_top[0] + shoulder_span * 0.018,
                    left_shoulder_top[1] + torso_height * 0.016,
                ],
                dtype=np.float32,
            ),
            0.90,
        )

    if right_shoulder_top is not None:
        right_shoulder = blend_point(
            right_shoulder,
            np.array(
                [
                    right_shoulder_top[0] - shoulder_span * 0.018,
                    right_shoulder_top[1] + torso_height * 0.016,
                ],
                dtype=np.float32,
            ),
            0.90,
        )

    if span_width(chest_mask_span) > shoulder_span * 0.42:
        left_chest = blend_point(
            left_chest,
            np.array([chest_mask_span[0] + shoulder_span * 0.08, chest_row], dtype=np.float32),
            0.72,
        )
        right_chest = blend_point(
            right_chest,
            np.array([chest_mask_span[1] - shoulder_span * 0.08, chest_row], dtype=np.float32),
            0.72,
        )
        chest_center = blend_point(
            chest_center,
            np.array(
                [(chest_mask_span[0] + chest_mask_span[1]) * 0.5, chest_row - torso_height * 0.01],
                dtype=np.float32,
            ),
            0.70,
        )

    if span_width(mid_mask_span) > shoulder_span * 0.34:
        left_mid = blend_point(
            left_mid,
            np.array([mid_mask_span[0] + shoulder_span * 0.10, mid_row], dtype=np.float32),
            0.76,
        )
        right_mid = blend_point(
            right_mid,
            np.array([mid_mask_span[1] - shoulder_span * 0.10, mid_row], dtype=np.float32),
            0.76,
        )

    if span_width(waist_mask_span) > shoulder_span * 0.28:
        left_waist = blend_point(
            left_waist,
            np.array([waist_mask_span[0] + shoulder_span * 0.09, waist_row], dtype=np.float32),
            0.70,
        )
        right_waist = blend_point(
            right_waist,
            np.array([waist_mask_span[1] - shoulder_span * 0.09, waist_row], dtype=np.float32),
            0.70,
        )

    if span_width(hem_mask_span) > shoulder_span * 0.24:
        left_hem = blend_point(
            left_hem,
            np.array([hem_mask_span[0] + shoulder_span * 0.22, hem_row], dtype=np.float32),
            0.68,
        )
        right_hem = blend_point(
            right_hem,
            np.array([hem_mask_span[1] - shoulder_span * 0.22, hem_row], dtype=np.float32),
            0.68,
        )
        lower_center = blend_point(
            lower_center,
            np.array(
                [(hem_mask_span[0] + hem_mask_span[1]) * 0.5, hem_row - torso_height * 0.03],
                dtype=np.float32,
            ),
            0.50,
        )

    if span_width(left_elbow_mask_span) > shoulder_span * 0.18:
        left_elbow = blend_point(
            left_elbow,
            np.array([left_elbow_mask_span[0] + shoulder_span * 0.06, left_elbow[1]], dtype=np.float32),
            0.46,
        )

    if span_width(right_elbow_mask_span) > shoulder_span * 0.18:
        right_elbow = blend_point(
            right_elbow,
            np.array([right_elbow_mask_span[1] - shoulder_span * 0.06, right_elbow[1]], dtype=np.float32),
            0.46,
        )

    forearm_extension = torso_height * 0.15
    left_arm_dir = unit_vector(left_elbow - left_shoulder, (-1.0, 0.75))
    right_arm_dir = unit_vector(right_elbow - right_shoulder, (1.0, 0.75))
    left_cuff = left_elbow + left_arm_dir * forearm_extension
    right_cuff = right_elbow + right_arm_dir * forearm_extension

    cuff_min_y = min(left_elbow[1], right_elbow[1]) + torso_height * 0.03
    cuff_max_y = max(
        cuff_min_y + 1.0,
        min(image_height - 1.0, max(left_hem[1], right_hem[1]) - torso_height * 0.10),
    )
    left_cuff[1] = float(np.clip(left_cuff[1], cuff_min_y, cuff_max_y))
    right_cuff[1] = float(np.clip(right_cuff[1], cuff_min_y, cuff_max_y))
    left_cuff[0] = min(left_cuff[0], left_elbow[0] - shoulder_span * 0.03)
    right_cuff[0] = max(right_cuff[0], right_elbow[0] + shoulder_span * 0.03)

    left_cuff_mask_span = anchored_mask_span(user_mask, left_cuff[1], left_cuff[0], mask_band)
    right_cuff_mask_span = anchored_mask_span(user_mask, right_cuff[1], right_cuff[0], mask_band)

    if span_width(left_cuff_mask_span) > shoulder_span * 0.08:
        left_cuff = blend_point(
            left_cuff,
            np.array([left_cuff_mask_span[0] + shoulder_span * 0.04, left_cuff[1]], dtype=np.float32),
            0.82,
        )

    if span_width(right_cuff_mask_span) > shoulder_span * 0.08:
        right_cuff = blend_point(
            right_cuff,
            np.array([right_cuff_mask_span[1] - shoulder_span * 0.04, right_cuff[1]], dtype=np.float32),
            0.82,
        )

    collar = np.array(
        [
            neck[0],
            min(left_shoulder[1], right_shoulder[1]) - max(18.0, torso_height * 0.07),
        ],
        dtype=np.float32,
    )
    yoke_top_min = collar[1] - torso_height * 0.02
    yoke_top_max = min(left_chest[1], right_chest[1])
    yoke_x_band = max(10, int(shoulder_span * 0.18))
    left_yoke_top = top_mask_point(
        user_mask,
        collar[0] * 0.34 + left_shoulder[0] * 0.66,
        yoke_top_min,
        yoke_top_max,
        yoke_x_band,
        "left",
    )
    right_yoke_top = top_mask_point(
        user_mask,
        collar[0] * 0.34 + right_shoulder[0] * 0.66,
        yoke_top_min,
        yoke_top_max,
        yoke_x_band,
        "right",
    )
    left_yoke = collar * 0.38 + left_shoulder * 0.62 + np.array([shoulder_span * 0.012, torso_height * 0.018], dtype=np.float32)
    right_yoke = collar * 0.38 + right_shoulder * 0.62 + np.array([-shoulder_span * 0.012, torso_height * 0.018], dtype=np.float32)

    if left_yoke_top is not None:
        left_yoke = blend_point(
            left_yoke,
            np.array(
                [
                    left_yoke_top[0] + shoulder_span * 0.012,
                    left_yoke_top[1] + torso_height * 0.020,
                ],
                dtype=np.float32,
            ),
            0.82,
        )

    if right_yoke_top is not None:
        right_yoke = blend_point(
            right_yoke,
            np.array(
                [
                    right_yoke_top[0] - shoulder_span * 0.012,
                    right_yoke_top[1] + torso_height * 0.020,
                ],
                dtype=np.float32,
            ),
            0.82,
        )

    points = {
        "collar": collar,
        "left_yoke": left_yoke,
        "right_yoke": right_yoke,
        "left_shoulder": left_shoulder,
        "right_shoulder": right_shoulder,
        "left_chest": left_chest,
        "right_chest": right_chest,
        "left_mid": left_mid,
        "right_mid": right_mid,
        "left_elbow": left_elbow,
        "right_elbow": right_elbow,
        "left_cuff": left_cuff,
        "right_cuff": right_cuff,
        "chest_center": chest_center,
        "left_waist": left_waist,
        "right_waist": right_waist,
        "lower_center": lower_center,
        "left_hem": left_hem,
        "right_hem": right_hem,
    }

    return clip_points(points, image_width, image_height), shoulder_span, torso_height, nose, neck


def warp_triangle(source_rgba, src_triangle, dst_triangle, accum, weight):
    src_rect = cv2.boundingRect(np.float32([src_triangle]))
    dst_rect = cv2.boundingRect(np.float32([dst_triangle]))
    sx, sy, sw, sh = src_rect
    dx, dy, dw, dh = dst_rect

    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        return

    source_roi = source_rgba[sy:sy + sh, sx:sx + sw]
    if source_roi.size == 0:
        return

    src_local = src_triangle - np.array([sx, sy], dtype=np.float32)
    dst_local = dst_triangle - np.array([dx, dy], dtype=np.float32)

    transform = cv2.getAffineTransform(src_local.astype(np.float32), dst_local.astype(np.float32))
    warped = cv2.warpAffine(
        source_roi,
        transform,
        (dw, dh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    triangle_mask = np.zeros((dh, dw), dtype=np.float32)
    cv2.fillConvexPoly(triangle_mask, np.int32(np.round(dst_local)), 1.0, lineType=cv2.LINE_AA)

    x1, y1 = max(dx, 0), max(dy, 0)
    x2, y2 = min(dx + dw, accum.shape[1]), min(dy + dh, accum.shape[0])
    if x2 <= x1 or y2 <= y1:
        return

    cx1, cy1 = x1 - dx, y1 - dy
    cx2, cy2 = cx1 + (x2 - x1), cy1 + (y2 - y1)

    mask_crop = triangle_mask[cy1:cy2, cx1:cx2][..., None]
    accum[y1:y2, x1:x2] += warped[cy1:cy2, cx1:cx2].astype(np.float32) * mask_crop
    weight[y1:y2, x1:x2] += mask_crop


def warp_mesh(source_rgba, src_points, dst_points, triangles, output_shape):
    output_height, output_width = output_shape[:2]
    accum = np.zeros((output_height, output_width, 4), dtype=np.float32)
    weight = np.zeros((output_height, output_width, 1), dtype=np.float32)

    for triangle in triangles:
        src_triangle = np.float32([src_points[name] for name in triangle])
        dst_triangle = np.float32([dst_points[name] for name in triangle])
        warp_triangle(source_rgba, src_triangle, dst_triangle, accum, weight)

    return accum / np.maximum(weight, 1e-6)


def blend_rgba_layers(base_rgba, overlay_rgba, overlay_mask, strength=1.0):
    base_alpha = np.clip(base_rgba[:, :, 3] / 255.0, 0.0, 1.0)
    overlay_alpha = np.clip(overlay_rgba[:, :, 3] / 255.0, 0.0, 1.0)
    mix = np.clip(overlay_mask * overlay_alpha * strength, 0.0, 1.0)

    mixed_rgb = (
        base_rgba[:, :, :3].astype(np.float32) * (1.0 - mix[..., None])
        + overlay_rgba[:, :, :3].astype(np.float32) * mix[..., None]
    )
    mixed_alpha = np.maximum(base_alpha, mix)
    return np.dstack([mixed_rgb, mixed_alpha * 255.0]).astype(np.float32)


def build_placement_mask(image_shape, points, triangles, face_cutoff):
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for triangle in triangles:
        polygon = np.array([points[name] for name in triangle], dtype=np.int32)
        cv2.fillConvexPoly(mask, polygon, 255, lineType=cv2.LINE_AA)
    mask[:max(0, face_cutoff), :] = 0
    return smooth_mask(mask.astype(np.float32) / 255.0, 21)


def build_torso_core_mask(image_shape, points, face_cutoff):
    height, width = image_shape[:2]
    polygon = np.array(
        [
            points["collar"] * 0.26 + points["right_shoulder"] * 0.74,
            points["right_shoulder"] * 0.74 + points["right_chest"] * 0.26,
            points["right_chest"],
            points["right_mid"],
            points["right_waist"],
            points["right_hem"] * 0.72 + points["lower_center"] * 0.28,
            points["left_hem"] * 0.72 + points["lower_center"] * 0.28,
            points["left_waist"],
            points["left_mid"],
            points["left_chest"],
            points["left_shoulder"] * 0.74 + points["left_chest"] * 0.26,
            points["collar"] * 0.26 + points["left_shoulder"] * 0.74,
        ],
        dtype=np.int32,
    )

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    mask[:max(0, face_cutoff), :] = 0
    return smooth_mask(mask.astype(np.float32) / 255.0, 23)


def build_collar_region_mask(user_mask, points, face_cutoff, shoulder_span, torso_height):
    height, width = user_mask.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    upper_left = points["collar"] * 0.54 + points["left_shoulder"] * 0.46
    upper_inner_left = points["collar"] * 0.72 + points["left_chest"] * 0.28
    upper_inner_right = points["collar"] * 0.72 + points["right_chest"] * 0.28
    upper_right = points["collar"] * 0.54 + points["right_shoulder"] * 0.46
    lower_left = points["collar"] * 0.28 + points["left_chest"] * 0.72
    lower_center = points["collar"] * 0.10 + points["chest_center"] * 0.90
    lower_right = points["collar"] * 0.28 + points["right_chest"] * 0.72
    collar_polygon = np.array(
        [
            upper_left,
            upper_inner_left,
            points["collar"],
            upper_inner_right,
            upper_right,
            lower_right,
            lower_center,
            lower_left,
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [collar_polygon], 255)
    cv2.circle(mask, tuple(np.round(points["collar"]).astype(np.int32)), max(7, int(shoulder_span * 0.04)), 255, -1, lineType=cv2.LINE_AA)
    mask[:max(0, face_cutoff), :] = 0
    chest_limit = int(min(height - 1, max(points["left_chest"][1], points["right_chest"][1]) + torso_height * 0.01))
    mask[chest_limit + 1:, :] = 0
    mask = cv2.bitwise_and(mask, user_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return mask


def build_single_arm_seed(image_shape, points, side, shoulder_span):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    shoulder_key = f"{side}_shoulder"
    elbow_key = f"{side}_elbow"
    cuff_key = f"{side}_cuff"
    upper_width = max(14, int(shoulder_span * 0.18))
    lower_width = max(10, int(upper_width * 0.72))
    elbow_radius = max(8, int(shoulder_span * 0.06))
    cuff_radius = max(7, int(lower_width * 0.48))

    shoulder = tuple(np.round(points[shoulder_key]).astype(np.int32))
    elbow = tuple(np.round(points[elbow_key]).astype(np.int32))
    cuff = tuple(np.round(points[cuff_key]).astype(np.int32))

    cv2.line(mask, shoulder, elbow, 255, thickness=upper_width, lineType=cv2.LINE_AA)
    cv2.line(mask, elbow, cuff, 255, thickness=lower_width, lineType=cv2.LINE_AA)
    cv2.circle(mask, shoulder, upper_width // 2, 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(mask, elbow, elbow_radius, 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(mask, cuff, cuff_radius, 255, -1, lineType=cv2.LINE_AA)
    return mask


def keep_components_touching_seed(candidate_mask, seed_mask):
    candidate_binary = (candidate_mask > 0).astype(np.uint8)
    if not np.any(candidate_binary) or not np.any(seed_mask > 0):
        return np.zeros_like(candidate_mask)

    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(candidate_binary, connectivity=8)
    keep_labels = np.unique(labels[seed_mask > 0])
    kept = np.zeros_like(candidate_mask)

    for label_index in keep_labels:
        if label_index == 0:
            continue
        kept[labels == label_index] = 255

    return kept


def build_side_sleeve_component(user_mask, torso_block, points, side, face_cutoff, shoulder_span, torso_height):
    height, width = user_mask.shape[:2]
    seed = build_single_arm_seed(user_mask.shape, points, side, shoulder_span)
    seed = cv2.bitwise_and(seed, user_mask)

    shoulder = points[f"{side}_shoulder"]
    elbow = points[f"{side}_elbow"]
    cuff = points[f"{side}_cuff"]
    chest = points[f"{side}_chest"]
    hem = points[f"{side}_hem"]

    candidate = user_mask.copy()
    hem_limit = int(min(height - 1, max(cuff[1], hem[1]) + torso_height * 0.03))
    candidate[:max(0, face_cutoff), :] = 0
    candidate[hem_limit + 1:, :] = 0

    arm_corridor = np.zeros_like(candidate)
    corridor_points = np.array(
        [
            shoulder,
            elbow,
            cuff,
            cuff * 0.55 + chest * 0.45,
            chest,
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(arm_corridor, [corridor_points], 255, lineType=cv2.LINE_AA)
    arm_corridor = cv2.dilate(
        arm_corridor,
        np.ones((max(7, int(shoulder_span * 0.10)), max(7, int(shoulder_span * 0.10))), dtype=np.uint8),
        iterations=1,
    )

    torso_cut = cv2.erode(torso_block, np.ones((9, 9), dtype=np.uint8), iterations=1)
    candidate = cv2.bitwise_and(candidate, arm_corridor)
    candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(torso_cut))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8), iterations=1)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)

    sleeve_band = cv2.dilate(seed, np.ones((11, 11), dtype=np.uint8), iterations=1)
    candidate = keep_components_touching_seed(candidate, sleeve_band)

    if not np.any(candidate > 0):
        candidate = seed.copy()

    component = cv2.bitwise_or(candidate, seed)
    component = cv2.bitwise_and(component, user_mask)
    component = cv2.morphologyEx(component, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8), iterations=1)
    component = fill_small_holes(component, 1600)
    return component


def build_user_sleeve_silhouette(user_mask, points, face_cutoff, shoulder_span, torso_height):
    height = user_mask.shape[0]
    torso_core = (build_torso_core_mask(user_mask.shape, points, face_cutoff) > 0.16).astype(np.uint8) * 255
    torso_block = cv2.dilate(torso_core, np.ones((15, 15), dtype=np.uint8), iterations=1)
    left_component = build_side_sleeve_component(
        user_mask,
        torso_block,
        points,
        "left",
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    right_component = build_side_sleeve_component(
        user_mask,
        torso_block,
        points,
        "right",
        face_cutoff,
        shoulder_span,
        torso_height,
    )

    silhouette = cv2.bitwise_or(left_component, right_component)
    silhouette = cv2.bitwise_and(silhouette, user_mask)
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8), iterations=1)
    silhouette = fill_small_holes(silhouette, 1600)
    return silhouette


def build_shirt_region_mask(user_mask, points, face_cutoff, shoulder_span, torso_height):
    height, width = user_mask.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    torso_polygon = np.array(
        [
            points["right_shoulder"],
            points["right_chest"],
            points["right_mid"],
            points["right_waist"],
            points["right_hem"],
            points["left_hem"],
            points["left_waist"],
            points["left_mid"],
            points["left_chest"],
            points["left_shoulder"],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [torso_polygon], 255)

    collar_mask = build_collar_region_mask(user_mask, points, face_cutoff, shoulder_span, torso_height)
    mask = cv2.bitwise_or(mask, collar_mask)
    sleeve_mask = build_user_sleeve_silhouette(user_mask, points, face_cutoff, shoulder_span, torso_height)
    mask = cv2.bitwise_or(mask, sleeve_mask)

    hem_limit = int(min(height - 1, max(points["left_hem"][1], points["right_hem"][1]) + torso_height * 0.05))
    mask[:max(0, face_cutoff), :] = 0
    mask[hem_limit + 1:, :] = 0

    confined_body = cv2.erode(user_mask, np.ones((5, 5), dtype=np.uint8), iterations=1)
    mask = cv2.bitwise_and(mask, confined_body)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), dtype=np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8), iterations=1)
    return mask


def build_sleeve_region_mask(user_mask, points, face_cutoff, shoulder_span, torso_height):
    height, width = user_mask.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    upper_width = max(14, int(shoulder_span * 0.18))
    lower_width = max(10, int(upper_width * 0.72))
    elbow_radius = max(8, int(shoulder_span * 0.06))
    cuff_radius = max(7, int(lower_width * 0.48))

    for shoulder_key, elbow_key, cuff_key in (
        ("left_shoulder", "left_elbow", "left_cuff"),
        ("right_shoulder", "right_elbow", "right_cuff"),
    ):
        shoulder = tuple(np.round(points[shoulder_key]).astype(np.int32))
        elbow = tuple(np.round(points[elbow_key]).astype(np.int32))
        cuff = tuple(np.round(points[cuff_key]).astype(np.int32))
        cv2.line(mask, shoulder, elbow, 255, thickness=upper_width, lineType=cv2.LINE_AA)
        cv2.line(mask, elbow, cuff, 255, thickness=lower_width, lineType=cv2.LINE_AA)
        cv2.circle(mask, shoulder, upper_width // 2, 255, -1, lineType=cv2.LINE_AA)
        cv2.circle(mask, elbow, elbow_radius, 255, -1, lineType=cv2.LINE_AA)
        cv2.circle(mask, cuff, cuff_radius, 255, -1, lineType=cv2.LINE_AA)

    mask[:max(0, face_cutoff), :] = 0
    mask = cv2.bitwise_and(mask, user_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    mask = fill_small_holes(mask, 1400)
    return mask


def augment_region_shoulders(region_mask, user_mask, points, face_cutoff, torso_height):
    augmented = region_mask.copy()
    chest_limit = int(
        min(
            user_mask.shape[0] - 1,
            max(points["left_chest"][1], points["right_chest"][1]) + torso_height * 0.04,
        )
    )

    shoulder_band = user_mask.copy()
    shoulder_band[:max(0, face_cutoff), :] = 0
    shoulder_band[chest_limit + 1:, :] = 0
    shoulder_band = cv2.morphologyEx(
        shoulder_band,
        cv2.MORPH_CLOSE,
        np.ones((11, 11), dtype=np.uint8),
        iterations=1,
    )
    shoulder_band = cv2.morphologyEx(
        shoulder_band,
        cv2.MORPH_OPEN,
        np.ones((5, 5), dtype=np.uint8),
        iterations=1,
    )

    augmented = cv2.bitwise_or(augmented, shoulder_band)
    augmented = cv2.morphologyEx(
        augmented,
        cv2.MORPH_CLOSE,
        np.ones((9, 9), dtype=np.uint8),
        iterations=1,
    )
    augmented = cv2.bitwise_and(augmented, user_mask)
    augmented = cv2.morphologyEx(
        augmented,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    return augmented


def augment_region_collar(region_mask, user_mask, points, face_cutoff, shoulder_span, torso_height):
    augmented = cv2.bitwise_or(
        region_mask,
        build_collar_region_mask(user_mask, points, face_cutoff, shoulder_span, torso_height),
    )
    augmented = cv2.bitwise_and(augmented, user_mask)
    augmented = cv2.morphologyEx(
        augmented,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), dtype=np.uint8),
        iterations=1,
    )
    return augmented


def augment_region_sleeves(region_mask, user_mask, points, face_cutoff, shoulder_span, torso_height):
    augmented = cv2.bitwise_or(
        region_mask,
        build_user_sleeve_silhouette(user_mask, points, face_cutoff, shoulder_span, torso_height),
    )
    augmented = cv2.bitwise_and(augmented, user_mask)
    augmented = cv2.morphologyEx(
        augmented,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), dtype=np.uint8),
        iterations=1,
    )
    return augmented


def repair_external_shirt_region(region_mask, user_mask, points, face_cutoff, shoulder_span, torso_height):
    repaired = fill_small_holes(refine_binary_mask(region_mask), 2200)
    sleeve_silhouette = build_user_sleeve_silhouette(
        user_mask,
        points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    repaired = augment_region_shoulders(
        repaired,
        user_mask,
        points,
        face_cutoff,
        torso_height,
    )
    repaired = augment_region_collar(
        repaired,
        user_mask,
        points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    sleeve_band = cv2.dilate(sleeve_silhouette, np.ones((5, 5), dtype=np.uint8), iterations=1)
    repaired = cv2.bitwise_and(repaired, cv2.bitwise_not(sleeve_band))
    repaired = cv2.bitwise_or(repaired, sleeve_silhouette)
    repaired = cv2.bitwise_and(repaired, user_mask)
    repaired = cv2.morphologyEx(
        repaired,
        cv2.MORPH_CLOSE,
        np.ones((9, 9), dtype=np.uint8),
        iterations=1,
    )
    repaired = fill_small_holes(repaired, 2200)
    return repaired


def warp_rgba_from_masks_rows(source_rgba, source_mask, target_mask):
    source_mask = (source_mask > 0).astype(np.uint8) * 255
    target_mask = (target_mask > 0).astype(np.uint8) * 255
    target_non_zero = cv2.findNonZero(target_mask)
    if target_non_zero is None:
        return np.zeros((target_mask.shape[0], target_mask.shape[1], 4), dtype=np.float32)

    source_non_zero = cv2.findNonZero(source_mask)
    if source_non_zero is None:
        raise ValueError("Source shirt mask is empty")

    _, src_top, _, src_height = cv2.boundingRect(source_non_zero)
    _, dst_top, _, dst_height = cv2.boundingRect(target_non_zero)
    src_bottom = src_top + src_height - 1
    dst_bottom = dst_top + dst_height - 1

    output_height, output_width = target_mask.shape[:2]
    map_x = np.full((output_height, output_width), -1, dtype=np.float32)
    map_y = np.full((output_height, output_width), -1, dtype=np.float32)
    search_radius = max(6, source_rgba.shape[0] // 40)

    for y in range(dst_top, dst_bottom + 1):
        target_runs = row_runs(target_mask[y])
        if not target_runs:
            continue

        total_target_width = sum(run_end - run_start + 1 for run_start, run_end in target_runs)
        if total_target_width <= 0:
            continue

        t = (y - dst_top) / max(dst_bottom - dst_top, 1)
        src_y = src_top + t * (src_bottom - src_top)
        src_left, src_right, src_y = nearest_row_bounds(source_mask, src_y, search_radius)

        if src_right <= src_left:
            continue

        src_span = max(src_right - src_left, 1.0)
        target_span = max(total_target_width - 1, 1)
        consumed = 0

        for dst_left, dst_right in target_runs:
            run_width = dst_right - dst_left + 1
            if run_width <= 0:
                continue

            start_ratio = consumed / target_span
            end_ratio = (consumed + run_width - 1) / target_span
            run_src_left = src_left + start_ratio * src_span
            run_src_right = src_left + end_ratio * src_span

            map_x[y, dst_left:dst_right + 1] = np.linspace(
                run_src_left,
                run_src_right,
                run_width,
                dtype=np.float32,
            )
            map_y[y, dst_left:dst_right + 1] = src_y
            consumed += run_width

    return cv2.remap(
        source_rgba.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def warp_shirt_to_region_rows(source_rgba, region_mask):
    source_mask = (source_rgba[:, :, 3] > 12).astype(np.uint8) * 255
    return warp_rgba_from_masks_rows(source_rgba, source_mask, region_mask)


def build_source_side_sleeve_mask(source_rgba, source_points, side):
    shoulder_span = max(
        1.0,
        float(np.linalg.norm(source_points["right_shoulder"] - source_points["left_shoulder"])),
    )
    alpha_mask = (source_rgba[:, :, 3] > 12).astype(np.uint8) * 255
    sleeve_mask = build_single_arm_seed(source_rgba.shape, source_points, side, shoulder_span)
    sleeve_polygon = np.array(
        [
            source_points[f"{side}_shoulder"],
            source_points[f"{side}_chest"],
            source_points[f"{side}_mid"],
            source_points[f"{side}_cuff"],
            source_points[f"{side}_elbow"],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(sleeve_mask, [sleeve_polygon], 255, lineType=cv2.LINE_AA)
    sleeve_mask = cv2.bitwise_and(sleeve_mask, alpha_mask)
    sleeve_mask = cv2.morphologyEx(sleeve_mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8), iterations=1)
    sleeve_mask = cv2.morphologyEx(sleeve_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return sleeve_mask


def fit_points_to_region(points, region_mask, shoulder_span, torso_height, image_width, image_height):
    adjusted = {name: point.copy() for name, point in points.items()}
    center_x = float((points["left_waist"][0] + points["right_waist"][0]) * 0.5)
    band = max(3, int(torso_height * 0.03))

    shoulder_span_mask = centered_mask_span(region_mask, adjusted["left_shoulder"][1] + torso_height * 0.02, center_x, band)
    chest_span_mask = centered_mask_span(region_mask, adjusted["left_chest"][1], center_x, band)
    mid_span_mask = centered_mask_span(region_mask, adjusted["left_mid"][1], center_x, band)
    waist_span_mask = centered_mask_span(region_mask, adjusted["left_waist"][1], center_x, band)
    hem_span_mask = centered_mask_span(region_mask, max(adjusted["left_hem"][1], adjusted["right_hem"][1]), center_x, band)
    left_cuff_span_mask = anchored_mask_span(region_mask, adjusted["left_cuff"][1], adjusted["left_cuff"][0], band)
    right_cuff_span_mask = anchored_mask_span(region_mask, adjusted["right_cuff"][1], adjusted["right_cuff"][0], band)
    shoulder_top_min = adjusted["collar"][1] - torso_height * 0.02
    shoulder_top_max = min(adjusted["left_chest"][1], adjusted["right_chest"][1])
    shoulder_x_band = max(10, int(shoulder_span * 0.22))
    left_shoulder_top = top_mask_point(
        region_mask,
        adjusted["left_shoulder"][0],
        shoulder_top_min,
        shoulder_top_max,
        shoulder_x_band,
        "left",
    )
    right_shoulder_top = top_mask_point(
        region_mask,
        adjusted["right_shoulder"][0],
        shoulder_top_min,
        shoulder_top_max,
        shoulder_x_band,
        "right",
    )

    if span_width(shoulder_span_mask) > shoulder_span * 0.50:
        adjusted["left_shoulder"] = blend_point(
            adjusted["left_shoulder"],
            np.array([shoulder_span_mask[0] + shoulder_span * 0.01, adjusted["left_shoulder"][1] - torso_height * 0.01], dtype=np.float32),
            0.82,
        )
        adjusted["right_shoulder"] = blend_point(
            adjusted["right_shoulder"],
            np.array([shoulder_span_mask[1] - shoulder_span * 0.01, adjusted["right_shoulder"][1] - torso_height * 0.01], dtype=np.float32),
            0.82,
        )

    if left_shoulder_top is not None:
        adjusted["left_shoulder"] = blend_point(
            adjusted["left_shoulder"],
            np.array(
                [
                    left_shoulder_top[0] + shoulder_span * 0.018,
                    left_shoulder_top[1] + torso_height * 0.018,
                ],
                dtype=np.float32,
            ),
            0.92,
        )

    if right_shoulder_top is not None:
        adjusted["right_shoulder"] = blend_point(
            adjusted["right_shoulder"],
            np.array(
                [
                    right_shoulder_top[0] - shoulder_span * 0.018,
                    right_shoulder_top[1] + torso_height * 0.018,
                ],
                dtype=np.float32,
            ),
            0.92,
        )

    if span_width(chest_span_mask) > shoulder_span * 0.40:
        adjusted["left_chest"] = blend_point(
            adjusted["left_chest"],
            np.array([chest_span_mask[0] + shoulder_span * 0.035, adjusted["left_chest"][1]], dtype=np.float32),
            0.86,
        )
        adjusted["right_chest"] = blend_point(
            adjusted["right_chest"],
            np.array([chest_span_mask[1] - shoulder_span * 0.035, adjusted["right_chest"][1]], dtype=np.float32),
            0.86,
        )
        adjusted["chest_center"] = blend_point(
            adjusted["chest_center"],
            np.array([(chest_span_mask[0] + chest_span_mask[1]) * 0.5, adjusted["chest_center"][1]], dtype=np.float32),
            0.84,
        )

    if span_width(mid_span_mask) > shoulder_span * 0.32:
        adjusted["left_mid"] = blend_point(
            adjusted["left_mid"],
            np.array([mid_span_mask[0] + shoulder_span * 0.05, adjusted["left_mid"][1]], dtype=np.float32),
            0.88,
        )
        adjusted["right_mid"] = blend_point(
            adjusted["right_mid"],
            np.array([mid_span_mask[1] - shoulder_span * 0.05, adjusted["right_mid"][1]], dtype=np.float32),
            0.88,
        )

    if span_width(waist_span_mask) > shoulder_span * 0.26:
        adjusted["left_waist"] = blend_point(
            adjusted["left_waist"],
            np.array([waist_span_mask[0] + shoulder_span * 0.05, adjusted["left_waist"][1]], dtype=np.float32),
            0.88,
        )
        adjusted["right_waist"] = blend_point(
            adjusted["right_waist"],
            np.array([waist_span_mask[1] - shoulder_span * 0.05, adjusted["right_waist"][1]], dtype=np.float32),
            0.88,
        )

    if span_width(hem_span_mask) > shoulder_span * 0.24:
        hem_y = min(image_height - 1.0, max(adjusted["left_hem"][1], adjusted["right_hem"][1]) + torso_height * 0.02)
        adjusted["left_hem"] = blend_point(
            adjusted["left_hem"],
            np.array([hem_span_mask[0] + shoulder_span * 0.07, hem_y], dtype=np.float32),
            0.90,
        )
        adjusted["right_hem"] = blend_point(
            adjusted["right_hem"],
            np.array([hem_span_mask[1] - shoulder_span * 0.07, hem_y], dtype=np.float32),
            0.90,
        )
        adjusted["lower_center"] = blend_point(
            adjusted["lower_center"],
            np.array([(hem_span_mask[0] + hem_span_mask[1]) * 0.5, hem_y - torso_height * 0.05], dtype=np.float32),
            0.86,
        )

    if span_width(left_cuff_span_mask) > shoulder_span * 0.08:
        adjusted["left_cuff"] = blend_point(
            adjusted["left_cuff"],
            np.array([left_cuff_span_mask[0] + shoulder_span * 0.04, adjusted["left_cuff"][1]], dtype=np.float32),
            0.84,
        )

    if span_width(right_cuff_span_mask) > shoulder_span * 0.08:
        adjusted["right_cuff"] = blend_point(
            adjusted["right_cuff"],
            np.array([right_cuff_span_mask[1] - shoulder_span * 0.04, adjusted["right_cuff"][1]], dtype=np.float32),
            0.84,
        )

    adjusted["collar"] = blend_point(
        adjusted["collar"],
        np.array([adjusted["collar"][0], adjusted["collar"][1] - torso_height * 0.01], dtype=np.float32),
        0.75,
    )

    yoke_top_min = adjusted["collar"][1] - torso_height * 0.02
    yoke_top_max = min(adjusted["left_chest"][1], adjusted["right_chest"][1])
    yoke_x_band = max(10, int(shoulder_span * 0.18))
    left_yoke_top = top_mask_point(
        region_mask,
        adjusted["collar"][0] * 0.34 + adjusted["left_shoulder"][0] * 0.66,
        yoke_top_min,
        yoke_top_max,
        yoke_x_band,
        "left",
    )
    right_yoke_top = top_mask_point(
        region_mask,
        adjusted["collar"][0] * 0.34 + adjusted["right_shoulder"][0] * 0.66,
        yoke_top_min,
        yoke_top_max,
        yoke_x_band,
        "right",
    )

    adjusted["left_yoke"] = adjusted["collar"] * 0.38 + adjusted["left_shoulder"] * 0.62 + np.array([shoulder_span * 0.012, torso_height * 0.018], dtype=np.float32)
    adjusted["right_yoke"] = adjusted["collar"] * 0.38 + adjusted["right_shoulder"] * 0.62 + np.array([-shoulder_span * 0.012, torso_height * 0.018], dtype=np.float32)

    if left_yoke_top is not None:
        adjusted["left_yoke"] = blend_point(
            adjusted["left_yoke"],
            np.array(
                [
                    left_yoke_top[0] + shoulder_span * 0.012,
                    left_yoke_top[1] + torso_height * 0.020,
                ],
                dtype=np.float32,
            ),
            0.84,
        )

    if right_yoke_top is not None:
        adjusted["right_yoke"] = blend_point(
            adjusted["right_yoke"],
            np.array(
                [
                    right_yoke_top[0] - shoulder_span * 0.012,
                    right_yoke_top[1] + torso_height * 0.020,
                ],
                dtype=np.float32,
            ),
            0.84,
        )

    return clip_points(adjusted, image_width, image_height)


def build_neck_hole(image_shape, neck, shoulder_span, torso_height):
    height, width = image_shape[:2]
    hole = np.ones((height, width), dtype=np.float32)
    axes = (
        max(15, int(shoulder_span * 0.140)),
        max(13, int(torso_height * 0.090)),
    )
    center = (int(neck[0]), int(neck[1] + torso_height * 0.014))
    cv2.ellipse(hole, center, axes, 0, 0, 360, 0.0, -1)
    return smooth_mask(hole, 17)


def fade_above_cutoff(alpha, face_cutoff):
    height = alpha.shape[0]
    fade = np.ones_like(alpha, dtype=np.float32)
    cutoff = max(0, int(face_cutoff))
    fade[:cutoff, :] = 0.0

    fade_depth = 16
    fade_end = min(height, cutoff + fade_depth)
    if fade_end > cutoff:
        ramp = np.linspace(0.0, 1.0, fade_end - cutoff, dtype=np.float32)
        fade[cutoff:fade_end, :] = ramp[:, None]

    return alpha * fade


def transfer_user_texture(user_bgr, shirt_bgr, alpha):
    garment_pixels = alpha > 0.08
    if not np.any(garment_pixels):
        return shirt_bgr

    user_lab = cv2.cvtColor(user_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    shirt_lab = cv2.cvtColor(shirt_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    user_l = user_lab[:, :, 0]
    shirt_l = shirt_lab[:, :, 0]

    user_soft = cv2.GaussianBlur(user_l, (0, 0), sigmaX=13, sigmaY=13)
    detail = np.clip(user_l - user_soft, -16.0, 16.0)
    tone_shift = np.median(user_l[garment_pixels]) - np.median(shirt_l[garment_pixels])

    shading = user_soft / max(float(np.median(user_soft[garment_pixels])), 1.0)
    shading = np.clip(shading, 0.86, 1.12)

    new_l = shirt_l * (0.72 + 0.28 * shading) + tone_shift * 0.22 + detail * 0.32
    shirt_lab[:, :, 0] = np.where(garment_pixels, np.clip(new_l, 0, 255), shirt_l)
    return cv2.cvtColor(shirt_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


with open(KEYPOINT_FILE, "r", encoding="utf-8") as handle:
    keypoints = json.load(handle)

user = read_image(USER_IMAGE, cv2.IMREAD_COLOR, "User image")
shirt_rgba = read_image(SHIRT_CLEAN, cv2.IMREAD_UNCHANGED, "Clean garment image")
user_mask = cv2.imread(USER_MASK, cv2.IMREAD_GRAYSCALE)

if shirt_rgba.shape[2] != 4:
    raise ValueError("Clean garment image must include an alpha channel")

shirt_rgba = crop_to_alpha(shirt_rgba)
shirt_rgba[:, :, :3][shirt_rgba[:, :, 3] < 8] = 0
image_height, image_width = user.shape[:2]

if user_mask is None:
    user_mask = np.ones((image_height, image_width), dtype=np.uint8) * 255
elif user_mask.shape[:2] != (image_height, image_width):
    user_mask = cv2.resize(user_mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)

user_mask = fill_small_holes(refine_binary_mask(user_mask), 2200)
external_shirt_region = load_optional_mask(DEBUG_FINAL_MASK, image_width, image_height)

initial_points, shoulder_span, torso_height, nose, neck = build_destination_points(
    keypoints,
    user_mask,
    image_width,
    image_height,
)

face_cutoff = int(nose[1] + (neck[1] - nose[1]) * 0.60)
if external_shirt_region is not None:
    external_shirt_region = repair_external_shirt_region(
        external_shirt_region,
        user_mask,
        initial_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    cv2.imwrite(DEBUG_FINAL_MASK, external_shirt_region)

if external_shirt_region is not None:
    row_warp_region_binary = external_shirt_region.copy()
    row_warp_region_binary = augment_region_shoulders(
        row_warp_region_binary,
        user_mask,
        initial_points,
        face_cutoff,
        torso_height,
    )
    row_warp_region_binary = augment_region_collar(
        row_warp_region_binary,
        user_mask,
        initial_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = build_shirt_region_mask(
        user_mask,
        initial_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = augment_region_shoulders(
        fit_region_binary,
        user_mask,
        initial_points,
        face_cutoff,
        torso_height,
    )
    fit_region_binary = augment_region_collar(
        fit_region_binary,
        user_mask,
        initial_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = augment_region_sleeves(
        fit_region_binary,
        user_mask,
        initial_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    shirt_region_binary = augment_region_sleeves(
        row_warp_region_binary,
        user_mask,
        initial_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
else:
    shirt_region_binary = build_shirt_region_mask(
        user_mask,
        initial_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = shirt_region_binary.copy()
    row_warp_region_binary = shirt_region_binary.copy()

destination_points, shoulder_span, torso_height, nose, neck = build_destination_points(
    keypoints,
    fit_region_binary,
    image_width,
    image_height,
)

if external_shirt_region is None:
    shirt_region_binary = build_shirt_region_mask(
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = shirt_region_binary.copy()
    row_warp_region_binary = shirt_region_binary.copy()
else:
    row_warp_region_binary = external_shirt_region.copy()
    row_warp_region_binary = augment_region_shoulders(
        row_warp_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        torso_height,
    )
    row_warp_region_binary = augment_region_collar(
        row_warp_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = build_shirt_region_mask(
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = augment_region_shoulders(
        fit_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        torso_height,
    )
    fit_region_binary = augment_region_collar(
        fit_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = augment_region_sleeves(
        fit_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    shirt_region_binary = augment_region_sleeves(
        row_warp_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )

destination_points = fit_points_to_region(
    destination_points,
    fit_region_binary,
    shoulder_span,
    torso_height,
    image_width,
    image_height,
)

if external_shirt_region is None:
    shirt_region_binary = build_shirt_region_mask(
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    shirt_region_binary = cv2.dilate(shirt_region_binary, np.ones((7, 7), dtype=np.uint8), iterations=1)
    fit_region_binary = shirt_region_binary.copy()
    row_warp_region_binary = shirt_region_binary.copy()
else:
    row_warp_region_binary = external_shirt_region.copy()
    row_warp_region_binary = augment_region_shoulders(
        row_warp_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        torso_height,
    )
    row_warp_region_binary = augment_region_collar(
        row_warp_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = build_shirt_region_mask(
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = augment_region_shoulders(
        fit_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        torso_height,
    )
    fit_region_binary = augment_region_collar(
        fit_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    fit_region_binary = augment_region_sleeves(
        fit_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    shirt_region_binary = augment_region_sleeves(
        row_warp_region_binary,
        user_mask,
        destination_points,
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    row_warp_region_binary = cv2.dilate(row_warp_region_binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
    shirt_region_binary = cv2.dilate(shirt_region_binary, np.ones((3, 3), dtype=np.uint8), iterations=1)

shirt_region_mask = smooth_mask(shirt_region_binary.astype(np.float32) / 255.0, 17)
sleeve_region_binary = build_user_sleeve_silhouette(
    user_mask,
    destination_points,
    face_cutoff,
    shoulder_span,
    torso_height,
)
sleeve_region_binary = cv2.bitwise_and(sleeve_region_binary, shirt_region_binary)
sleeve_region_binary = cv2.dilate(sleeve_region_binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
sleeve_region_mask = smooth_mask(sleeve_region_binary.astype(np.float32) / 255.0, 11)
collar_region_binary = build_collar_region_mask(
    user_mask,
    destination_points,
    face_cutoff,
    shoulder_span,
    torso_height,
)
collar_region_binary = cv2.bitwise_and(collar_region_binary, shirt_region_binary)
collar_region_mask = smooth_mask(collar_region_binary.astype(np.float32) / 255.0, 11)

cv2.imwrite(DEBUG_REPAIRED_TORSO_MASK, row_warp_region_binary)
cv2.imwrite(DEBUG_REPAIRED_SHIRT_MASK, shirt_region_binary)

use_region_row_warp = external_shirt_region is not None

triangles = [
    ("collar", "left_shoulder", "left_chest"),
    ("collar", "left_chest", "chest_center"),
    ("collar", "chest_center", "right_chest"),
    ("collar", "right_chest", "right_shoulder"),
    ("left_shoulder", "left_elbow", "left_chest"),
    ("right_shoulder", "right_elbow", "right_chest"),
    ("left_elbow", "left_chest", "left_mid"),
    ("right_elbow", "right_chest", "right_mid"),
    ("left_chest", "left_elbow", "left_cuff"),
    ("right_chest", "right_elbow", "right_cuff"),
    ("left_chest", "left_mid", "chest_center"),
    ("right_chest", "chest_center", "right_mid"),
    ("left_mid", "left_waist", "lower_center"),
    ("right_mid", "lower_center", "right_waist"),
    ("chest_center", "left_mid", "lower_center"),
    ("chest_center", "lower_center", "right_mid"),
    ("left_waist", "left_hem", "lower_center"),
    ("right_waist", "lower_center", "right_hem"),
    ("left_hem", "lower_center", "right_hem"),
]
sleeve_triangles = [
    ("left_shoulder", "left_elbow", "left_chest"),
    ("left_chest", "left_elbow", "left_cuff"),
    ("right_shoulder", "right_elbow", "right_chest"),
    ("right_chest", "right_elbow", "right_cuff"),
]
collar_triangles = [
    ("collar", "left_shoulder", "left_chest"),
    ("collar", "left_chest", "chest_center"),
    ("collar", "chest_center", "right_chest"),
    ("collar", "right_chest", "right_shoulder"),
]

if use_region_row_warp:
    source_points = build_source_points(shirt_rgba)
    warped_rgba = warp_shirt_to_region_rows(shirt_rgba, row_warp_region_binary)
    shirt_rgba_premultiplied = premultiply_rgba(shirt_rgba)
    collar_rgba = warp_mesh(
        shirt_rgba_premultiplied,
        source_points,
        destination_points,
        collar_triangles,
        user.shape,
    )
    collar_rgba = unpremultiply_rgba(collar_rgba)
    torso_block_binary = cv2.dilate(
        (build_torso_core_mask(user.shape, destination_points, face_cutoff) > 0.16).astype(np.uint8) * 255,
        np.ones((15, 15), dtype=np.uint8),
        iterations=1,
    )
    left_target_sleeve = build_side_sleeve_component(
        user_mask,
        torso_block_binary,
        destination_points,
        "left",
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    right_target_sleeve = build_side_sleeve_component(
        user_mask,
        torso_block_binary,
        destination_points,
        "right",
        face_cutoff,
        shoulder_span,
        torso_height,
    )
    left_source_sleeve = build_source_side_sleeve_mask(shirt_rgba, source_points, "left")
    right_source_sleeve = build_source_side_sleeve_mask(shirt_rgba, source_points, "right")
    left_sleeve_rgba = warp_rgba_from_masks_rows(shirt_rgba, left_source_sleeve, left_target_sleeve)
    right_sleeve_rgba = warp_rgba_from_masks_rows(shirt_rgba, right_source_sleeve, right_target_sleeve)
    left_target_mask = smooth_mask(left_target_sleeve.astype(np.float32) / 255.0, 11)
    right_target_mask = smooth_mask(right_target_sleeve.astype(np.float32) / 255.0, 11)
    warped_rgba = blend_rgba_layers(warped_rgba, collar_rgba, collar_region_mask, strength=0.78)
    warped_rgba = blend_rgba_layers(warped_rgba, left_sleeve_rgba, left_target_mask, strength=1.35)
    warped_rgba = blend_rgba_layers(warped_rgba, right_sleeve_rgba, right_target_mask, strength=1.35)
else:
    source_points = build_source_points(shirt_rgba)
    shirt_rgba_premultiplied = premultiply_rgba(shirt_rgba)
    warped_rgba = warp_mesh(shirt_rgba_premultiplied, source_points, destination_points, triangles, user.shape)
    warped_rgba = unpremultiply_rgba(warped_rgba)

shirt_bgr = np.clip(warped_rgba[:, :, :3], 0, 255).astype(np.uint8)
shirt_alpha = np.clip(warped_rgba[:, :, 3] / 255.0, 0.0, 1.0)
shirt_alpha = np.clip((shirt_alpha - 0.05) / 0.95, 0.0, 1.0)
shirt_alpha = np.power(shirt_alpha, 0.96)
shirt_alpha = smooth_mask(shirt_alpha, 7)
fabric_presence = smooth_mask((warped_rgba[:, :, 3] > 18).astype(np.float32), 7)

body_mask = cv2.dilate(user_mask, np.ones((9, 9), dtype=np.uint8), iterations=1)
body_mask = smooth_mask(body_mask.astype(np.float32) / 255.0, 19)
mesh_mask = build_placement_mask(user.shape, destination_points, triangles, face_cutoff)
torso_core_mask = build_torso_core_mask(user.shape, destination_points, face_cutoff)
neck_hole = build_neck_hole(user.shape, neck, shoulder_span, torso_height)

if external_shirt_region is not None:
    placement_mask = shirt_region_mask
    torso_core_mask = np.maximum(torso_core_mask, shirt_region_mask * 0.96)
else:
    placement_mask = np.maximum(
        np.minimum(mesh_mask, np.clip(fabric_presence * 1.25, 0.0, 1.0)),
        np.minimum(torso_core_mask, np.clip(fabric_presence * 1.10, 0.0, 1.0)),
    )
    placement_mask = np.minimum(placement_mask, shirt_region_mask)

final_alpha = shirt_alpha * body_mask * placement_mask
final_alpha = fade_above_cutoff(final_alpha, face_cutoff)
final_alpha *= neck_hole
reinforced_core = np.minimum(
    np.maximum(shirt_alpha, fabric_presence * 0.88),
    np.minimum(torso_core_mask, shirt_region_mask),
)
sleeve_reinforcement = np.minimum(
    np.maximum(shirt_alpha, fabric_presence * 0.84),
    sleeve_region_mask,
)
collar_reinforcement = np.minimum(
    np.maximum(shirt_alpha, fabric_presence * 0.90),
    collar_region_mask,
)
final_alpha = np.maximum(final_alpha, reinforced_core * body_mask * neck_hole * 0.94)
final_alpha = np.maximum(final_alpha, sleeve_reinforcement * body_mask * 0.98)
final_alpha = np.maximum(final_alpha, collar_reinforcement * body_mask * np.maximum(neck_hole, 0.72) * 0.98)
final_alpha = np.clip(final_alpha, 0.0, 1.0)

shirt_bgr = transfer_user_texture(user, shirt_bgr, final_alpha)

user_base = user.astype(np.float32)
background_color = estimate_background_color(user)
background_fill = np.zeros_like(user_base) + background_color.reshape(1, 1, 3)
cleanup_mask = np.maximum(final_alpha * 0.92, reinforced_core * 0.84)
cleanup_mask = np.maximum(cleanup_mask, sleeve_reinforcement * 0.92)
cleanup_mask = np.maximum(cleanup_mask, collar_reinforcement * 0.90)
cleanup = np.clip((cleanup_mask * body_mask * neck_hole), 0.0, 0.96)[..., None]
user_base = user_base * (1.0 - cleanup) + background_fill * cleanup

alpha_3 = cv2.merge([final_alpha, final_alpha, final_alpha])
result = shirt_bgr.astype(np.float32) * alpha_3 + user_base * (1.0 - alpha_3)

hsv_user = cv2.cvtColor(user, cv2.COLOR_BGR2HSV)
skin_mask = cv2.inRange(hsv_user, (0, 15, 50), (30, 180, 255))
skin_soft = smooth_mask(skin_mask.astype(np.float32) / 255.0, 17)
skin_recovery = np.clip(skin_soft * final_alpha * (1.0 - sleeve_region_mask * 0.80) * 0.45, 0.0, 0.35)
skin_recovery_3 = cv2.merge([skin_recovery, skin_recovery, skin_recovery])
result = result * (1.0 - skin_recovery_3) + user.astype(np.float32) * skin_recovery_3

result = np.clip(result, 0, 255).astype(np.uint8)

cv2.imwrite(OUTPUT_IMAGE, result)
print(f"Mesh garment overlay saved to {OUTPUT_IMAGE}")
