#!/usr/bin/env python3

from __future__ import annotations

import argparse
import io
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import warnings

import numpy as np
from PIL import Image, ImageDraw

try:
    from transformers import pipeline
    from transformers import SamModel, SamProcessor
except Exception:
    pipeline = None
    SamModel = None
    SamProcessor = None

try:
    import torch
except Exception:
    torch = None


@dataclass
class Box:
    left: int
    top: int
    right: int
    bottom: int
    score: float

    @property
    def width(self) -> int:
        return self.right - self.left + 1

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1

    @property
    def area(self) -> int:
        return self.width * self.height

    def expanded(self, pad: int, max_width: int, max_height: int) -> "Box":
        return Box(
            left=max(0, self.left - pad),
            top=max(0, self.top - pad),
            right=min(max_width - 1, self.right + pad),
            bottom=min(max_height - 1, self.bottom + pad),
            score=self.score,
        )


MODEL_ID = "IDEA-Research/grounding-dino-tiny"
WINDOW_LABELS = ["window pane", "glass window", "floor-to-ceiling window", "window"]
_MODEL_PIPELINE = None
_MODEL_LOAD_ERROR: str | None = None
SCENE_MODELS = {
    "segformer-b0": "nvidia/segformer-b0-finetuned-ade-512-512",
    "segformer-b5": "nvidia/segformer-b5-finetuned-ade-640-640",
    "oneformer": "shi-labs/oneformer_ade20k_swin_tiny",
}
WINDOW_SEGMENT_LABELS = {"window", "window ", "windowpane"}
OBJECT_EXCLUDE_LABELS = {
    "tv",
    "television receiver",
    "crt screen",
    "screen",
    "bookcase",
    "shelf",
    "book",
    "sofa",
    "chair",
    "armchair",
    "coffee table",
    "table",
    "cushion",
    "painting",
    "painting, picture",
    "box",
    "cabinet",
    "case",
    "counter",
    "bar",
}
STRICTNESS_CONFIG = {
    "inclusive": {"min_component_pixels": 300, "min_fill_ratio": 0.10, "keep_components": 8},
    "balanced": {"min_component_pixels": 700, "min_fill_ratio": 0.16, "keep_components": 6},
    "strict": {"min_component_pixels": 1400, "min_fill_ratio": 0.22, "keep_components": 4},
}
_SCENE_PIPELINES: dict[str, object] = {}
_SCENE_LOAD_ERRORS: dict[str, str] = {}
SAM_MODEL_ID = "facebook/sam-vit-base"
_SAM_PROCESSOR = None
_SAM_MODEL = None
_SAM_LOAD_ERROR: str | None = None


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    return (
        0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    ).astype(np.float32)


def convolve3(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    padded = np.pad(image, 1, mode="edge")
    out = np.zeros_like(image, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * padded[dy : dy + image.shape[0], dx : dx + image.shape[1]]
    return out


def box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return image.astype(np.float32, copy=True)
    kernel_size = radius * 2 + 1
    padded = np.pad(image, ((radius, radius), (radius, radius)), mode="edge")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")
    h, w = image.shape
    y1 = np.arange(0, h)
    y2 = y1 + kernel_size
    x1 = np.arange(0, w)
    x2 = x1 + kernel_size
    out = (
        integral[y2[:, None], x2[None, :]]
        - integral[y1[:, None], x2[None, :]]
        - integral[y2[:, None], x1[None, :]]
        + integral[y1[:, None], x1[None, :]]
    )
    return out / float(kernel_size * kernel_size)


def connected_components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[tuple[int, int, int, int, int]] = []
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            queue = deque([(x, y)])
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y
            count = 0

            while queue:
                cx, cy = queue.popleft()
                count += 1
                min_x = min(min_x, cx)
                max_x = max(max_x, cx)
                min_y = min(min_y, cy)
                max_y = max(max_y, cy)

                for dx, dy in directions:
                    nx = cx + dx
                    ny = cy + dy
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((nx, ny))

            components.append((min_x, min_y, max_x, max_y, count))

    return components


def intersection_over_union(a: Box, b: Box) -> float:
    ix1 = max(a.left, b.left)
    iy1 = max(a.top, b.top)
    ix2 = min(a.right, b.right)
    iy2 = min(a.bottom, b.bottom)
    if ix2 < ix1 or iy2 < iy1:
        return 0.0
    inter = (ix2 - ix1 + 1) * (iy2 - iy1 + 1)
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def non_max_suppression(boxes: Iterable[Box], overlap_threshold: float) -> list[Box]:
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda item: item.score, reverse=True):
        if all(intersection_over_union(box, existing) <= overlap_threshold for existing in kept):
            kept.append(box)
    return kept


def clamp_box(left: int, top: int, right: int, bottom: int, width: int, height: int) -> Box:
    return Box(
        left=max(0, min(width - 1, left)),
        top=max(0, min(height - 1, top)),
        right=max(0, min(width - 1, right)),
        bottom=max(0, min(height - 1, bottom)),
        score=0.0,
    )


def get_model_pipeline():
    global _MODEL_PIPELINE, _MODEL_LOAD_ERROR
    if _MODEL_PIPELINE is not None:
        return _MODEL_PIPELINE
    if _MODEL_LOAD_ERROR is not None:
        raise RuntimeError(_MODEL_LOAD_ERROR)
    if pipeline is None:
        _MODEL_LOAD_ERROR = "transformers is not installed"
        raise RuntimeError(_MODEL_LOAD_ERROR)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _MODEL_PIPELINE = pipeline(
            "zero-shot-object-detection",
            model=MODEL_ID,
        )
    return _MODEL_PIPELINE


def get_scene_pipeline(model_name: str):
    if model_name in _SCENE_PIPELINES:
        return _SCENE_PIPELINES[model_name]
    if model_name in _SCENE_LOAD_ERRORS:
        raise RuntimeError(_SCENE_LOAD_ERRORS[model_name])
    if pipeline is None:
        _SCENE_LOAD_ERRORS[model_name] = "transformers is not installed"
        raise RuntimeError(_SCENE_LOAD_ERRORS[model_name])
    model_id = SCENE_MODELS.get(model_name, SCENE_MODELS["segformer-b0"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _SCENE_PIPELINES[model_name] = pipeline(
            "image-segmentation",
            model=model_id,
            device=-1,
        )
    return _SCENE_PIPELINES[model_name]


def get_sam_components():
    global _SAM_PROCESSOR, _SAM_MODEL, _SAM_LOAD_ERROR
    if _SAM_PROCESSOR is not None and _SAM_MODEL is not None:
        return _SAM_PROCESSOR, _SAM_MODEL
    if _SAM_LOAD_ERROR is not None:
        raise RuntimeError(_SAM_LOAD_ERROR)
    if SamProcessor is None or SamModel is None or torch is None:
        _SAM_LOAD_ERROR = "sam dependencies are not installed"
        raise RuntimeError(_SAM_LOAD_ERROR)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _SAM_PROCESSOR = SamProcessor.from_pretrained(SAM_MODEL_ID)
        _SAM_MODEL = SamModel.from_pretrained(SAM_MODEL_ID)
    _SAM_MODEL.eval()
    return _SAM_PROCESSOR, _SAM_MODEL


def mask_image_to_bool(mask_image: Image.Image) -> np.ndarray:
    mask = np.asarray(mask_image.convert("L"), dtype=np.uint8)
    return mask > 127


def mask_to_boxes(mask: np.ndarray) -> list[Box]:
    boxes: list[Box] = []
    total_area = mask.shape[0] * mask.shape[1]
    for left, top, right, bottom, pixel_count in connected_components(mask):
        area = (right - left + 1) * (bottom - top + 1)
        if pixel_count < 100:
            continue
        if area / float(max(total_area, 1)) < 0.0008:
            continue
        boxes.append(Box(left, top, right, bottom, pixel_count / float(area)))
    return boxes


def extract_scene_masks(source_image: Image.Image, model_name: str) -> tuple[np.ndarray, np.ndarray]:
    scene_parser = get_scene_pipeline(model_name)
    segments = scene_parser(source_image.convert("RGB"))

    window_mask = np.zeros((source_image.height, source_image.width), dtype=bool)
    exclude_mask = np.zeros((source_image.height, source_image.width), dtype=bool)
    for item in segments:
        label = str(item.get("label", "")).lower()
        mask = mask_image_to_bool(item["mask"])
        if label in WINDOW_SEGMENT_LABELS:
            window_mask |= mask
        elif label in OBJECT_EXCLUDE_LABELS:
            exclude_mask |= mask
    return window_mask, exclude_mask


def binary_dilate(mask: np.ndarray, rounds: int = 1) -> np.ndarray:
    result = mask.copy()
    for _ in range(rounds):
        result = (
            result
            | np.roll(result, 1, axis=0)
            | np.roll(result, -1, axis=0)
            | np.roll(result, 1, axis=1)
            | np.roll(result, -1, axis=1)
        )
        result[0, :] = result[0, :]
        result[-1, :] = result[-1, :]
        result[:, 0] = result[:, 0]
        result[:, -1] = result[:, -1]
    return result


def binary_erode(mask: np.ndarray, rounds: int = 1) -> np.ndarray:
    result = mask.copy()
    for _ in range(rounds):
        result = (
            result
            & np.roll(result, 1, axis=0)
            & np.roll(result, -1, axis=0)
            & np.roll(result, 1, axis=1)
            & np.roll(result, -1, axis=1)
        )
        result[0, :] = False
        result[-1, :] = False
        result[:, 0] = False
        result[:, -1] = False
    return result


def binary_close(mask: np.ndarray, rounds: int = 1) -> np.ndarray:
    return binary_erode(binary_dilate(mask, rounds), rounds)


def binary_open(mask: np.ndarray, rounds: int = 1) -> np.ndarray:
    return binary_dilate(binary_erode(mask, rounds), rounds)


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    inverse = ~mask
    h, w = inverse.shape
    visited = np.zeros_like(inverse, dtype=bool)
    queue = deque()

    for x in range(w):
        if inverse[0, x]:
            queue.append((x, 0))
            visited[0, x] = True
        if inverse[h - 1, x] and not visited[h - 1, x]:
            queue.append((x, h - 1))
            visited[h - 1, x] = True
    for y in range(h):
        if inverse[y, 0] and not visited[y, 0]:
            queue.append((0, y))
            visited[y, 0] = True
        if inverse[y, w - 1] and not visited[y, w - 1]:
            queue.append((w - 1, y))
            visited[y, w - 1] = True

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in directions:
            nx = cx + dx
            ny = cy + dy
            if 0 <= nx < w and 0 <= ny < h and inverse[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                queue.append((nx, ny))

    holes = inverse & ~visited
    return mask | holes


def keep_component_containing_point(mask: np.ndarray, x: int, y: int) -> np.ndarray:
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]):
        return mask
    kept = np.zeros_like(mask, dtype=bool)
    visited = np.zeros_like(mask, dtype=bool)
    queue = deque([(x, y)])
    visited[y, x] = True
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while queue:
        cx, cy = queue.popleft()
        kept[cy, cx] = True
        for dx, dy in directions:
            nx = cx + dx
            ny = cy + dy
            if 0 <= nx < mask.shape[1] and 0 <= ny < mask.shape[0] and mask[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                queue.append((nx, ny))
    return kept


def cleanup_window_mask(mask: np.ndarray, source_image: Image.Image, strictness: str) -> np.ndarray:
    config = STRICTNESS_CONFIG.get(strictness, STRICTNESS_CONFIG["balanced"])
    cleaned = binary_close(mask, rounds=2)
    cleaned = fill_mask_holes(cleaned)
    cleaned = binary_open(cleaned, rounds=1)

    gray = rgb_to_gray(np.asarray(source_image.convert("RGB"), dtype=np.float32))
    darkness = 1.0 - gray / 255.0
    if strictness == "strict":
        cleaned &= darkness > 0.18
    elif strictness == "balanced":
        cleaned &= darkness > 0.10

    kept = np.zeros_like(cleaned, dtype=bool)
    components = []
    for left, top, right, bottom, pixel_count in connected_components(cleaned):
        area = (right - left + 1) * (bottom - top + 1)
        fill_ratio = pixel_count / float(max(area, 1))
        touches_border = left <= 2 or top <= 2 or right >= cleaned.shape[1] - 3 or bottom >= cleaned.shape[0] - 3
        if pixel_count < config["min_component_pixels"]:
            continue
        if fill_ratio < config["min_fill_ratio"]:
            continue
        score = pixel_count + (6000 if touches_border else 0)
        components.append((score, left, top, right, bottom))

    for _, left, top, right, bottom in sorted(components, reverse=True)[: config["keep_components"]]:
        kept[top : bottom + 1, left : right + 1] |= cleaned[top : bottom + 1, left : right + 1]
    return kept


def detect_window_mask_with_scene_model(
    source_image: Image.Image,
    model_name: str,
    strictness: str,
) -> tuple[np.ndarray, list[Box]]:
    window_mask, exclude_mask = extract_scene_masks(source_image, model_name)

    if exclude_mask.any():
        expanded_exclude = binary_dilate(exclude_mask, rounds=1)
        window_mask &= ~expanded_exclude

    window_mask = cleanup_window_mask(window_mask, source_image, strictness)
    boxes = mask_to_boxes(window_mask)
    return window_mask, non_max_suppression(boxes, overlap_threshold=0.35)


def score_sam_mask(
    mask: np.ndarray,
    iou_score: float,
    scene_window_mask: np.ndarray,
    exclude_mask: np.ndarray,
) -> float:
    pixel_count = int(mask.sum())
    if pixel_count == 0:
        return -1e9
    ys, xs = np.where(mask)
    left, right = xs.min(), xs.max()
    top, bottom = ys.min(), ys.max()
    bbox_area = (right - left + 1) * (bottom - top + 1)
    fill_ratio = pixel_count / float(max(bbox_area, 1))
    aspect_ratio = (right - left + 1) / float(max(bottom - top + 1, 1))
    area_fraction = pixel_count / float(mask.shape[0] * mask.shape[1])
    scene_overlap = float((mask & scene_window_mask).sum()) / pixel_count if scene_window_mask.any() else 0.0
    exclude_overlap = float((mask & exclude_mask).sum()) / pixel_count if exclude_mask.any() else 0.0

    penalty = 0.0
    if area_fraction > 0.55:
        penalty += 1.5
    if not 0.08 <= aspect_ratio <= 8.0:
        penalty += 0.5

    return float(iou_score) + scene_overlap * 1.8 + fill_ratio * 0.35 - exclude_overlap * 1.5 - penalty


def refine_window_mask_with_sam(
    source_image: Image.Image,
    click_point: tuple[int, int],
    model_name: str,
    strictness: str,
) -> tuple[np.ndarray, list[Box]]:
    x, y = click_point
    processor, model = get_sam_components()
    scene_window_mask, exclude_mask = extract_scene_masks(source_image, model_name)
    inputs = processor(source_image.convert("RGB"), input_points=[[[x, y]]], return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    processed_masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )
    masks = processed_masks[0][0]
    iou_scores = outputs.iou_scores[0][0].detach().cpu().numpy()

    best_score = -1e9
    best_mask = None
    for index in range(masks.shape[0]):
        candidate = masks[index].numpy() > 0
        score = score_sam_mask(candidate, float(iou_scores[index]), scene_window_mask, exclude_mask)
        if score > best_score:
            best_score = score
            best_mask = candidate

    if best_mask is None:
        return np.zeros((source_image.height, source_image.width), dtype=bool), []

    refined_mask = best_mask
    if exclude_mask.any():
        refined_mask &= ~binary_dilate(exclude_mask, rounds=1)
    if scene_window_mask.any():
        guided_region = binary_dilate(scene_window_mask, rounds=6)
        overlap = (refined_mask & guided_region).sum()
        if overlap > 0:
            refined_mask &= guided_region

    refined_mask = cleanup_window_mask(refined_mask, source_image, strictness)
    refined_mask = keep_component_containing_point(refined_mask, x, y)
    boxes = mask_to_boxes(refined_mask)
    return refined_mask, non_max_suppression(boxes, overlap_threshold=0.35)


def detect_windows_with_model(source_image: Image.Image) -> list[Box]:
    detector = get_model_pipeline()
    original_width, original_height = source_image.size

    resized = source_image.convert("RGB").copy()
    resized.thumbnail((960, 960))
    scale_x = original_width / resized.size[0]
    scale_y = original_height / resized.size[1]

    detections = detector(resized, candidate_labels=WINDOW_LABELS)
    boxes: list[Box] = []
    for item in detections:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0) or 0.0)
        box = item.get("box", {})
        if "window" not in label:
            continue
        if score < 0.16:
            continue

        left = int(box["xmin"] * scale_x)
        top = int(box["ymin"] * scale_y)
        right = int(box["xmax"] * scale_x)
        bottom = int(box["ymax"] * scale_y)
        candidate = clamp_box(left, top, right, bottom, original_width, original_height)
        candidate.score = score

        area_fraction = candidate.area / float(original_width * original_height)
        aspect_ratio = candidate.width / max(candidate.height, 1)
        if area_fraction > 0.45:
            continue
        if area_fraction < 0.002:
            continue
        if not 0.08 <= aspect_ratio <= 8.0:
            continue

        boxes.append(candidate)

    return non_max_suppression(boxes, overlap_threshold=0.35)


def detect_windows(image: np.ndarray, min_fraction: float, max_fraction: float) -> list[Box]:
    gray = rgb_to_gray(image)
    h, w = gray.shape

    gx = convolve3(gray, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32))
    gy = convolve3(gray, np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32))
    edge_strength = np.hypot(gx, gy)
    edge_strength /= max(edge_strength.max(), 1.0)

    blurred = box_blur(gray, max(4, min(h, w) // 80))
    local_contrast = np.abs(gray - blurred)
    local_contrast /= max(local_contrast.max(), 1.0)

    darkness = 1.0 - gray / 255.0
    darkness = np.clip(darkness, 0.0, 1.0)

    edge_mask = edge_strength > np.quantile(edge_strength, 0.80)
    dark_mask = darkness > np.quantile(darkness, 0.62)
    contrast_mask = local_contrast > np.quantile(local_contrast, 0.70)

    score_map = darkness * 0.45 + local_contrast * 0.35 + edge_strength * 0.20
    candidate_mask = (score_map > np.quantile(score_map, 0.76)) & dark_mask & contrast_mask

    # Encourage full panes rather than just thin edges by thickening and filling overlaps.
    for _ in range(2):
        neighbor_count = (
            np.roll(candidate_mask, 1, axis=0)
            + np.roll(candidate_mask, -1, axis=0)
            + np.roll(candidate_mask, 1, axis=1)
            + np.roll(candidate_mask, -1, axis=1)
            + np.roll(np.roll(candidate_mask, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(candidate_mask, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(candidate_mask, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(candidate_mask, -1, axis=0), -1, axis=1)
        )
        candidate_mask = candidate_mask | (neighbor_count >= 4)

    boxes: list[Box] = []
    min_area = max(40, int(h * w * min_fraction))
    max_area = int(h * w * max_fraction)

    for left, top, right, bottom, pixel_count in connected_components(candidate_mask):
        box_w = right - left + 1
        box_h = bottom - top + 1
        area = box_w * box_h

        if area < min_area or area > max_area:
            continue

        aspect_ratio = box_w / max(box_h, 1)
        fill_ratio = pixel_count / float(area)

        if not 0.35 <= aspect_ratio <= 3.0:
            continue
        if fill_ratio < 0.32:
            continue

        crop_score = float(score_map[top : bottom + 1, left : right + 1].mean())
        crop_edges = float(edge_mask[top : bottom + 1, left : right + 1].mean())
        crop_dark = float(darkness[top : bottom + 1, left : right + 1].mean())

        # Windows often have a darker or reflective center with a well-defined frame.
        final_score = crop_score * 0.5 + crop_edges * 0.2 + crop_dark * 0.3
        if final_score < 0.42:
            continue

        boxes.append(Box(left, top, right, bottom, final_score))

    merged = non_max_suppression(boxes, overlap_threshold=0.30)
    pad = max(2, min(h, w) // 250)
    return [box.expanded(pad, w, h) for box in merged]


def refine_windows_in_regions(image: np.ndarray, coarse_boxes: list[Box]) -> list[Box]:
    h, w = image.shape[:2]
    refined: list[Box] = []
    for coarse_box in coarse_boxes:
        crop = image[coarse_box.top : coarse_box.bottom + 1, coarse_box.left : coarse_box.right + 1]
        if crop.size == 0:
            continue

        crop_height, crop_width = crop.shape[:2]
        local_boxes = detect_windows(
            crop,
            min_fraction=max(0.0005, 80 / float(max(crop_width * crop_height, 1))),
            max_fraction=0.75,
        )
        if local_boxes:
            for local_box in local_boxes:
                refined.append(
                    Box(
                        left=coarse_box.left + local_box.left,
                        top=coarse_box.top + local_box.top,
                        right=coarse_box.left + local_box.right,
                        bottom=coarse_box.top + local_box.bottom,
                        score=max(coarse_box.score, local_box.score),
                    ).expanded(max(2, min(h, w) // 300), w, h)
                )
        else:
            refined.append(coarse_box.expanded(max(2, min(h, w) // 300), w, h))

    return non_max_suppression(refined, overlap_threshold=0.28)


def tint_windows(
    source_image: Image.Image,
    boxes: list[Box],
    overlay_alpha: int,
    draw_outlines: bool,
) -> Image.Image:
    image = source_image.convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for box in boxes:
        draw.rectangle(
            [(box.left, box.top), (box.right, box.bottom)],
            fill=(0, 255, 0, overlay_alpha),
        )
        if draw_outlines:
            draw.rectangle(
                [(box.left, box.top), (box.right, box.bottom)],
                outline=(0, 180, 0, min(255, overlay_alpha + 60)),
                width=2,
            )

    composited = Image.alpha_composite(image, overlay)
    return composited.convert("RGB")


def tint_window_mask(
    source_image: Image.Image,
    window_mask: np.ndarray,
    overlay_alpha: int,
) -> Image.Image:
    image = source_image.convert("RGBA")
    alpha = np.where(window_mask, np.uint8(overlay_alpha), np.uint8(0))
    overlay = np.zeros((source_image.height, source_image.width, 4), dtype=np.uint8)
    overlay[..., 1] = np.where(window_mask, 255, 0)
    overlay[..., 3] = alpha
    overlay_image = Image.fromarray(overlay, mode="RGBA")
    composited = Image.alpha_composite(image, overlay_image)
    return composited.convert("RGB")


def process_image(
    source_image: Image.Image,
    min_fraction: float = 0.00015,
    max_fraction: float = 0.12,
    overlay_alpha: int = 150,
    draw_outlines: bool = True,
    prefer_model: bool = True,
    scene_model: str = "segformer-b0",
    strictness: str = "balanced",
    click_point: tuple[int, int] | None = None,
) -> tuple[Image.Image, list[Box], str]:
    image = source_image.convert("RGB")
    image_array = np.asarray(image, dtype=np.float32)
    method = "heuristic"
    boxes: list[Box] = []
    window_mask = np.zeros((image.height, image.width), dtype=bool)

    if click_point is not None:
        try:
            window_mask, boxes = refine_window_mask_with_sam(image, click_point, scene_model, strictness)
            if boxes:
                method = f"sam click refinement ({scene_model}, {strictness})"
        except Exception:
            boxes = []
            window_mask = np.zeros((image.height, image.width), dtype=bool)

    if prefer_model and not boxes:
        try:
            window_mask, boxes = detect_window_mask_with_scene_model(image, scene_model, strictness)
            if boxes:
                method = f"hugging-face semantic segmentation ({scene_model}, {strictness})"
        except Exception:
            boxes = []
            window_mask = np.zeros((image.height, image.width), dtype=bool)

    if method == "hugging-face semantic segmentation" and window_mask.any():
        result = tint_window_mask(
            source_image=image,
            window_mask=window_mask,
            overlay_alpha=max(0, min(255, overlay_alpha)),
        )
        return result, boxes, method

    if not boxes:
        boxes = detect_windows(
            image_array,
            min_fraction=min_fraction,
            max_fraction=max_fraction,
        )

    result = tint_windows(
        source_image=image,
        boxes=boxes,
        overlay_alpha=max(0, min(255, overlay_alpha)),
        draw_outlines=draw_outlines,
    )
    return result, boxes, method


def process_image_bytes(
    image_bytes: bytes,
    min_fraction: float = 0.00015,
    max_fraction: float = 0.12,
    overlay_alpha: int = 150,
    draw_outlines: bool = True,
    prefer_model: bool = True,
    scene_model: str = "segformer-b0",
    strictness: str = "balanced",
    click_point: tuple[int, int] | None = None,
) -> tuple[Image.Image, list[Box], str]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return process_image(
        source_image=image,
        min_fraction=min_fraction,
        max_fraction=max_fraction,
        overlay_alpha=overlay_alpha,
        draw_outlines=draw_outlines,
        prefer_model=prefer_model,
        scene_model=scene_model,
        strictness=strictness,
        click_point=click_point,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect likely building windows in an image and tint them green."
    )
    parser.add_argument("input", type=Path, help="Path to the input image")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path for the processed output image",
    )
    parser.add_argument(
        "--min-area-fraction",
        type=float,
        default=0.00015,
        help="Minimum window area as a fraction of the image area",
    )
    parser.add_argument(
        "--max-area-fraction",
        type=float,
        default=0.12,
        help="Maximum window area as a fraction of the image area",
    )
    parser.add_argument(
        "--alpha",
        type=int,
        default=150,
        help="Green overlay strength from 0 to 255",
    )
    parser.add_argument(
        "--no-outlines",
        action="store_true",
        help="Disable drawing green outlines around detected windows",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or args.input.with_name(f"{args.input.stem}_windows_green.png")

    image = Image.open(args.input).convert("RGB")
    result, boxes, method = process_image(
        source_image=image,
        min_fraction=args.min_area_fraction,
        max_fraction=args.max_area_fraction,
        overlay_alpha=args.alpha,
        draw_outlines=not args.no_outlines,
    )
    result.save(output_path)

    print(f"Detection method: {method}")
    print(f"Detected {len(boxes)} candidate windows")
    print(f"Saved output to {output_path}")
    for index, box in enumerate(boxes, start=1):
        print(
            f"  {index}. left={box.left} top={box.top} right={box.right} bottom={box.bottom} "
            f"score={box.score:.3f}"
        )


if __name__ == "__main__":
    main()
