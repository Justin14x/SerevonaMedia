#!/usr/bin/env python3

from __future__ import annotations

import base64
import io
import os

import numpy as np
import requests
from PIL import Image


GEMINI_IMAGE_MODEL = "gemini-3.1-flash-image-preview"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_IMAGE_MODEL}:generateContent"
)
DEFAULT_EDIT_PROMPT = (
    "Replace all the exterior building window panes in this image with a solid flat marker color exactly #39FF14. "
    "Do not change any window panes inside the room. "
    "Keep the dark window frames and dividers unchanged. "
    "Do not add gradients, shading, transparency, reflections, or texture to the marker color. "
    "Do not alter any other object, material, lighting, framing, perspective, or composition. "
    "Preserve everything else exactly as in the original image."
)


def guess_mime_type(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
        return "image/gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def extract_inline_image(response_json: dict) -> bytes:
    for candidate in response_json.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            inline_data = part.get("inlineData")
            if inline_data and inline_data.get("data"):
                return base64.b64decode(inline_data["data"])
    raise ValueError("Gemini returned no edited image.")


def edit_image_bytes(image_bytes: bytes, prompt: str, api_key: str | None = None) -> Image.Image:
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inlineData": {
                            "mimeType": guess_mime_type(image_bytes),
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ]
    }
    response = requests.post(
        GEMINI_ENDPOINT,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=180,
    )
    if not response.ok:
        try:
            details = response.json()
        except Exception:
            details = response.text
        raise RuntimeError(f"Gemini request failed with status {response.status_code}: {details}")
    edited_image_bytes = extract_inline_image(response.json())
    return Image.open(io.BytesIO(edited_image_bytes)).convert("RGB")


def connected_components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[tuple[int, int, int, int, int]] = []
    stack: list[tuple[int, int]] = []
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            stack.append((x, y))
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y
            count = 0

            while stack:
                cx, cy = stack.pop()
                count += 1
                min_x = min(min_x, cx)
                max_x = max(max_x, cx)
                min_y = min(min_y, cy)
                max_y = max(max_y, cy)
                for dx, dy in directions:
                    nx = cx + dx
                    ny = cy + dy
                    if 0 <= nx < width and 0 <= ny < height and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((nx, ny))

            components.append((min_x, min_y, max_x, max_y, count))
    return components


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


def cleanup_mask(mask: np.ndarray) -> np.ndarray:
    cleaned = binary_dilate(mask, rounds=1)
    cleaned = binary_erode(cleaned, rounds=1)
    cleaned = binary_dilate(cleaned, rounds=1)

    total_area = mask.shape[0] * mask.shape[1]
    kept = np.zeros_like(cleaned, dtype=bool)
    components = []
    for left, top, right, bottom, count in connected_components(cleaned):
        area = (right - left + 1) * (bottom - top + 1)
        fill_ratio = count / float(max(area, 1))
        touches_left = left < mask.shape[1] * 0.35
        if count < max(180, total_area // 7000):
            continue
        if fill_ratio < 0.11:
            continue
        score = count + (5000 if touches_left else 0)
        components.append((score, left, top, right, bottom))

    for _, left, top, right, bottom in sorted(components, reverse=True)[:12]:
        kept[top : bottom + 1, left : right + 1] |= cleaned[top : bottom + 1, left : right + 1]
    return kept


def rgb_to_hsv_array(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = image.astype(np.float32) / 255.0
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]

    maxc = np.max(rgb, axis=2)
    minc = np.min(rgb, axis=2)
    delta = maxc - minc

    hue = np.zeros_like(maxc)
    saturation = np.zeros_like(maxc)
    value = maxc

    nonzero = maxc > 0
    saturation[nonzero] = delta[nonzero] / maxc[nonzero]

    mask = delta > 0
    red_mask = mask & (maxc == red)
    green_mask = mask & (maxc == green)
    blue_mask = mask & (maxc == blue)

    hue[red_mask] = ((green[red_mask] - blue[red_mask]) / delta[red_mask]) % 6.0
    hue[green_mask] = ((blue[green_mask] - red[green_mask]) / delta[green_mask]) + 2.0
    hue[blue_mask] = ((red[blue_mask] - green[blue_mask]) / delta[blue_mask]) + 4.0
    hue = hue / 6.0

    return hue, saturation, value


def extract_frame_protection_mask(edited_image: Image.Image) -> np.ndarray:
    edited = np.asarray(edited_image.convert("RGB"), dtype=np.float32)
    red = edited[..., 0]
    green = edited[..., 1]
    blue = edited[..., 2]
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue

    dark_lines = luminance < 55
    dark_lines = binary_dilate(dark_lines, rounds=1)
    return dark_lines


def extract_green_window_mask(original_image: Image.Image, edited_image: Image.Image) -> np.ndarray:
    edited = np.asarray(edited_image.convert("RGB"), dtype=np.uint8)
    hue, saturation, value = rgb_to_hsv_array(edited)
    hue_deg = hue * 360.0

    marker_like = (
        (hue_deg >= 92.0)
        & (hue_deg <= 128.0)
        & (saturation >= 0.55)
        & (value >= 0.45)
    )

    raw_mask = marker_like
    return cleanup_mask(raw_mask)


def build_chroma_alpha(edited_image: Image.Image) -> np.ndarray:
    edited = np.asarray(edited_image.convert("RGB"), dtype=np.uint8)
    hue, saturation, value = rgb_to_hsv_array(edited)
    hue_deg = hue * 360.0

    hue_center = 110.0
    hue_delta = np.abs(hue_deg - hue_center)
    hue_delta = np.minimum(hue_delta, 360.0 - hue_delta)

    hue_score = np.clip((hue_delta - 7.0) / (28.0 - 7.0), 0.0, 1.0)
    sat_score = np.clip((0.50 - saturation) / (0.50 - 0.20), 0.0, 1.0)
    val_score = np.clip((0.42 - value) / (0.42 - 0.18), 0.0, 1.0)

    alpha = np.maximum.reduce([hue_score, sat_score, val_score])
    return (alpha * 255.0).astype(np.uint8)


def matte_from_chroma_key(edited_image: Image.Image) -> np.ndarray:
    alpha = build_chroma_alpha(edited_image)
    hard_mask = alpha < 245
    cleaned = cleanup_mask(hard_mask)

    expanded = binary_dilate(cleaned, rounds=3)
    alpha[cleaned] = np.minimum(alpha[cleaned], np.uint8(0))
    feather = expanded & ~cleaned
    alpha[feather] = np.minimum(alpha[feather], np.uint8(70))
    alpha[~expanded] = 255
    return alpha


def make_transparent_window_png(
    original_image_bytes: bytes,
    api_key: str | None = None,
) -> tuple[Image.Image, Image.Image, np.ndarray]:
    original_image = Image.open(io.BytesIO(original_image_bytes)).convert("RGBA")
    edited_image = edit_image_bytes(original_image_bytes, DEFAULT_EDIT_PROMPT, api_key=api_key).convert("RGB")
    if edited_image.size != original_image.size:
        edited_image = edited_image.resize(original_image.size, Image.Resampling.BICUBIC)
    hard_mask = extract_green_window_mask(original_image.convert("RGB"), edited_image)
    frame_mask = extract_frame_protection_mask(edited_image)
    alpha = matte_from_chroma_key(edited_image)
    alpha[~binary_dilate(hard_mask, rounds=4)] = 255
    alpha[frame_mask] = 255

    rgba = np.asarray(original_image, dtype=np.uint8).copy()
    rgba[..., 3] = alpha
    transparent_image = Image.fromarray(rgba, mode="RGBA")
    return transparent_image, edited_image, hard_mask
