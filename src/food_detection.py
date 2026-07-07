"""Food region detection using classical CV (HSV mask + GrabCut + contours)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectionResult:
    food_mask: np.ndarray
    plate_mask: np.ndarray
    food_contour: np.ndarray
    plate_contour: np.ndarray | None
    food_area_px: int
    plate_area_px: int
    overlay_bgr: np.ndarray


def _central_disk_mask(shape: tuple[int, int], radius_ratio: float = 0.42) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    radius = int(min(h, w) * radius_ratio)
    cv2.circle(mask, center, radius, 255, -1)
    return mask


def estimate_plate_mask(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Detect plate-like region via Hough circles; fallback to central disk."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape
    min_r = int(min(h, w) * 0.18)
    max_r = int(min(h, w) * 0.48)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) // 2,
        param1=80,
        param2=35,
        minRadius=min_r,
        maxRadius=max_r,
    )

    mask = np.zeros((h, w), dtype=np.uint8)
    plate_contour = None

    if circles is not None:
        circles = np.uint16(np.around(circles))
        x, y, r = circles[0][0]
        cv2.circle(mask, (x, y), r, 255, -1)
        plate_contour = cv2.ellipse2Poly(
            (x, y), (r, r), 0, 0, 360, 5
        ).reshape(-1, 1, 2)
    else:
        mask = _central_disk_mask((h, w), radius_ratio=0.42)
        plate_contour = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0][0]

    return mask, plate_contour


def _color_food_candidate_mask(image: np.ndarray, plate_mask: np.ndarray) -> np.ndarray:
    """Highlight non-background pixels inside plate (warm/neutral foods)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Exclude very bright whites (table/plate glare) and very dark shadows
    lower = np.array([0, 25, 40], dtype=np.uint8)
    upper = np.array([179, 255, 245], dtype=np.uint8)
    color_mask = cv2.inRange(hsv, lower, upper)

    # Remove high-saturation blues/greens often from tablecloths
    green_blue = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([100, 255, 255]))
    color_mask = cv2.bitwise_and(color_mask, cv2.bitwise_not(green_blue))

    masked = cv2.bitwise_and(color_mask, plate_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    masked = cv2.morphologyEx(masked, cv2.MORPH_OPEN, kernel, iterations=1)
    masked = cv2.morphologyEx(masked, cv2.MORPH_CLOSE, kernel, iterations=2)
    return masked


def _grabcut_food_mask(
    image: np.ndarray, plate_mask: np.ndarray, seed_mask: np.ndarray
) -> np.ndarray:
    h, w = image.shape[:2]
    rect_margin = 0.12
    x1 = int(w * rect_margin)
    y1 = int(h * rect_margin)
    x2 = int(w * (1 - rect_margin))
    y2 = int(h * (1 - rect_margin))
    rect = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))

    gc_mask = np.zeros((h, w), np.uint8)
    gc_mask[:] = cv2.GC_BGD
    gc_mask[seed_mask > 0] = cv2.GC_PR_FGD
    gc_mask[plate_mask == 0] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            image, gc_mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        return seed_mask

    result = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    result = cv2.bitwise_and(result, plate_mask)
    return result


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _full_frame_mask(shape: tuple[int, int], margin_ratio: float = 0.04) -> np.ndarray:
    """Food-101 images are close-up; use nearly the full frame as reference."""
    h, w = shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    margin = int(min(h, w) * margin_ratio)
    if margin > 0:
        mask[:margin, :] = 0
        mask[-margin:, :] = 0
        mask[:, :margin] = 0
        mask[:, -margin:] = 0
    return mask


def detect_food_regions_food101(image: np.ndarray) -> DetectionResult:
    """
    Food-101 tuned detection: no plate assumption.
    Food usually fills the frame; reference region = full image (minus small border).
    """
    plate_mask = _full_frame_mask(image.shape[:2])
    seed = _color_food_candidate_mask(image, plate_mask)
    food_mask = _grabcut_food_mask(image, plate_mask, seed)

    contour = _largest_contour(food_mask)
    if contour is None or cv2.contourArea(contour) < 400:
        food_mask = seed
        contour = _largest_contour(food_mask)

    refined = np.zeros_like(food_mask)
    if contour is not None:
        cv2.drawContours(refined, [contour], -1, 255, -1)
        food_mask = refined

    food_area = int(cv2.countNonZero(food_mask))
    plate_area = max(int(cv2.countNonZero(plate_mask)), 1)

    overlay = image.copy()
    overlay[food_mask > 0] = cv2.addWeighted(
        overlay[food_mask > 0], 0.65,
        np.full_like(overlay[food_mask > 0], (0, 200, 80)), 0.35, 0
    )
    if contour is not None:
        cv2.drawContours(overlay, [contour], -1, (0, 220, 0), 2)
    cv2.putText(
        overlay,
        f"Food-101 | area: {food_area:,} px ({100 * food_area / plate_area:.0f}% frame)",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 200, 0),
        2,
        cv2.LINE_AA,
    )

    return DetectionResult(
        food_mask=food_mask,
        plate_mask=plate_mask,
        food_contour=contour if contour is not None else np.array([]),
        plate_contour=None,
        food_area_px=food_area,
        plate_area_px=plate_area,
        overlay_bgr=overlay,
    )


def detect_food_regions(image: np.ndarray, mode: str = "plate") -> DetectionResult:
    if mode == "food101":
        return detect_food_regions_food101(image)
    """
    Our custom detection algorithm:
    1. Estimate plate region (Hough circle or central disk prior)
    2. Build color-based seed mask inside plate
    3. Refine with GrabCut initialized by seed mask
    4. Keep largest food contour
    """
    plate_mask, plate_contour = estimate_plate_mask(image)
    seed = _color_food_candidate_mask(image, plate_mask)
    food_mask = _grabcut_food_mask(image, plate_mask, seed)

    contour = _largest_contour(food_mask)
    if contour is None or cv2.contourArea(contour) < 500:
        food_mask = seed
        contour = _largest_contour(food_mask)

    refined = np.zeros_like(food_mask)
    if contour is not None:
        cv2.drawContours(refined, [contour], -1, 255, -1)
        food_mask = refined

    food_area = int(cv2.countNonZero(food_mask))
    plate_area = max(int(cv2.countNonZero(plate_mask)), 1)

    overlay = image.copy()
    overlay[plate_mask > 0] = cv2.addWeighted(
        overlay[plate_mask > 0], 0.7,
        np.full_like(overlay[plate_mask > 0], (200, 200, 255)), 0.3, 0
    )
    if contour is not None:
        cv2.drawContours(overlay, [contour], -1, (0, 220, 0), 2)
        cv2.putText(
            overlay,
            f"Food area: {food_area:,} px",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 180, 0),
            2,
            cv2.LINE_AA,
        )

    return DetectionResult(
        food_mask=food_mask,
        plate_mask=plate_mask,
        food_contour=contour if contour is not None else np.array([]),
        plate_contour=plate_contour,
        food_area_px=food_area,
        plate_area_px=plate_area,
        overlay_bgr=overlay,
    )
