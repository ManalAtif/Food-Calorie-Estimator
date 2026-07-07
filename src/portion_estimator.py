"""Portion size estimation from detected food/plate pixel areas."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PortionEstimate:
    servings: float
    estimated_grams: float
    food_area_px: int
    plate_area_px: int
    area_ratio: float
    confidence_note: str


def estimate_portion_food101(
    food_area_px: int,
    image_area_px: int,
    standard_serving_grams: float,
    image_fill_ratio_for_one_serving: float = 0.55,
    min_servings: float = 0.15,
    max_servings: float = 2.5,
) -> PortionEstimate:
    """Portion from food area vs full frame (Food-101 close-up photos)."""
    return estimate_portion(
        food_area_px=food_area_px,
        plate_area_px=image_area_px,
        standard_serving_grams=standard_serving_grams,
        plate_fill_ratio_for_one_serving=image_fill_ratio_for_one_serving,
        min_servings=min_servings,
        max_servings=max_servings,
    )


def estimate_portion(
    food_area_px: int,
    plate_area_px: int,
    standard_serving_grams: float,
    plate_fill_ratio_for_one_serving: float = 0.65,
    min_servings: float = 0.15,
    max_servings: float = 2.5,
) -> PortionEstimate:
    """
    Map 2D area ratio to servings.

    Assumption: a "standard serving" visually covers ~65% of the plate area
    when photographed top-down (tunable via nutrition_db algorithm_params).
    """
    plate_area_px = max(plate_area_px, 1)
    area_ratio = food_area_px / plate_area_px

    raw_servings = area_ratio / plate_fill_ratio_for_one_serving
    servings = max(min_servings, min(max_servings, raw_servings))
    grams = servings * standard_serving_grams

    if area_ratio < 0.08:
        note = "Low detected area — try another image or adjust lighting."
    elif area_ratio > 0.95:
        note = "Food fills most of the frame; estimate may be high."
    else:
        note = "Portion estimated from food-to-reference area ratio."

    return PortionEstimate(
        servings=round(servings, 2),
        estimated_grams=round(grams, 1),
        food_area_px=food_area_px,
        plate_area_px=plate_area_px,
        area_ratio=round(area_ratio, 3),
        confidence_note=note,
    )
