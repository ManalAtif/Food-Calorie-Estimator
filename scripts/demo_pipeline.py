"""Non-GUI demo: run pipeline on a synthetic test image."""

from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calorie_calculator import NutritionDatabase, calculate_calories
from src.food_detection import detect_food_regions
from src.portion_estimator import estimate_portion_food101
from src.preprocessing import preprocess


def make_test_image() -> np.ndarray:
    img = np.full((600, 600, 3), 240, dtype=np.uint8)
    cv2.circle(img, (300, 300), 220, (200, 200, 200), -1)
    cv2.ellipse(img, (300, 280), (120, 90), 0, 0, 360, (40, 90, 200), -1)
    return img


def main() -> None:
    db = NutritionDatabase(ROOT / "data" / "nutrition_db_food101.json")
    bgr = make_test_image()
    processed = preprocess(bgr)
    det = detect_food_regions(processed, mode="food101")
    food = db.get_food_by_class("fried_rice")
    portion = estimate_portion_food101(
        det.food_area_px,
        det.plate_area_px,
        food.standard_serving_grams,
        db.image_fill_ratio_for_one_serving,
        db.params.min_servings,
        db.params.max_servings,
    )
    cal = calculate_calories(food, portion.estimated_grams, portion.servings)
    print("Demo pipeline OK")
    print(f"  Food area: {det.food_area_px} px")
    print(f"  Plate area: {det.plate_area_px} px")
    print(f"  Servings: {portion.servings}")
    print(f"  Estimated kcal: {cal.total_kcal}")


if __name__ == "__main__":
    main()
