"""Batch calorie estimation on Food-101 test split (sample)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calorie_calculator import NutritionDatabase, calculate_calories
from src.food101_dataset import Food101Dataset
from src.food_detection import detect_food_regions
from src.portion_estimator import estimate_portion_food101
from src.preprocessing import load_image, preprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch Food-101 calorie estimates")
    parser.add_argument("food101_root", type=Path, help="Path to food-101 folder")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--per-class", type=int, default=3, help="Images per class")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "output" / "food101_estimates.csv")
    args = parser.parse_args()

    db = NutritionDatabase(ROOT / "data" / "nutrition_db_food101.json")
    dataset = Food101Dataset(args.food101_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for class_id in dataset.load_classes():
        images = dataset.list_for_class(class_id, split=args.split, limit=args.per_class)
        food = db.get_food_by_class(class_id)
        for img in images:
            bgr = load_image(str(img.path))
            det = detect_food_regions(preprocess(bgr), mode="food101")
            portion = estimate_portion_food101(
                det.food_area_px,
                det.plate_area_px,
                food.standard_serving_grams,
                db.image_fill_ratio_for_one_serving,
                db.params.min_servings,
                db.params.max_servings,
            )
            cal = calculate_calories(food, portion.estimated_grams, portion.servings)
            rows.append(
                {
                    "class_id": class_id,
                    "image": img.path.name,
                    "area_ratio": portion.area_ratio,
                    "servings": portion.servings,
                    "grams": portion.estimated_grams,
                    "kcal": cal.total_kcal,
                }
            )

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Processed {len(rows)} images -> {args.output}")


if __name__ == "__main__":
    main()
