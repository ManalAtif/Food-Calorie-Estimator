"""Build nutrition_db_food101.json for all Food-101 classes."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES_FILE = ROOT / "data" / "food101_classes.txt"
OUT_FILE = ROOT / "data" / "nutrition_db_food101.json"


def class_display_name(class_id: str) -> str:
    return class_id.replace("_", " ").title()


def estimate_nutrition(class_id: str) -> tuple[float, float, float]:
    """Return (kcal_per_100g, standard_serving_grams, density)."""
    c = class_id

    if any(k in c for k in ("cake", "cheesecake", "cup_cakes", "carrot_cake", "red_velvet")):
        return 380, 120, 0.55
    if any(k in c for k in ("pie", "tart", "tiramisu", "panna_cotta", "creme_brulee", "mousse")):
        return 340, 110, 0.55
    if any(k in c for k in ("ice_cream", "frozen_yogurt", "donuts", "beignets", "churros", "waffles", "pancakes", "french_toast", "crepes")):
        return 300, 130, 0.50
    if any(k in c for k in ("macarons", "cannoli", "baklava", "strawberry_shortcake")):
        return 420, 80, 0.55
    if any(k in c for k in ("fries", "rings", "nachos", "wings", "calamari", "samosa", "spring_rolls", "gyoza", "dumplings", "takoyaki")):
        return 310, 140, 0.45
    if any(k in c for k in ("salad", "ceviche", "edamame", "guacamole", "hummus", "seaweed")):
        return 95, 150, 0.35
    if any(k in c for k in ("soup", "pho", "miso", "chowder", "bisque")):
        return 75, 280, 1.0
    if any(k in c for k in ("sushi", "sashimi", "tuna_tartare", "carpaccio", "tartare")):
        return 160, 180, 0.95
    if any(k in c for k in ("steak", "rib", "mignon", "pork_chop", "duck", "foie_gras", "escargots", "scallops", "oysters", "mussels")):
        return 240, 170, 1.05
    if any(k in c for k in ("pizza", "burger", "hamburger", "hot_dog", "sandwich", "burrito", "quesadilla", "taco")):
        return 280, 200, 0.75
    if any(k in c for k in ("pasta", "spaghetti", "ramen", "lasagna", "ravioli", "gnocchi", "risotto", "paella", "bibimbap", "pad_thai", "fried_rice")):
        return 180, 220, 0.70
    if any(k in c for k in ("curry", "huevos", "eggs", "omelette", "benedict", "rancheros")):
        return 210, 180, 0.85
    if any(k in c for k in ("bread", "bruschetta", "garlic")):
        return 270, 90, 0.40
    if "cheese" in c:
        return 350, 100, 0.90
    if any(k in c for k in ("fish_and_chips", "crab", "lobster", "shrimp")):
        return 230, 190, 0.80
    if "poutine" in c:
        return 290, 200, 0.75

    return 220, 180, 0.75


def main() -> None:
    classes = [
        line.strip()
        for line in CLASSES_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(classes) != 101:
        raise ValueError(f"Expected 101 classes, found {len(classes)}")

    foods = []
    for class_id in classes:
        kcal, grams, density = estimate_nutrition(class_id)
        foods.append(
            {
                "id": class_id,
                "name": class_display_name(class_id),
                "food101_class": class_id,
                "kcal_per_100g": kcal,
                "standard_serving_grams": grams,
                "density_g_per_cm3": density,
            }
        )

    payload = {
        "dataset": "food-101",
        "foods": foods,
        "algorithm_params": {
            "detection_mode": "food101",
            "image_fill_ratio_for_one_serving": 0.55,
            "plate_fill_ratio_for_one_serving": 0.55,
            "min_servings": 0.15,
            "max_servings": 2.5,
            "assumed_height_cm": 2.0,
        },
    }
    OUT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(foods)} foods to {OUT_FILE}")


if __name__ == "__main__":
    main()
