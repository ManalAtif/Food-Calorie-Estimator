"""Nutrition database loader and calorie computation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class FoodItem:
    id: str
    name: str
    kcal_per_100g: float
    standard_serving_grams: float
    density_g_per_cm3: float


@dataclass
class CalorieResult:
    food: FoodItem
    estimated_grams: float
    servings: float
    total_kcal: float
    kcal_per_100g: float


@dataclass
class AlgorithmParams:
    plate_fill_ratio_for_one_serving: float
    min_servings: float
    max_servings: float
    assumed_height_cm: float


class NutritionDatabase:
    def __init__(self, db_path: Path):
        with open(db_path, encoding="utf-8") as f:
            data = json.load(f)

        self.dataset: str = data.get("dataset", "generic")
        raw_params = data.get("algorithm_params", {})
        self.detection_mode: str = raw_params.get("detection_mode", "plate")
        self.image_fill_ratio_for_one_serving: float = raw_params.get(
            "image_fill_ratio_for_one_serving",
            raw_params.get("plate_fill_ratio_for_one_serving", 0.55),
        )

        self.foods: list[FoodItem] = []
        for item in data["foods"]:
            entry = {k: v for k, v in item.items() if k != "food101_class"}
            self.foods.append(FoodItem(**entry))
        params = raw_params
        self.params = AlgorithmParams(
            plate_fill_ratio_for_one_serving=params.get(
                "plate_fill_ratio_for_one_serving", 0.65
            ),
            min_servings=params.get("min_servings", 0.15),
            max_servings=params.get("max_servings", 2.5),
            assumed_height_cm=params.get("assumed_height_cm", 2.0),
        )
        self._by_id = {f.id: f for f in self.foods}

    def get_food(self, food_id: str) -> FoodItem:
        if food_id not in self._by_id:
            raise KeyError(f"Unknown food id: {food_id}")
        return self._by_id[food_id]

    def food_names(self) -> list[str]:
        return [f.name for f in self.foods]

    def id_from_name(self, name: str) -> str:
        for food in self.foods:
            if food.name == name:
                return food.id
        raise KeyError(f"Unknown food name: {name}")

    def get_food_by_class(self, class_id: str) -> FoodItem:
        if class_id in self._by_id:
            return self._by_id[class_id]
        raise KeyError(f"Unknown Food-101 class: {class_id}")

    def class_ids(self) -> list[str]:
        return [f.id for f in self.foods]


def calculate_calories(
    food: FoodItem, estimated_grams: float, servings: float
) -> CalorieResult:
    kcal = (estimated_grams / 100.0) * food.kcal_per_100g
    return CalorieResult(
        food=food,
        estimated_grams=estimated_grams,
        servings=servings,
        total_kcal=round(kcal, 1),
        kcal_per_100g=food.kcal_per_100g,
    )
