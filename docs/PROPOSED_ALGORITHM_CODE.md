# 3.3 Proposed Algorithm — Implementation with Code

Each step below maps directly to the project source files.

---

## Step 1: Load food image

**File:** `src/preprocessing.py`, `src/gui.py`

```9:13:src/preprocessing.py
def load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image
```

```189:193:src/gui.py
    def _load_image_file(self, path: Path) -> None:
        self._bgr = load_image(str(path))
        self._image_path = str(path)
        self._detection = None
        self._show_image(self._bgr)
```

---

## Step 2: Perform image preprocessing (resize, noise removal, contrast enhancement)

**File:** `src/preprocessing.py`

**Resize:**

```16:23:src/preprocessing.py
def resize_max_dimension(image: np.ndarray, max_dim: int = 900) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 1.0:
        return image.copy()
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
```

**Noise removal (bilateral filter):**

```26:27:src/preprocessing.py
def denoise(image: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
```

**Contrast enhancement (CLAHE on LAB):**

```30:36:src/preprocessing.py
def enhance_contrast_lab(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    merged = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
```

**Combined preprocessing pipeline:**

```39:43:src/preprocessing.py
def preprocess(image: np.ndarray, max_dim: int = 900) -> np.ndarray:
    """Standard pipeline: resize → denoise → CLAHE."""
    resized = resize_max_dimension(image, max_dim=max_dim)
    filtered = denoise(resized)
    return enhance_contrast_lab(filtered)
```

---

## Step 3: Detect food region using segmentation

**File:** `src/food_detection.py`

HSV color seed mask + **GrabCut** segmentation (Food-101 mode):

```142:159:src/food_detection.py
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
```

GrabCut core:

```108:118:src/food_detection.py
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
```

---

## Step 4: Calculate food area

**File:** `src/food_detection.py`

Food area in pixels using the segmented mask:

```161:162:src/food_detection.py
    food_area = int(cv2.countNonZero(food_mask))
    plate_area = max(int(cv2.countNonZero(plate_mask)), 1)
```

Stored in `DetectionResult.food_area_px` and returned to the GUI.

---

## Step 5: Estimate portion size

**File:** `src/portion_estimator.py`

Area ratio → servings → estimated grams:

```51:56:src/portion_estimator.py
    plate_area_px = max(plate_area_px, 1)
    area_ratio = food_area_px / plate_area_px

    raw_servings = area_ratio / plate_fill_ratio_for_one_serving
    servings = max(min_servings, min(max_servings, raw_servings))
    grams = servings * standard_serving_grams
```

Food-101 wrapper:

```18:34:src/portion_estimator.py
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
```

---

## Step 6: Retrieve nutritional information

**File:** `src/calorie_calculator.py`, `data/nutrition_db_food101.json`

Load database and get food item by Food-101 class:

```36:62:src/calorie_calculator.py
class NutritionDatabase:
    def __init__(self, db_path: Path):
        with open(db_path, encoding="utf-8") as f:
            data = json.load(f)

        self.dataset: str = data.get("dataset", "generic")
        raw_params = data.get("algorithm_params", {})
        self.detection_mode: str = raw_params.get("detection_mode", "plate")
        ...
        self._by_id = {f.id: f for f in self.foods}
```

```78:81:src/calorie_calculator.py
    def get_food_by_class(self, class_id: str) -> FoodItem:
        if class_id in self._by_id:
            return self._by_id[class_id]
        raise KeyError(f"Unknown Food-101 class: {class_id}")
```

Example nutrition entry (JSON):

```json
{
  "id": "pizza",
  "name": "Pizza",
  "kcal_per_100g": 280,
  "standard_serving_grams": 200,
  "density_g_per_cm3": 0.75
}
```

---

## Step 7: Calculate calorie content

**File:** `src/calorie_calculator.py`

\[
\text{kcal} = \frac{\text{grams}}{100} \times \text{kcal\_per\_100g}
\]

```87:97:src/calorie_calculator.py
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
```

---

## Step 8: Display results

**File:** `src/gui.py`

Full pipeline in `_analyze()` (Steps 2–7 orchestrated):

```269:302:src/gui.py
        try:
            processed = preprocess(self._bgr)
            mode = self.db.detection_mode if self.db.dataset == "food-101" else "plate"
            detection = detect_food_regions(processed, mode=mode)
            self._detection = detection
            self._show_image(detection.overlay_bgr)

            food = self.db.get_food_by_class(class_id)
            params = self.db.params

            if mode == "food101":
                portion = estimate_portion_food101(
                    food_area_px=detection.food_area_px,
                    image_area_px=detection.plate_area_px,
                    standard_serving_grams=food.standard_serving_grams,
                    ...
                )
            ...
            calories = calculate_calories(food, portion.estimated_grams, portion.servings)
            report = self._format_report(detection, portion, calories, ref_label)
            self._set_result(report)
```

Text report + image overlay:

```306:323:src/gui.py
    def _format_report(self, det, portion, cal, ref_label: str) -> str:
        return (
            f"Dataset: Food-101\n"
            f"Class: {cal.food.name}\n"
            ...
            f"ESTIMATED CALORIES: {cal.total_kcal} kcal\n"
            ...
        )
```

```325:342:src/gui.py
    def _show_image(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ...
        self.canvas.config(image=self._photo, text="")

    def _set_result(self, text: str) -> None:
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, text)
        self.result_text.config(state=tk.DISABLED)
```

---

## Summary: Step → File

| Step | Description | Primary file |
|------|-------------|--------------|
| 1 | Load image | `preprocessing.py`, `gui.py` |
| 2 | Preprocess | `preprocessing.py` |
| 3 | Segmentation | `food_detection.py` |
| 4 | Food area | `food_detection.py` |
| 5 | Portion | `portion_estimator.py` |
| 6 | Nutrition lookup | `calorie_calculator.py`, `nutrition_db_food101.json` |
| 7 | Calories | `calorie_calculator.py` |
| 8 | Display | `gui.py` |
