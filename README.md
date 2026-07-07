# Food Calorie Estimation from Images (Food-101)

A Python desktop application that estimates calories from **Food-101** dataset images using classical image processing (OpenCV), per-class nutrition values for all **101 categories**, and a Tkinter GUI.

## Features

- Built for **Food-101** layout: `images/<class_name>/<id>.jpg`
- All **101 food classes** with estimated nutrition per class
- Auto-detect class label from image path (folder name)
- Browse dataset: set root folder, pick class, load random train/test image
- Food-101 detection mode (full-frame reference, not plate-based)
- Portion size from food area vs image frame
- Calorie display in GUI + optional batch CSV export

## Algorithm Documentation

See **[docs/ALGORITHM_REVIEW.md](docs/ALGORITHM_REVIEW.md)** for:

- Survey of existing research (Faster R-CNN, YOLO, Mask R-CNN, MiDaS, coin calibration, etc.)
- **Our proposed method** and how it differs from deep-learning pipelines
- Formulas for portion and calorie estimation

## Requirements

- Python 3.10+
- Windows / macOS / Linux

## Food-101 folder structure

Point the app at your downloaded dataset root:

```
food-101/
  images/
    apple_pie/
      1005649.jpg
      ...
    pizza/
      ...
  meta/
    classes.txt
    train.txt
    test.txt
```

## Setup

```powershell
cd C:\Users\user\food-calorie-estimation
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python scripts\build_food101_nutrition_db.py
```

## Run

```powershell
python main.py
```

## Usage (Food-101)

1. Click **Set Food-101 Folder** → select your `food-101` directory.
2. Filter/select a class (e.g. `Pizza`) from the 101-class list.
3. Click **Random Image** (uses train/test split) or **Browse…**.
4. Class label is auto-set from the folder name.
5. Click **Analyze & Estimate** for calories.

Config is saved in `config.json` (`food101_root`, `split`).

## Batch processing (optional)

```powershell
python scripts\run_food101_batch.py D:\datasets\food-101 --split test --per-class 5
```

Writes `output/food101_estimates.csv`.

## Project Structure

```
food-calorie-estimation/
├── main.py                 # Application entry
├── requirements.txt
├── data/
│   ├── food101_classes.txt
│   └── nutrition_db_food101.json   # 101 classes + params
├── config.json             # Saved Food-101 root path
├── docs/
│   └── ALGORITHM_REVIEW.md # Literature + our algorithm design
└── src/
    ├── preprocessing.py
    ├── food_detection.py   # Custom detection pipeline
    ├── portion_estimator.py
    ├── calorie_calculator.py
    └── gui.py
```

## Methodology (matches project spec)

| Step | Implementation |
|------|----------------|
| Upload image | Tkinter file dialog |
| Preprocess | `preprocessing.py` |
| Detect food regions | `food_detection.py` |
| User selects food type | Combobox + `nutrition_db.json` |
| Portion from area | `portion_estimator.py` |
| Calorie calculation | `calorie_calculator.py` |
| Display results | `gui.py` |

## Limitations

- Food-101 photos are noisy/restaurant-style; portion estimates are approximate
- Nutrition values are **estimated averages** per class (not measured per image)
- Class label comes from folder name (ground truth), not automatic CNN classification
- Mixed dishes in one photo may segment as one blob

## For Your Report

Use `docs/ALGORITHM_REVIEW.md` as the **literature review + proposed algorithm** section. The code modules map directly to methodology steps for reproducibility.
