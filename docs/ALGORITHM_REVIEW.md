# Food Calorie Estimation from Images — Algorithm Review

## 1. Problem Overview

Automated calorie estimation from food images typically requires three sub-problems:

1. **What** is the food? (classification / identification)
2. **How much** is there? (portion / volume / weight)
3. **How many calories** does that amount contain? (nutrition lookup)

Research systems differ mainly in how they solve (1) and (2). Step (3) is almost always a lookup table or density model once mass or volume is known.

---

## 2. Existing Approaches (Literature)

### 2.1 Deep Learning Pipelines (High Accuracy, Heavy Dependencies)

| Paper / System | Detection | Segmentation | Portion / Volume | Calibration |
|----------------|-----------|--------------|------------------|---------------|
| ECUSTFD (He et al., 2017) | Faster R-CNN | GrabCut on bounding boxes | Top + side view, coin reference | 1 CNY coin |
| Nature 2025 (InceptionV3 + Mask R-CNN + MiDaS) | InceptionV3 | Mask R-CNN | Mono-depth (MiDaS) + triangulation | Reference point |
| YOLOv8 + Regression (2025) | YOLOv8 | Instance masks | Regression on h, w, area, perimeter | 5 Taka coin (25.5 mm) |
| PMC Phase 2 (YOLO + depth) | YOLO | Segmentation masks | RGB + depth camera, density tables | Tray / dining setup |

**Common pattern:** detect food → segment pixels → scale to real-world units via a reference object → estimate 3D volume → convert to mass via density → multiply by caloric density.

**Limitations for a student/classical-CV project:**

- Requires large labeled datasets and GPU training.
- Multi-view or depth hardware increases user burden.
- Black-box models are hard to explain in a methodology report.

### 2.2 Classical Image Processing (Lighter, Explainable)

| Approach | Technique | Portion proxy |
|----------|-----------|---------------|
| Color-space segmentation (Villalobos et al.) | Skin / thumb detection for scale | Geometric column model |
| Plate-based calibration (Zhou et al.) | Ellipse plate detection | Shape templates |
| GrabCut (ECUSTFD, many others) | Graph-cut segmentation inside bbox | 2D area × assumed height |
| Contour + feature regression | OpenCV contour features | ML regression on area, perimeter |

**Common pattern:** preprocess → threshold or GrabCut → largest food contour → pixel area ratio vs plate or reference → heuristic grams.

**Strengths:** Transparent steps, runs on CPU, matches OpenCV + Tkinter stack.

**Weaknesses:** Sensitive to lighting, cluttered backgrounds, and mixed dishes without user hints.

### 2.3 Portion Size Proxies Used in Practice

Researchers use several **proxies** when true 3D volume is unavailable:

- **2D area ratio** — food pixels / plate pixels (assumes roughly constant height).
- **Bounding box dimensions** — scaled by coin or plate diameter.
- **Contour features** — area, perimeter, aspect ratio fed to regression.
- **Depth map integration** — area × estimated depth (MiDaS, stereo).

For single-photo, top-down mobile images, **area ratio with a plate prior** is the most common classical choice.

---

## 3. Our Proposed Algorithm (Designed for This Project)

We combine ideas from classical papers but **simplify** the pipeline to match project constraints: one image, user-selected food type, no deep learning training.

### 3.1 Design Principles

1. **Explainable steps** — each stage maps to OpenCV operations documented in the report.
2. **User in the loop for identity** — food type from a predefined list (avoids misclassification without a trained CNN).
3. **Area-based portion proxy** — inspired by ECUSTFD/GrabCut and plate-ratio methods, without requiring a coin in every photo.
4. **Optional reference mode** — if user places a circular reference (e.g. coin), improve scale accuracy.

### 3.2 Pipeline (Our Method)

```
Upload Image
    → Preprocess (resize, denoise, CLAHE)
    → Plate / background suppression (HSV + morphology)
    → Food region extraction (GrabCut with auto center ROI + contour filter)
    → Portion index = food_area / effective_plate_area
    → Grams estimate = portion_index × standard_serving_grams (from DB)
    → Calories = (grams / 100) × kcal_per_100g
    → Display overlay + results
```

### 3.3 Step-by-Step (Novel Aspects vs Off-the-Shelf)

| Step | Existing idea we borrow | Our adaptation |
|------|-------------------------|----------------|
| Preprocessing | Standard CV practice | Fixed max dimension + bilateral + CLAHE in LAB |
| Region detection | GrabCut (ECUSTFD) | Auto ROI = largest contour after HSV plate mask, not Faster R-CNN bbox |
| Plate estimation | Ellipse plate papers | Circular Hough + fallback to 85% central disk |
| Portion | Area ratio | `portion_factor = clamp(food_area / plate_area, 0.1, 2.5)` mapped to servings |
| Identity | CNN classifiers | User dropdown (explicit project requirement) |
| Calories | Nutrition tables | JSON DB with per-100g and standard serving grams |

### 3.4 Formulas

Let \(A_f\) = food contour area (pixels), \(A_p\) = plate region area (pixels).

**Portion factor (servings):**

\[
\text{servings} = \text{clamp}\left(\frac{A_f}{A_p \cdot \beta},\ s_{\min},\ s_{\max}\right)
\]

where \(\beta = 0.65\) is the expected fraction of a full plate for one standard serving, and clamp bounds avoid extreme outliers from bad segmentation.

**Estimated mass:**

\[
\text{grams} = \text{servings} \times G_{\text{standard}}
\]

\(G_{\text{standard}}\) comes from the nutrition database for the selected food.

**Calories:**

\[
\text{kcal} = \frac{\text{grams}}{100} \times E_{100}
\]

\(E_{100}\) = kcal per 100 g for that food.

**Optional reference scaling** (if coin diameter \(d_{mm}\) detected with diameter \(d_{px}\) pixels):

\[
\text{mm per pixel} = \frac{d_{mm}}{d_{px}}, \quad A_{mm^2} = A_f \times (\text{mm per pixel})^2
\]

This path is implemented as an advanced option; default mode uses plate-relative ratio.

### 3.5 Comparison Summary

| Criterion | Deep learning SOTA | Our method |
|-----------|-------------------|------------|
| Training data | Thousands of images | None |
| Hardware | Often GPU | CPU only |
| Food ID | Automatic | User selection |
| Portion | 3D volume / regression | 2D area ratio |
| Explainability | Low | High |
| Expected accuracy | Higher in lab conditions | Moderate; good for demos/education |

---

## 4. Expected Limitations (Report Honestly)

- Mixed foods on one plate may merge into one blob.
- White foods on white plates segment poorly.
- Without a reference object, absolute grams are **approximate**; relative portion changes are more reliable.
- User must pick the correct food type for accurate nutrition values.

---

## 5. References

1. He, Y., et al. *Computer vision-based food calorie estimation: dataset, method, and experiment* (ECUSTFD, arXiv:1705.07632).
2. Villalobos, G., et al. *An image processing approach for calorie intake measurement* (IEEE MeMeA, 2012).
3. Zhou, G., et al. *Determination of food portion size by image processing* (2008).
4. Pouladzadeh, P., et al. *FOODD: An image-based food detection dataset* (2015).
5. Recent surveys: YOLOv8 + regression (arXiv:2509.01415), Mask R-CNN + MiDaS (Nature Scientific Reports, 2025).
