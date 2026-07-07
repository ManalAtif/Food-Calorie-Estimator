"""Tkinter GUI — Food-101 dataset mode."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.calorie_calculator import NutritionDatabase, calculate_calories
from src.food101_dataset import Food101Dataset
from src.food_detection import DetectionResult, detect_food_regions
from src.portion_estimator import estimate_portion, estimate_portion_food101
from src.preprocessing import load_image, preprocess

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {"food101_root": "", "split": "train"}


def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


class FoodCalorieApp(tk.Tk):
    def __init__(self, db: NutritionDatabase) -> None:
        super().__init__()
        self.db = db
        self.cfg = load_config()
        self.title("Food Calorie Estimation — Food-101")
        self.geometry("1180x760")
        self.minsize(960, 640)

        self._image_path: str | None = None
        self._bgr: np.ndarray | None = None
        self._detection: DetectionResult | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._food101: Food101Dataset | None = None
        self._current_class: str | None = None

        self._build_ui()
        self._try_load_food101_from_config()

    def _build_ui(self) -> None:
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = ttk.Frame(main, width=340)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))

        self.canvas = tk.Label(
            left, text="Set Food-101 folder or load an image", bg="#1e1e1e", fg="#cccccc"
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        ttk.Label(right, text="Food-101 Dataset", font=("Segoe UI", 11, "bold")).pack(
            anchor=tk.W, pady=(0, 6)
        )

        ttk.Button(right, text="Set Food-101 Folder", command=self._set_food101_root).pack(
            fill=tk.X, pady=2
        )
        self.root_label = ttk.Label(right, text="(not set)", wraplength=300, font=("Segoe UI", 8))
        self.root_label.pack(anchor=tk.W, pady=2)

        split_row = ttk.Frame(right)
        split_row.pack(fill=tk.X, pady=4)
        ttk.Label(split_row, text="Split:").pack(side=tk.LEFT)
        self.split_var = tk.StringVar(value=self.cfg.get("split", "train"))
        ttk.Combobox(
            split_row,
            textvariable=self.split_var,
            values=["train", "test", "all"],
            width=8,
            state="readonly",
        ).pack(side=tk.LEFT, padx=4)

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        ttk.Label(right, text="Food-101 class (101 categories):").pack(anchor=tk.W)

        search_row = ttk.Frame(right)
        search_row.pack(fill=tk.X, pady=2)
        ttk.Label(search_row, text="Filter:").pack(side=tk.LEFT)
        self.filter_var = tk.StringVar()
        self.filter_var.trace_add("write", lambda *_: self._filter_classes())
        ttk.Entry(search_row, textvariable=self.filter_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=4
        )

        class_frame = ttk.Frame(right)
        class_frame.pack(fill=tk.X, pady=4)
        scroll = ttk.Scrollbar(class_frame)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.class_list = tk.Listbox(
            class_frame, height=8, yscrollcommand=scroll.set, exportselection=False
        )
        self.class_list.pack(side=tk.LEFT, fill=tk.X, expand=True)
        scroll.config(command=self.class_list.yview)
        self.class_list.bind("<<ListboxSelect>>", self._on_class_select)

        btn_row = ttk.Frame(right)
        btn_row.pack(fill=tk.X, pady=4)
        ttk.Button(btn_row, text="Random Image", command=self._load_random).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(btn_row, text="Browse…", command=self._browse_class_image).pack(
            side=tk.LEFT, padx=2
        )

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        ttk.Button(right, text="Upload Any Image", command=self._upload).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Analyze & Estimate", command=self._analyze).pack(fill=tk.X, pady=2)

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        ttk.Label(right, text="Results", font=("Segoe UI", 11, "bold")).pack(anchor=tk.W)
        self.result_text = tk.Text(right, height=14, width=40, wrap=tk.WORD, font=("Consolas", 9))
        self.result_text.pack(fill=tk.BOTH, expand=True, pady=4)
        self.result_text.config(state=tk.DISABLED)

        ttk.Label(
            right,
            text="Label auto-set from folder:\nimages/<class_name>/<id>.jpg",
            font=("Segoe UI", 8),
            foreground="#555",
        ).pack(anchor=tk.W, pady=(6, 0))

        self._all_class_names = sorted(self.db.food_names(), key=str.lower)
        self._populate_class_list(self._all_class_names)
        if self._all_class_names:
            self.class_list.selection_set(0)

    def _populate_class_list(self, names: list[str]) -> None:
        self.class_list.delete(0, tk.END)
        for name in names:
            self.class_list.insert(tk.END, name)

    def _filter_classes(self) -> None:
        q = self.filter_var.get().strip().lower()
        if not q:
            filtered = self._all_class_names
        else:
            filtered = [n for n in self._all_class_names if q in n.lower()]
        self._populate_class_list(filtered)

    def _selected_class_id(self) -> str | None:
        sel = self.class_list.curselection()
        if not sel:
            return None
        name = self.class_list.get(sel[0])
        return self.db.id_from_name(name)

    def _on_class_select(self, _event=None) -> None:
        self._current_class = self._selected_class_id()

    def _try_load_food101_from_config(self) -> None:
        root = self.cfg.get("food101_root", "")
        if root and Path(root).is_dir():
            try:
                self._food101 = Food101Dataset(root)
                self.root_label.config(text=str(Path(root)))
            except FileNotFoundError:
                pass

    def _set_food101_root(self) -> None:
        path = filedialog.askdirectory(title="Select Food-101 root (contains images/ and meta/)")
        if not path:
            return
        try:
            self._food101 = Food101Dataset(path)
            self.cfg["food101_root"] = path
            save_config(self.cfg)
            self.root_label.config(text=path)
            messagebox.showinfo("Food-101", f"Loaded dataset from:\n{path}")
        except FileNotFoundError as exc:
            messagebox.showerror("Invalid folder", str(exc))

    def _load_image_file(self, path: Path) -> None:
        self._bgr = load_image(str(path))
        self._image_path = str(path)
        self._detection = None
        self._show_image(self._bgr)

        class_id = Food101Dataset.parse_class_from_path(path)
        if class_id and class_id in self.db.class_ids():
            self._select_class_by_id(class_id)
            label = self.db.get_food_by_class(class_id).name
            self._set_result(
                f"Loaded: {path.name}\nFood-101 label: {label}\n({class_id})\n"
                "Click 'Analyze & Estimate'."
            )
        else:
            self._set_result(f"Loaded: {path.name}\nClick 'Analyze & Estimate'.")

    def _select_class_by_id(self, class_id: str) -> None:
        food = self.db.get_food_by_class(class_id)
        self._current_class = class_id
        for i in range(self.class_list.size()):
            if self.class_list.get(i) == food.name:
                self.class_list.selection_clear(0, tk.END)
                self.class_list.selection_set(i)
                self.class_list.see(i)
                break

    def _load_random(self) -> None:
        if self._food101 is None:
            messagebox.showwarning("Food-101", "Set Food-101 folder first.")
            return
        class_id = self._selected_class_id()
        if not class_id:
            messagebox.showwarning("Class", "Select a food class from the list.")
            return
        split = self.split_var.get()
        split_arg = None if split == "all" else split
        item = self._food101.random_image(class_id, split=split_arg)
        if item is None:
            messagebox.showwarning(
                "No images",
                f"No images for '{class_id}' in split '{split}'.",
            )
            return
        self._load_image_file(item.path)

    def _browse_class_image(self) -> None:
        class_id = self._selected_class_id()
        if not class_id:
            messagebox.showwarning("Class", "Select a food class first.")
            return
        initial = self.cfg.get("food101_root", "") or str(ROOT)
        sub = Path(initial) / "images" / class_id
        if not sub.is_dir():
            sub = Path(initial)
        path = filedialog.askopenfilename(
            title=f"Select {class_id} image",
            initialdir=str(sub) if sub.is_dir() else initial,
            filetypes=[("JPEG", "*.jpg"), ("Images", "*.jpg *.jpeg *.png"), ("All", "*.*")],
        )
        if path:
            self._load_image_file(Path(path))

    def _upload(self) -> None:
        path = filedialog.askopenfilename(
            title="Select food image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")],
        )
        if path:
            self._load_image_file(Path(path))

    def _analyze(self) -> None:
        if self._bgr is None:
            messagebox.showwarning("No image", "Load a Food-101 image first.")
            return
        class_id = self._selected_class_id() or self._current_class
        if not class_id:
            messagebox.showwarning("Class", "Select a Food-101 class.")
            return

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
                    image_fill_ratio_for_one_serving=self.db.image_fill_ratio_for_one_serving,
                    min_servings=params.min_servings,
                    max_servings=params.max_servings,
                )
                ref_label = "frame"
            else:
                portion = estimate_portion(
                    food_area_px=detection.food_area_px,
                    plate_area_px=detection.plate_area_px,
                    standard_serving_grams=food.standard_serving_grams,
                    plate_fill_ratio_for_one_serving=params.plate_fill_ratio_for_one_serving,
                    min_servings=params.min_servings,
                    max_servings=params.max_servings,
                )
                ref_label = "plate"

            calories = calculate_calories(food, portion.estimated_grams, portion.servings)
            report = self._format_report(detection, portion, calories, ref_label)
            self._set_result(report)
        except Exception as exc:
            messagebox.showerror("Analysis failed", str(exc))

    def _format_report(self, det, portion, cal, ref_label: str) -> str:
        return (
            f"Dataset: Food-101\n"
            f"Class: {cal.food.name}\n"
            f"─────────────────────────\n"
            f"Food area: {det.food_area_px:,} px\n"
            f"Reference ({ref_label}): {det.plate_area_px:,} px\n"
            f"Coverage ratio: {portion.area_ratio:.1%}\n"
            f"─────────────────────────\n"
            f"Portion (servings): {portion.servings}\n"
            f"Estimated mass: {portion.estimated_grams} g\n"
            f"─────────────────────────\n"
            f"kcal per 100 g: {cal.kcal_per_100g}\n"
            f"ESTIMATED CALORIES: {cal.total_kcal} kcal\n"
            f"─────────────────────────\n"
            f"{portion.confidence_note}\n"
            f"\nDetection: Food-101 mode (GrabCut + full-frame ref)"
        )

    def _show_image(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        max_side = 680
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            rgb = cv2.resize(
                rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
            )
        pil = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.config(image=self._photo, text="")

    def _set_result(self, text: str) -> None:
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, text)
        self.result_text.config(state=tk.DISABLED)


def run_app(db_path: Path) -> None:
    db = NutritionDatabase(db_path)
    app = FoodCalorieApp(db)
    app.mainloop()
