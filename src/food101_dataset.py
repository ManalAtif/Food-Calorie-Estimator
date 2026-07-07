"""Food-101 dataset utilities (ETHZ layout)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Food101Image:
    class_id: str
    image_id: str
    path: Path
    split: str


class Food101Dataset:
    """
    Standard Food-101 layout:

        food-101/
          images/<class_id>/<image_id>.jpg
          meta/classes.txt
          meta/train.txt
          meta/test.txt
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.images_dir = self.root / "images"
        self.meta_dir = self.root / "meta"
        if not self.images_dir.is_dir():
            raise FileNotFoundError(
                f"Food-101 images folder not found: {self.images_dir}\n"
                "Expected: <food-101>/images/<class_name>/*.jpg"
            )

    @property
    def is_valid(self) -> bool:
        return self.images_dir.is_dir()

    def load_classes(self) -> list[str]:
        classes_file = self.meta_dir / "classes.txt"
        if classes_file.exists():
            return [
                line.strip()
                for line in classes_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return sorted(p.name for p in self.images_dir.iterdir() if p.is_dir())

    def _read_split_file(self, split: str) -> list[str]:
        path = self.meta_dir / f"{split}.txt"
        if not path.exists():
            return []
        return [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def resolve_entry(self, entry: str) -> Path:
        """Map 'apple_pie/1005649' -> images/apple_pie/1005649.jpg"""
        class_id, image_id = entry.split("/", 1)
        return self.images_dir / class_id / f"{image_id}.jpg"

    def list_for_class(
        self, class_id: str, split: str | None = None, limit: int | None = None
    ) -> list[Food101Image]:
        if split in ("train", "test"):
            entries = [
                e for e in self._read_split_file(split) if e.startswith(f"{class_id}/")
            ]
        else:
            folder = self.images_dir / class_id
            if not folder.is_dir():
                return []
            entries = [f"{class_id}/{p.stem}" for p in folder.glob("*.jpg")]

        results: list[Food101Image] = []
        for entry in entries:
            path = self.resolve_entry(entry)
            if path.exists():
                results.append(
                    Food101Image(
                        class_id=class_id,
                        image_id=entry.split("/", 1)[1],
                        path=path,
                        split=split or "all",
                    )
                )
            if limit and len(results) >= limit:
                break
        return results

    def random_image(
        self, class_id: str, split: str | None = "train"
    ) -> Food101Image | None:
        images = self.list_for_class(class_id, split=split)
        return random.choice(images) if images else None

    @staticmethod
    def parse_class_from_path(path: Path | str) -> str | None:
        """Extract Food-101 class from path .../images/<class_id>/<file>.jpg"""
        path = Path(path)
        parts = [p for p in path.parts]
        if "images" in parts:
            idx = parts.index("images")
            if idx + 1 < len(parts):
                return parts[idx + 1]
        # ImageFolder layout: .../train/apple_pie/xxx.jpg
        for folder in ("train", "test", "val", "valid"):
            if folder in parts:
                idx = parts.index(folder)
                if idx + 1 < len(parts):
                    return parts[idx + 1]
        return None
