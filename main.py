"""Entry point — Food-101 calorie estimation."""

from pathlib import Path

from src.gui import run_app

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nutrition_db_food101.json"


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Food-101 nutrition DB missing: {DB_PATH}\n"
            "Run: python scripts/build_food101_nutrition_db.py"
        )
    run_app(DB_PATH)


if __name__ == "__main__":
    main()
