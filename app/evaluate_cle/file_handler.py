import json
from pathlib import Path
from typing import Any, List


def load_json_files(input_dir: Path) -> List[Path]:
    """Retrieve all JSON file paths from the input directory."""
    return list(input_dir.glob("*.json"))


def read_json(file_path: Path) -> Any:
    """Read JSON data from a file."""
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(data: Any, file_path: Path) -> None:
    """Write JSON data to a file."""
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
