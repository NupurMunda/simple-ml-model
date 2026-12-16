"""Verify every package in requirements.txt is installed. Exit 1 if any is missing."""
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def check(path="requirements.txt"):
    missing = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        name = re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0]
        try:
            version(name)
        except PackageNotFoundError:
            missing.append(name)
    return missing


if __name__ == "__main__":
    missing = check(Path(__file__).with_name("requirements.txt"))
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)}. Run: pip install -r requirements.txt")
    print("All requirements are installed.")
