"""Run from repository root with python -m scripts.validate_personas."""
import argparse
from pathlib import Path

from utils.persona_loader import load_persona


def audit(directory):
    valid = set()
    errors = []
    for path in sorted(directory.glob("*.json")):
        try:
            valid.add(load_persona(path).id)
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
    if not valid and not errors:
        errors.append(f"No persona files in {directory}")
    return valid, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    valid, errors = audit(parser.parse_args().directory)
    print(f"Valid personas: {len(valid)} | Errors: {len(errors)}")
    for error in errors[:10]:
        print(error)
    raise SystemExit(int(bool(errors)))
