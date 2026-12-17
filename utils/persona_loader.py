"""Read the original OCEAN cache without rewriting it."""
import json
import math
import re
from pathlib import Path

from schemas.constants import BIG_FIVE_ORDER
from schemas.models import Persona

KEY = re.compile(r"V[0-9]+_[0-9]{4}[A-Z]?")


def load_persona(path: Path) -> Persona:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("expected JSON object")
    if not KEY.fullmatch(path.stem) or raw.get("participant_id") != path.stem:
        raise ValueError("participant_id must match filename (four digits and optional uppercase suffix)")
    if raw.get("order") != "".join(BIG_FIVE_ORDER):
        raise ValueError("expected OCEAN order")
    values = raw.get("vector")
    if not isinstance(values, list) or len(values) != 5 or any(
        type(x) not in (int, float) or not 0 <= x <= 1 or not math.isfinite(x)
        for x in values
    ):
        raise ValueError("expected five finite numeric values in [0,1]")
    return Persona(id=path.stem, big_five=values, card=raw.get("card", ""))
