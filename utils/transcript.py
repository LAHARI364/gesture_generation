"""Seamless word alignment. Match build_manifest.py without changing source labels."""
from dataclasses import dataclass
from math import isfinite
import re


@dataclass(frozen=True)
class Recording:
    words: tuple
    untimed: int
    transcript_only: int


def parse(meta):
    segments = meta.get("metadata:transcript") if isinstance(meta, dict) else None
    if not isinstance(segments, list):
        raise ValueError("missing or invalid metadata:transcript")
    items = []
    untimed = transcript_only = 0
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("malformed segment")
        words = segment.get("words", [])
        if not isinstance(words, list):
            raise ValueError("invalid words array")
        if not words and str(segment.get("transcript") or "").strip():
            transcript_only += 1
        for w in words:
            if not isinstance(w, dict):
                raise ValueError("malformed word")
            a, b = w.get("start"), w.get("end")
            if a is None or b is None:
                untimed += 1
                continue
            a, b = float(a), float(b)
            if not (isfinite(a) and isfinite(b) and b >= a):
                raise ValueError("invalid word timestamps")
            text = next((w[k].strip() for k in ("word", "text", "transcript", "token")
                         if isinstance(w.get(k), str) and w[k].strip()), "")
            if not text:
                raise ValueError("timed word has no text; keys=" + ",".join(sorted(w)))
            items.append((a, b, text))
    return Recording(tuple(items), untimed, transcript_only)


def window(recording, t0, t1):
    if not (isfinite(t0) and isfinite(t1) and 0 <= t0 < t1):
        raise ValueError("invalid window")
    # Preserve annotation order, count boundary-crossing words in both windows.
    words = [w for w in recording.words if w[1] > t0 and w[0] < t1]
    span = words[-1][1] - words[0][0] if words else 0.0
    if span < 0:
        raise ValueError("negative span in annotation order")
    mode = "SILENT" if not words else (
        "BACKCHANNEL" if len(words) <= 2 and span < 1.0 else "REPLY")
    text = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(w[2] for w in words))
    return dict(text=text, count=len(words), span=span, mode=mode,
                incomplete_recording=bool(recording.untimed or recording.transcript_only))


def baseline_text(meta, duration=5.12):
    """Prefer timed words. Use whole segments only if fully inside B0 audio."""
    parse(meta)
    parts = []
    for seg in meta["metadata:transcript"]:
        if seg.get("words"):
            parts.append(window(parse({"metadata:transcript": [seg]}), 0, duration)["text"])
        elif str(seg.get("transcript") or "").strip():
            a, b = seg.get("start"), seg.get("end")
            if a is None or b is None:
                raise ValueError("untimed B0 segment cannot be aligned")
            if 0 <= float(a) < float(b) <= duration:
                parts.append(seg["transcript"].strip())
            elif float(b) > 0 and float(a) < duration:
                raise ValueError("B0 segment crosses boundary without word timings")
    return " ".join(p for p in parts if p)
