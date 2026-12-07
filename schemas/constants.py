from enum import Enum

# Freeze the exact allowed categories from your baseline B0 pipeline here
REACTION_CATEGORIES = (
    "neutral",
    "happy",
    "sad",
    "surprised",
    "angry",
    "fearful",
    "disgusted",
    "concern",
    "amusement",
    "empathy",
)

BIG_FIVE_ORDER = ("O", "C", "E", "A", "N")


class ReplyMode(str, Enum):
    SILENT = "SILENT"
    BACKCHANNEL = "BACKCHANNEL"
    REPLY = "REPLY"