import pytest
from pydantic import ValidationError
from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan
from persona_listener.run_pipeline import run_pipeline


def test_persona_validation():
    p = Persona(id="p1", big_five=[0.8, 0.7, 0.6, 0.7, 0.2], card="curious and steady")
    assert len(p.big_five) == 5
    with pytest.raises(ValidationError):
        Persona(id="bad", big_five=[1.5, 0.5, 0.5, 0.5, 0.5])


def test_reaction_card_validation():
    card = ReactionCard(category="happy", intensity=0.75)
    assert card.category == "happy"
    with pytest.raises(ValidationError):
        ReactionCard(category="nonexistent_emotion", intensity=0.5)


def test_silent_reply_plan_rule():
    with pytest.raises(ValidationError):
        ReplyPlan(mode=ReplyMode.SILENT, text="Should fail if not empty")


def test_dry_run_pipeline():
    p = Persona(id="p_test", big_five=[0.5, 0.5, 0.5, 0.5, 0.5], card="neutral")
    out = run_pipeline("dummy.wav", "dummy.png", p)
    assert out == "outputs/dummy_reaction.mp4"