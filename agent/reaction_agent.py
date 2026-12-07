from schemas.models import Persona, ReactionCard, SpeakerAnalysis
from utils.timing import log_latency

@log_latency("Step 2: Reaction Agent")
def generate_reaction_card(analysis: SpeakerAnalysis, persona: Persona) -> ReactionCard:
    return ReactionCard(category="happy", intensity=0.8, secondary="amusement")