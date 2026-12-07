from schemas.constants import ReplyMode
from schemas.models import Persona, ReactionCard, ReplyPlan, SpeakerAnalysis
from utils.timing import log_latency

@log_latency("Step 3: Reply Planner")
def plan_reply(analysis: SpeakerAnalysis, card: ReactionCard, persona: Persona) -> ReplyPlan:
    return ReplyPlan(mode=ReplyMode.REPLY, text="That is amazing news, congrats!")