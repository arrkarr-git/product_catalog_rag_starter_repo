from typing import Literal, Optional
from pydantic import BaseModel, Field


# --- Non-Negotiable API Schemas (CONTRACT.md Section 4) ---

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    # No default so `{}` is rejected with 422 by validate_submission.sh
    messages: list[ChatMessage]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


# --- Internal Structured LLM Schemas ---

class PlannerOutput(BaseModel):
    action: Literal["clarify", "recommend", "compare", "refuse"]
    direct_candidate_ids: list[int] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    compare_targets: list[str] = Field(default_factory=list)
    preferred_test_types: list[str] = Field(default_factory=list)
    exclude_test_types: list[str] = Field(default_factory=list)
    max_duration_minutes: Optional[int] = None
    is_refinement: bool = False
    is_confirmation_only: bool = False
    missing_info: list[str] = Field(default_factory=list)


class GeneratorOutput(BaseModel):
    reply: str
    selected_ids: list[int] = Field(default_factory=list)
    end_of_conversation: bool = False