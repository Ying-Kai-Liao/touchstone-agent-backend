"""
Pydantic schemas for Sira Agent Backend API.

Defines request/response models that match the iOS client expectations,
including Phase 2 features: pending actions, conversation state, and
structured responses for GenUI preview.
"""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ============================================================================
# CONVERSATION STATE
# ============================================================================

class ConversationState(str, Enum):
    """State machine for propose-refine-confirm flow."""
    INITIAL = "initial"
    REFINING = "refining"
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"


# ============================================================================
# PENDING ACTIONS (Phase 2)
# ============================================================================

class PendingStone(BaseModel):
    """A stone event waiting for user confirmation."""
    temp_id: str = Field(description="Temporary ID for reference in UI")
    title: str
    start_hour: int = Field(ge=0, le=23)
    start_minute: int = Field(ge=0, le=59, default=0)
    end_hour: int = Field(ge=0, le=23)
    end_minute: int = Field(ge=0, le=59, default=0)
    date: str | None = Field(default=None, description="ISO date string for one-time events")
    is_recurring: bool = False
    recurrence_type: str | None = Field(default=None, description="daily, weekdays, weekends, weekly, custom")
    custom_days: list[int] | None = Field(default=None, description="1=Sun, 2=Mon, ..., 7=Sat")


class PendingProject(BaseModel):
    """A project plan waiting for user confirmation."""
    temp_id: str
    title: str
    mode: str = Field(default="phase", description="phase or milestone")
    archetype: str | None = Field(default=None, description="lab, hunt, spiral, build (only for phase mode)")
    deadline: str | None = None
    total_planned_minutes: int = Field(default=0, description="Total time budget (only for phase mode)")
    phases: list["PendingPhase"] = Field(default_factory=list, description="Phases with time budgets (phase mode)")
    milestones: list["PendingMilestone"] = Field(default_factory=list, description="Checkable deliverables (milestone mode)")


class PendingPhase(BaseModel):
    """A phase within a pending project (Phase Mode)."""
    title: str
    phase_type: str = Field(description="divergent, convergent, execution, input, output, reflection")
    mental_rule: str
    estimated_minutes: int = Field(default=120, ge=30, description="Time budget for this phase")


class PendingMilestone(BaseModel):
    """A milestone within a pending project (Milestone Mode)."""
    title: str
    description: str | None = None
    sequence_order: int = Field(default=0)
    estimated_minutes: int = Field(default=60, ge=15, description="Time estimate for this milestone")


class PendingTouchLog(BaseModel):
    """A work log entry waiting for user confirmation."""
    temp_id: str
    project_id: str | None = Field(default=None, description="UUID of existing project, if known")
    project_title: str | None = Field(default=None, description="Title for project matching")
    duration_minutes: int
    note: str | None = None


class PendingDayContext(BaseModel):
    """A day context (vacation, holiday, etc.) waiting for user confirmation."""
    temp_id: str
    name: str
    start_date: str = Field(description="ISO date string (YYYY-MM-DD)")
    end_date: str = Field(description="ISO date string (YYYY-MM-DD)")
    type: str = Field(description="holiday, vacation, travel, event, personal, custom")
    work_mode: str = Field(description="none, reduced, fixed, normal")
    capacity_percent: int = Field(ge=0, le=100, default=50, description="Work capacity percentage (0-100)")
    fixed_task_description: str | None = Field(default=None, description="Task description for fixed work mode")


class PendingAction(BaseModel):
    """Union of all possible pending actions."""
    action_type: str = Field(description="add_stone, add_project, log_work, add_context")
    stone: PendingStone | None = None
    project: PendingProject | None = None
    touch_log: PendingTouchLog | None = None
    day_context: PendingDayContext | None = None


# ============================================================================
# USER CONTEXT
# ============================================================================

class ProjectSummary(BaseModel):
    """Summary of a project for context."""
    id: str
    title: str
    progress: float = Field(ge=0, le=1)
    deadline: str | None = None


class StoneSummary(BaseModel):
    """Summary of a stone event for context."""
    id: str
    title: str
    start_hour: int
    start_minute: int
    end_hour: int
    end_minute: int


class DocumentContext(BaseModel):
    """Document attached to the chat request with extracted text."""
    filename: str
    extracted_text: str = Field(max_length=15000, description="Truncated to ~15k chars for API limits")


class DayContextSummary(BaseModel):
    """Summary of a day context affecting scheduling."""
    name: str
    type: str = Field(description="holiday, vacation, travel, event, personal, custom")
    work_mode: str = Field(description="none, reduced, fixed, normal")
    capacity_percent: int = Field(ge=0, le=100, default=100)
    fixed_task_description: str | None = None


class UserContext(BaseModel):
    """Context about the user's current state, sent from iOS."""
    today: str = Field(description="ISO date string")
    current_time: str | None = None
    projects: list[ProjectSummary] = []
    stones_today: list[StoneSummary] = []
    free_hours_today: float = 8.0
    document_contexts: list[DocumentContext] = Field(
        default_factory=list,
        description="Documents attached to this chat with extracted text for AI analysis"
    )
    day_contexts: list[DayContextSummary] = Field(
        default_factory=list,
        description="Day contexts (holidays, vacations, etc.) affecting today's scheduling"
    )
    recently_confirmed_actions: list[PendingAction] = Field(
        default_factory=list,
        description="Actions that were just confirmed by user (for context continuity)"
    )


# ============================================================================
# API REQUEST/RESPONSE
# ============================================================================

class ChatRequest(BaseModel):
    """Request to the /chat endpoint."""
    message: str = Field(..., min_length=1, max_length=10000)
    session_id: str | None = Field(None, pattern=r'^[a-f0-9-]{36}$')
    context: UserContext | None = None


class AgentActionLegacy(BaseModel):
    """Legacy action format for backward compatibility."""
    agent: str
    action_type: str
    description: str
    data: dict[str, Any] | None = None


class ChatResponse(BaseModel):
    """Response from the /chat endpoint with Phase 2 features."""
    message: str
    session_id: str

    # Phase 2: Pending actions for GenUI preview
    pending_actions: list[PendingAction] = []
    confirmed_actions: list[PendingAction] = []  # Actions just confirmed (for multi-task flow)
    confirmation_required: bool = False
    conversation_state: ConversationState = ConversationState.INITIAL

    # Suggestions for quick replies
    suggestions: list[str] = []

    # Legacy support
    actions: list[AgentActionLegacy] = []
    suggested_followup: str | None = None


class DailyBriefing(BaseModel):
    """Response from the /briefing endpoint."""
    greeting: str
    stones_today: list[StoneSummary] = []
    free_hours: float
    suggested_focus: str | None = None
    active_projects_summary: list[dict[str, Any]] = []
    nudge: str | None = None


class HealthResponse(BaseModel):
    """Response from the /health endpoint."""
    status: str = "ok"
    version: str = "1.0.0"


class ConfigResponse(BaseModel):
    """Response from the /config endpoint with public configuration."""
    api_url: str
    version: str = "1.0.0"


class StreamChunk(BaseModel):
    """A chunk in the SSE stream."""
    text: str | None = None
    done: bool = False
    session_id: str | None = None
    pending_actions: list[PendingAction] | None = None
    conversation_state: ConversationState | None = None


# ============================================================================
# PARSED INTENTS (Internal)
# ============================================================================

class ParsedIntent(BaseModel):
    """Internal representation of a parsed user intent."""
    intent_type: str = Field(description="schedule, plan, log, ask_guidance, confirm, refine, cancel")
    confidence: float = Field(ge=0, le=1)
    entities: dict[str, Any] = {}


class ParsedScheduleEntity(BaseModel):
    """Extracted schedule entities from natural language."""
    events: list[PendingStone] = []


class ParsedLogEntity(BaseModel):
    """Extracted work log entities from natural language."""
    logs: list[PendingTouchLog] = []
