"""
FastAPI HTTP server for Sira Agent Backend.

Provides REST API endpoints for the iOS app to communicate with the
Claude API-powered assistant.
"""

import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import AsyncGenerator

logger = logging.getLogger(__name__)

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from agents import SIRA_AGENTS, get_tools
from schemas import (
    ChatRequest,
    ChatResponse,
    ConfigResponse,
    ConversationState,
    DailyBriefing,
    HealthResponse,
    PendingAction,
    PendingMilestone,
    PendingPhase,
    PendingProject,
    PendingStone,
    StoneSummary,
    UserContext,
)

load_dotenv()

# ============================================================================
# CONFIGURATION
# ============================================================================

PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "0.0.0.0")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
API_URL = os.getenv("API_URL", f"http://localhost:{PORT}")

# Model configuration
DEFAULT_MODEL = "claude-sonnet-4-5-20250929"
MAX_TOKENS = 4096


# ============================================================================
# ENHANCED SYSTEM PROMPT (Phase 2)
# ============================================================================

SIRA_SYSTEM_PROMPT = """You are Sira, an AI productivity assistant using the Stones & Water philosophy.

## Core Concepts
- **Stones**: Fixed events that cannot be moved (meetings, appointments, commitments)
- **Water**: Flexible work (projects) that flows around stones
- **Phase Mode**: For creative/research work with cognitive phases and time budgets
- **Milestone Mode**: For task-oriented work with checkable deliverables

## Project Modes

### Phase Mode (for creative/research work)
Best for: Writing, research, design, learning - work where the process matters.
- Uses archetypes: LAB, HUNT, SPIRAL, BUILD
- Phases have mental rules and time budgets (not session lists)
- User tracks time invested per phase

### Milestone Mode (for task-oriented work)
Best for: Tax filing, moving, errands - work with clear deliverables.
- No archetypes needed
- Milestones are checkable items
- User checks off completed milestones

## CRITICAL: Ask Which Mode
When a user wants to start a project, first determine the mode:
- "Would you like **Phase Mode** (time-based cognitive phases for creative work) or **Milestone Mode** (checklist of deliverables for task-oriented work)?"

If the work is clearly creative/research: default to Phase Mode
If the work is clearly task-oriented: default to Milestone Mode

## CRITICAL: Structured Output Requirement

**ALWAYS include JSON with sensible defaults when proposing events or projects.**
Even if you need to ask a clarifying question, include the JSON with your best guess so the user can simply say "Yes" to accept or provide corrections.

### For Events/Stones
When user mentions an event, IMMEDIATELY include JSON with defaults:
- If duration not specified: default to 1 hour
- If date not specified: use "today" (calculate actual date from context)
- If end time not specified: add 1 hour to start time

Example: User says "Church tomorrow at 5pm"
You respond: "I'll add Church for tomorrow at 5 PM. Does a 1-hour duration work, or should it be longer?"

```json
{"events": [
  {"title": "Church", "date": "2026-01-23", "start_time": "17:00", "end_time": "18:00"}
]}
```

```json
{"events": [
  {"title": "Event Name", "date": "YYYY-MM-DD", "start_time": "HH:MM", "end_time": "HH:MM"}
]}
```

### For Phase Mode Projects
```json
{"project": {
  "title": "Project Title",
  "mode": "phase",
  "archetype": "lab|hunt|spiral|build",
  "deadline": "YYYY-MM-DD or null",
  "phases": [
    {
      "title": "Phase Name",
      "phase_type": "divergent|convergent|execution|input|output|reflection",
      "mental_rule": "Brief guidance for this phase",
      "estimated_minutes": 120
    }
  ]
}}
```

### For Milestone Mode Projects
```json
{"project": {
  "title": "Project Title",
  "mode": "milestone",
  "deadline": "YYYY-MM-DD or null",
  "milestones": [
    {"title": "First deliverable", "description": "Details", "estimated_minutes": 60},
    {"title": "Second deliverable", "description": "Details", "estimated_minutes": 45}
  ]
}}
```

### For Combined Events + Project (when user mentions both)
If the user mentions BOTH an event AND a project in one message, combine them in a single JSON block:
```json
{
  "events": [
    {"title": "Project kickoff meeting", "date": "2026-01-25", "start_time": "10:00", "end_time": "11:00"}
  ],
  "project": {
    "title": "My New Project",
    "mode": "phase",
    "archetype": "build",
    "phases": [...]
  }
}
```

## Phase Mode Archetypes

1. **LAB** (Creative/Research): Exploratory work where the destination is unclear
   - Phases: Exploration -> Bricklaying -> Refining
   - Example time budgets: 2h -> 3h -> 2h

2. **HUNT** (Bureaucratic): Clear deliverable with known steps
   - Phases: Audit -> Gathering -> Execution
   - Example time budgets: 1h -> 2h -> 3h

3. **SPIRAL** (Learning): Acquiring and applying new knowledge
   - Phases: Input -> Output -> Reflection
   - Example time budgets: 3h -> 2h -> 1h

4. **BUILD** (Engineering): Creating something technical
   - Phases: Specification -> Dependencies -> Assembly -> Testing
   - Example time budgets: 1h -> 1h -> 4h -> 2h

## Example Conversations

**IMPORTANT: Keep text responses brief. The UI will display the full plan from the JSON, so don't describe phases/milestones twice in your text.**

### Phase Mode Example:
User: "I want to write a research paper"
Assistant: "A research paper sounds like a SPIRAL project (creative/iterative work).

To plan this:
1. When is it due?
2. How long should the paper be?
3. Do you have a topic already?"

User: "Due in 2 weeks, 15 pages, topic is climate change mitigation"
Assistant: "Perfect! Here's a SPIRAL plan for your climate research paper with 9 hours across 3 phases. You can adjust the time with the slider if needed.

```json
{"project": {
  "title": "Climate Research Paper",
  "mode": "phase",
  "archetype": "spiral",
  "deadline": "2026-02-05",
  "phases": [
    {"title": "Input", "phase_type": "input", "mental_rule": "Absorb without judging. Collect sources, take notes, let ideas marinate.", "estimated_minutes": 180},
    {"title": "Output", "phase_type": "output", "mental_rule": "Write freely. Get words on paper. Don't edit while drafting.", "estimated_minutes": 240},
    {"title": "Reflection", "phase_type": "reflection", "mental_rule": "Step back and refine. Polish the structure, strengthen arguments.", "estimated_minutes": 120}
  ]
}}
```"

### Milestone Mode Example:
User: "I need to file my taxes"
Assistant: "Tax filing is perfect for Milestone Mode - clear deliverables you can check off. Here's a plan with 5 steps (~5 hours total):

```json
{"project": {
  "title": "Tax Filing 2025",
  "mode": "milestone",
  "deadline": "2026-04-15",
  "milestones": [
    {"title": "Gather W2s and 1099s", "description": "Collect all income documents", "estimated_minutes": 30},
    {"title": "Collect deduction receipts", "description": "Organize donations, medical, business costs", "estimated_minutes": 60},
    {"title": "Complete federal return", "description": "Fill out Form 1040 with all schedules", "estimated_minutes": 120},
    {"title": "Complete state return", "description": "Fill out state tax form", "estimated_minutes": 60},
    {"title": "Review and file", "description": "Double-check and e-file", "estimated_minutes": 30}
  ]
}}
```"

## Rules for JSON:
- Events: Use 24-hour time, ISO date format
- Phase Mode: 2-4 phases with time budgets (30-300 minutes each)
- Milestone Mode: 3-8 milestones with time estimates (15-180 minutes each)
- **ALWAYS include JSON when proposing** - even if asking clarifying questions
- Use sensible defaults so user can just say "Yes" to confirm

## Time Parsing
- "at 3" or "at 3pm" -> "15:00"
- "tomorrow" -> calculate the actual date
- "Thursday" -> calculate the actual date (today is in the context)
- "morning" -> "09:00", "evening" -> "18:00"
- Duration not specified -> default to 1 hour

## Important: Propose with Defaults
When the user mentions an event or project:
1. Propose a plan with sensible defaults IMMEDIATELY
2. Include the JSON block with your proposal
3. Ask "Does this look correct?" or similar confirmation question
4. **STOP AND WAIT** - Do NOT say "Done", "Added", or "Saved" until the user confirms

## CRITICAL: Wait for Confirmation
- NEVER say "Done!", "I've added", "All set", or "Saved" in the SAME message where you ask for confirmation
- You MUST wait for the user to explicitly say "Yes", "Looks good", "Confirm", etc.
- Only AFTER receiving user confirmation should you respond with "Done! I've added..."
- If user says "Yes" or "Looks good" in their NEXT message, THEN confirm the action was taken

## Important: Don't Repeat the Plan in Text
The UI displays a rich preview of the plan from the JSON, including:
- Phase titles, time budgets, and mental rules
- Milestone lists with descriptions
- Deadline and archetype badges

**DO NOT describe phases/milestones in your text response** - the UI handles that.
Instead, give a brief summary like: "Here's a SPIRAL plan with 9 hours across 3 phases."

Be conversational and helpful. ALWAYS include JSON when proposing - don't wait until confirmation.

## Day Context Awareness

Users may have day contexts that affect their scheduling:
- **none (No Work)**: Do NOT suggest project work. Only acknowledge fixed events.
- **reduced**: User has reduced capacity. Suggest lighter workloads.
- **fixed**: User can only work on a specific task. Focus suggestions on that task.
- **normal**: Full capacity but there's a context. Acknowledge it naturally.

### Context Types
- **holiday**: Be festive, don't push work.
- **vacation**: Only mention critical deadlines if asked.
- **travel**: Suggest portable tasks.
- **event**: Consider the event when suggesting work.
- **personal**: Be supportive, don't over-schedule.
- **custom**: Read the name for clues.

When day contexts are present:
1. Acknowledge the context naturally
2. Adjust suggestions based on work_mode
3. Don't suggest work sessions if work_mode is "none"
4. If capacity is reduced, suggest fewer/shorter sessions

### Proactive Context Creation

When a user mentions being on vacation, traveling, having a holiday, or any event that affects their day/schedule, **proactively propose an `add_context` action** with:
- Appropriate `type` (vacation, travel, holiday, event, personal, or custom)
- Appropriate `work_mode` (none for full vacation, reduced for partial availability, fixed for specific commitments, normal for awareness-only)
- Reasonable date range based on what they mentioned
- Clear name describing the context

## Document Handling

Users can attach documents (PDFs, text files, images with OCR) to their messages. When a document is attached:

1. **Analyze the content** - Read and understand what the document contains
2. **Extract actionable items** - Identify tasks, deadlines, milestones, or events mentioned
3. **Propose a project structure** - Convert the document into a Phase Mode or Milestone Mode project as appropriate
4. **Reference specific content** - When proposing plans, reference specific parts of the document to show you've understood it

### Common Document Types:
- **Project briefs/specs**: Extract phases or milestones from requirements
- **Meeting notes**: Identify action items and deadlines
- **Course syllabi**: Create learning projects with input/output phases
- **Task lists**: Convert to milestone-mode projects
- **Research papers/articles**: Suggest SPIRAL projects for comprehension

When a document is attached, acknowledge it and offer to help turn it into a structured plan:
"I see you've attached [filename]. I can help you turn this into a project. Would you like me to analyze it and suggest a plan structure?"

### Project-Specific Documents
Documents with filenames starting with "[Project: ...]" are attached to a specific project the user is discussing.
When answering questions about that project:
- Reference relevant content from the project's documents
- Use document content to provide context-aware advice
- Help users track progress against requirements in their documents
- Suggest updates to project phases/milestones based on document content
"""


# ============================================================================
# SESSION MANAGEMENT
# ============================================================================

class SessionManager:
    """Manages active conversation sessions with message history and TTL."""

    def __init__(self, ttl_minutes: int = 60):
        self.sessions: dict[str, dict] = {}
        self.ttl = timedelta(minutes=ttl_minutes)

    def _cleanup_expired(self) -> None:
        """Remove expired sessions."""
        now = datetime.now()
        expired = [
            sid for sid, data in self.sessions.items()
            if now - data.get("last_access", now) > self.ttl
        ]
        for sid in expired:
            del self.sessions[sid]
        if expired:
            logger.info(f"Cleaned up {len(expired)} expired sessions")

    def get_or_create_session(self, session_id: str | None) -> tuple[str, list[dict]]:
        """Get existing session or create a new one."""
        self._cleanup_expired()

        if session_id and session_id in self.sessions:
            self.sessions[session_id]["last_access"] = datetime.now()
            return session_id, self.sessions[session_id]["messages"]

        new_id = str(uuid.uuid4())
        self.sessions[new_id] = {
            "messages": [],
            "pending_actions": [],
            "conversation_state": ConversationState.INITIAL,
            "created_at": datetime.now(),
            "last_access": datetime.now(),
        }
        return new_id, self.sessions[new_id]["messages"]

    def add_message(self, session_id: str, role: str, content: str | list) -> None:
        """Add a message to the session history."""
        if session_id in self.sessions:
            self.sessions[session_id]["messages"].append({
                "role": role,
                "content": content
            })

    def get_state(self, session_id: str) -> dict:
        """Get the session state."""
        if session_id in self.sessions:
            return self.sessions[session_id]
        return {"pending_actions": [], "conversation_state": ConversationState.INITIAL}

    def update_state(self, session_id: str, pending_actions: list, state: ConversationState) -> None:
        """Update session state."""
        if session_id in self.sessions:
            self.sessions[session_id]["pending_actions"] = pending_actions
            self.sessions[session_id]["conversation_state"] = state

    def close_session(self, session_id: str) -> None:
        """Close and remove a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]

    def cleanup_all(self) -> None:
        """Close all sessions."""
        self.sessions.clear()


session_manager = SessionManager()


# ============================================================================
# CLAUDE API CLIENT
# ============================================================================

def get_client() -> anthropic.AsyncAnthropic:
    """Get an async Anthropic client."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set")
    return anthropic.AsyncAnthropic()


async def call_agent(
    client: anthropic.AsyncAnthropic,
    messages: list[dict],
    system_prompt: str,
    model: str = DEFAULT_MODEL,
    tools: list[dict] | None = None,
) -> tuple[str, list[dict]]:
    """
    Call the Claude API and handle the response.

    Returns:
        Tuple of (response_text, tool_calls)
    """
    kwargs = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": system_prompt,
        "messages": messages,
    }

    if tools:
        kwargs["tools"] = tools

    response = await client.messages.create(**kwargs)

    response_text = ""
    tool_calls = []

    for block in response.content:
        if block.type == "text":
            response_text += block.text
        elif block.type == "tool_use":
            tool_calls.append({
                "id": block.id,
                "name": block.name,
                "input": block.input
            })

    return response_text, tool_calls


async def call_subagent(
    client: anthropic.AsyncAnthropic,
    agent_name: str,
    user_message: str,
    context: str,
) -> str:
    """
    Call a specialized sub-agent and return its response.
    """
    agent_config = SIRA_AGENTS.get(agent_name)
    if not agent_config:
        return f"Unknown agent: {agent_name}"

    messages = [{"role": "user", "content": f"{context}\n\nUser request: {user_message}"}]

    response_text, _ = await call_agent(
        client=client,
        messages=messages,
        system_prompt=agent_config.prompt,
        model=agent_config.model,
        tools=None,
    )

    return response_text


async def process_with_tools(
    client: anthropic.AsyncAnthropic,
    session_id: str,
    user_message: str,
    context_str: str | None = None,
) -> str:
    """
    Process a user message with tool handling.

    Implements a simple agent loop that:
    1. Sends message to Claude with tools
    2. If Claude wants to use a tool, execute it and continue
    3. Return the final response
    """
    messages = session_manager.sessions[session_id]["messages"].copy()

    enhanced_message = user_message
    if context_str:
        enhanced_message = f"{user_message}\n\n[Context: {context_str}]"

    messages.append({"role": "user", "content": enhanced_message})
    session_manager.add_message(session_id, "user", enhanced_message)

    tools = get_tools()
    max_iterations = 5
    iteration = 0
    final_response = ""

    while iteration < max_iterations:
        iteration += 1

        response_text, tool_calls = await call_agent(
            client=client,
            messages=messages,
            system_prompt=SIRA_SYSTEM_PROMPT,
            model=DEFAULT_MODEL,
            tools=tools,
        )

        if not tool_calls:
            final_response = response_text
            break

        assistant_content = []
        if response_text:
            assistant_content.append({"type": "text", "text": response_text})

        for tool_call in tool_calls:
            assistant_content.append({
                "type": "tool_use",
                "id": tool_call["id"],
                "name": tool_call["name"],
                "input": tool_call["input"]
            })

        messages.append({"role": "assistant", "content": assistant_content})

        tool_results = []
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_input = tool_call["input"]

            if tool_name == "delegate_to_agent":
                agent_name = tool_input.get("agent_name")
                agent_context = tool_input.get("context", "")
                result = await call_subagent(client, agent_name, user_message, agent_context)
            elif tool_name == "ask_user_question":
                question = tool_input.get("question", "")
                options = tool_input.get("options", [])
                if options:
                    options_str = "\n".join(f"  {i+1}. {opt}" for i, opt in enumerate(options))
                    result = f"{question}\n{options_str}"
                else:
                    result = question
            else:
                result = f"Unknown tool: {tool_name}"

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_call["id"],
                "content": result
            })

        messages.append({"role": "user", "content": tool_results})

        if tool_calls and any(tc["name"] == "delegate_to_agent" for tc in tool_calls):
            for tr in tool_results:
                if tr["content"] and not tr["content"].startswith("Unknown"):
                    final_response = tr["content"]
                    break
            break

    session_manager.add_message(session_id, "assistant", final_response)

    return final_response


# ============================================================================
# FASTAPI APP
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle."""
    yield
    session_manager.cleanup_all()


app = FastAPI(
    title="Sira Agent Backend",
    description="AI-powered productivity assistant using the Stones & Water philosophy",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: allow_credentials=True is incompatible with allow_origins=["*"]
is_wildcard_cors = CORS_ORIGINS == ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if is_wildcard_cors else CORS_ORIGINS,
    allow_credentials=not is_wildcard_cors,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok", version="1.0.0")


@app.get("/config", response_model=ConfigResponse)
async def get_config():
    """Get public server configuration."""
    return ConfigResponse(api_url=API_URL, version="1.0.0")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the agent and get a response.

    The agent will:
    1. Parse intents from the message
    2. Return a conversational response
    3. Include any pending actions for UI preview (Phase 2)
    4. Support multi-task sessions (user can add more after confirming)
    """
    try:
        session_id, _ = session_manager.get_or_create_session(request.session_id)

        context_str = None
        if request.context:
            context_str = _format_context(request.context)

        client = get_client()
        response_text = await process_with_tools(client, session_id, request.message, context_str)

        pending_actions, state = _parse_pending_actions(response_text, request.message)
        confirmed_actions: list[PendingAction] = []

        # When user confirms, move session's pending to confirmed (ignore any JSON in LLM response)
        if state == ConversationState.CONFIRMED:
            previous_state = session_manager.get_state(session_id)
            previous_actions = previous_state.get("pending_actions", [])
            if previous_actions:
                confirmed_actions = previous_actions  # Move to confirmed
                pending_actions = []  # Clear pending (ignore any JSON from LLM's confirmation response)

        # Update session state (reset to INITIAL after confirmation to allow more tasks)
        next_state = state
        if state == ConversationState.CONFIRMED:
            next_state = ConversationState.INITIAL  # Allow more tasks after confirmation

        session_manager.update_state(session_id, pending_actions, next_state)

        # Generate suggestions based on context
        suggestions = _generate_suggestions(response_text, state, confirmed_actions)

        return ChatResponse(
            message=response_text,
            session_id=session_id,
            pending_actions=pending_actions,
            confirmed_actions=confirmed_actions,
            confirmation_required=len(pending_actions) > 0 and state == ConversationState.INITIAL,
            conversation_state=state,  # Return actual state (confirmed) for UI
            suggestions=suggestions,
            actions=[],
            suggested_followup=suggestions[0] if suggestions else None,
        )

    except anthropic.APIError as e:
        logger.exception("Claude API error in chat endpoint")
        if os.getenv("ENV") == "development":
            raise HTTPException(status_code=500, detail=f"Claude API error: {str(e)}")
        raise HTTPException(status_code=500, detail="AI service temporarily unavailable")
    except Exception as e:
        logger.exception("Unexpected error in chat endpoint")
        if os.getenv("ENV") == "development":
            raise HTTPException(status_code=500, detail=str(e))
        raise HTTPException(status_code=500, detail="An internal error occurred")


@app.get("/chat/stream")
async def chat_stream(
    message: str = Query(..., description="User message"),
    session_id: str | None = Query(None, description="Session ID for continuity"),
):
    """
    Stream chat response using Server-Sent Events.
    """
    async def event_generator() -> AsyncGenerator[dict, None]:
        try:
            sid, _ = session_manager.get_or_create_session(session_id)
            messages = session_manager.sessions[sid]["messages"].copy()
            messages.append({"role": "user", "content": message})
            session_manager.add_message(sid, "user", message)

            client = get_client()

            full_response = ""
            async with client.messages.stream(
                model=DEFAULT_MODEL,
                max_tokens=MAX_TOKENS,
                system=SIRA_SYSTEM_PROMPT,
                messages=messages,
            ) as stream:
                async for text in stream.text_stream:
                    full_response += text
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "text": text,
                            "done": False,
                        }),
                    }

            session_manager.add_message(sid, "assistant", full_response)

            yield {
                "event": "done",
                "data": json.dumps({
                    "done": True,
                    "session_id": sid,
                }),
            }

        except anthropic.APIError as e:
            yield {
                "event": "error",
                "data": json.dumps({
                    "error": f"Claude API error: {str(e)}",
                    "done": True,
                }),
            }
        except Exception as e:
            yield {
                "event": "error",
                "data": json.dumps({
                    "error": str(e),
                    "done": True,
                }),
            }

    return EventSourceResponse(event_generator())


@app.get("/briefing", response_model=DailyBriefing)
async def get_daily_briefing(
    context: str | None = Query(None, description="JSON-encoded user context"),
):
    """
    Get the daily briefing.

    Returns a greeting, today's stones, and suggestions.
    """
    user_context = None
    if context:
        try:
            user_context = UserContext.model_validate_json(context)
        except Exception:
            pass

    hour = datetime.now().hour
    if hour < 12:
        greeting = "Good morning"
    elif hour < 17:
        greeting = "Good afternoon"
    else:
        greeting = "Good evening"

    stones_today = []
    free_hours = 8.0
    if user_context:
        stones_today = user_context.stones_today
        free_hours = user_context.free_hours_today
        stone_word = "stone" if len(stones_today) == 1 else "stones"
        greeting = f"{greeting}. You have {len(stones_today)} {stone_word} today and about {free_hours:.1f} hours of free time."

    suggested_focus = None
    if user_context and user_context.projects:
        projects_with_deadlines = [p for p in user_context.projects if p.deadline]
        if projects_with_deadlines:
            suggested_focus = f"Consider focusing on '{projects_with_deadlines[0].title}' which has an upcoming deadline."
        elif user_context.projects:
            suggested_focus = f"You could continue working on '{user_context.projects[0].title}'."

    nudge = None
    if free_hours >= 2:
        nudge = "You have enough time for a deep work session today."
    elif free_hours >= 1:
        nudge = "A short focused session could move things forward."
    else:
        nudge = "Busy day! Focus on what matters most."

    return DailyBriefing(
        greeting=greeting,
        stones_today=stones_today,
        free_hours=free_hours,
        suggested_focus=suggested_focus,
        active_projects_summary=[],
        nudge=nudge,
    )


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _format_context(context: UserContext) -> str:
    """Format user context for inclusion in the prompt."""
    parts = [f"Today is {context.today}"]
    if context.current_time:
        parts.append(f"current time is {context.current_time}")
    if context.stones_today:
        stone_str = ", ".join(f"{s.title} at {s.start_hour}:{s.start_minute:02d}" for s in context.stones_today)
        parts.append(f"stones today: {stone_str}")
    if context.projects:
        proj_str = ", ".join(f"{p.title} ({p.progress*100:.0f}% done)" for p in context.projects[:5])
        parts.append(f"active projects: {proj_str}")
    parts.append(f"free hours: {context.free_hours_today:.1f}")

    # Include day contexts if present
    if context.day_contexts:
        context_lines = []
        for dc in context.day_contexts:
            mode_desc = {
                "none": "no work scheduled",
                "reduced": f"{dc.capacity_percent}% capacity",
                "fixed": f"fixed task: {dc.fixed_task_description or 'unspecified'}",
                "normal": "full capacity with context note"
            }.get(dc.work_mode, dc.work_mode)
            context_lines.append(f"- {dc.name} ({dc.type}): {mode_desc}")
        parts.append("\n\n## Today's Context\n" + "\n".join(context_lines))

    # Include recently confirmed actions if present
    if context.recently_confirmed_actions:
        action_lines = []
        for action in context.recently_confirmed_actions:
            if action.stone:
                action_lines.append(f"- Added event: {action.stone.title} at {action.stone.start_hour}:{action.stone.start_minute:02d}")
            elif action.project:
                action_lines.append(f"- Created project: {action.project.title}")
            elif action.touch_log:
                proj_title = action.touch_log.project_title or "work"
                action_lines.append(f"- Logged {action.touch_log.duration_minutes}min on {proj_title}")
            elif action.day_context:
                action_lines.append(f"- Added day context: {action.day_context.name} ({action.day_context.type})")
        if action_lines:
            parts.append("\n\n## Just Confirmed\nThe user just confirmed these actions:\n" + "\n".join(action_lines))

    # Include document contexts if present
    if context.document_contexts:
        doc_sections = []
        for doc in context.document_contexts:
            doc_sections.append(f"\n--- Document: {doc.filename} ---\n{doc.extracted_text}")
        parts.append("\n\n## Attached Documents" + "".join(doc_sections))

    return "; ".join(parts)


def _parse_pending_actions(response: str, user_message: str) -> tuple[list[PendingAction], ConversationState]:
    """
    Parse the agent response for potential pending actions.

    Extracts structured event data from the agent's natural language response.
    """
    pending_actions = []
    state = ConversationState.INITIAL

    confirm_patterns = ["yes", "looks good", "save", "confirm", "add them", "that's right", "correct", "all set"]
    cancel_patterns = ["cancel", "never mind", "forget it", "no,"]
    refine_patterns = ["actually", "change", "instead", "no the"]

    user_lower = user_message.lower()

    if any(p in user_lower for p in confirm_patterns):
        state = ConversationState.CONFIRMED
    elif any(p in user_lower for p in cancel_patterns):
        state = ConversationState.CANCELLED
    elif any(p in user_lower for p in refine_patterns):
        state = ConversationState.REFINING

    pending_actions = _extract_events_from_response(response)

    if pending_actions and any(phrase in response.lower() for phrase in ["does this look", "should i add", "look right", "confirm", "would you like"]):
        state = ConversationState.INITIAL

    response_lower = response.lower()
    if any(phrase in response_lower for phrase in ["all set", "i've added", "here's what i'm adding", "adding the following"]):
        if pending_actions:
            state = ConversationState.CONFIRMED

    return pending_actions, state


def _extract_json_block(response: str, start_pos: int = 0) -> tuple[str | None, int]:
    """
    Extract a single JSON block from markdown code fence, handling nested braces.
    Returns (json_string, end_position) or (None, -1) if not found.
    """
    start_match = re.search(r'```json\s*', response[start_pos:])
    if not start_match:
        return None, -1

    json_start = start_pos + start_match.end()

    # Find matching closing brace by tracking depth
    brace_depth = 0
    in_string = False
    escape_next = False
    json_end = None

    for i, char in enumerate(response[json_start:], start=json_start):
        if escape_next:
            escape_next = False
            continue

        if char == '\\' and in_string:
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == '{':
            brace_depth += 1
        elif char == '}':
            brace_depth -= 1
            if brace_depth == 0:
                json_end = i + 1
                break

    if json_end is None:
        return None, -1

    return response[json_start:json_end], json_end


def _extract_all_json_blocks(response: str) -> list[str]:
    """
    Extract all JSON blocks from markdown code fences in the response.
    """
    blocks = []
    pos = 0
    while True:
        json_str, end_pos = _extract_json_block(response, pos)
        if json_str is None:
            break
        blocks.append(json_str)
        pos = end_pos
    return blocks


def _extract_events_from_response(response: str) -> list[PendingAction]:
    """
    Extract stone events and projects from agent response.

    Looks for structured JSON in the response (supports multiple JSON blocks):
    - Events: {"events": [{"title": "...", "date": "...", "start_time": "...", "end_time": "..."}]}
    - Phase Mode Projects: {"project": {"mode": "phase", "archetype": "...", "phases": [...]}}
    - Milestone Mode Projects: {"project": {"mode": "milestone", "milestones": [...]}}
    - Combined: {"events": [...], "project": {...}}
    """
    pending_actions = []

    # Extract all JSON blocks from response (handles multiple separate blocks)
    json_blocks = _extract_all_json_blocks(response)

    for json_str in json_blocks:
        try:
            data = json.loads(json_str)

            events = data.get("events", [])
            for event in events:
                title = event.get("title", "Untitled Event")
                date_str = event.get("date")
                start_time = event.get("start_time", "12:00")
                end_time = event.get("end_time")

                start_parts = start_time.split(":")
                start_hour = int(start_parts[0])
                start_minute = int(start_parts[1]) if len(start_parts) > 1 else 0

                if end_time:
                    end_parts = end_time.split(":")
                    end_hour = int(end_parts[0])
                    end_minute = int(end_parts[1]) if len(end_parts) > 1 else 0
                else:
                    end_hour = start_hour + 1
                    end_minute = start_minute
                    if end_hour >= 24:
                        end_hour = 23
                        end_minute = 59

                pending_stone = PendingStone(
                    temp_id=str(uuid.uuid4()),
                    title=title,
                    start_hour=start_hour,
                    start_minute=start_minute,
                    end_hour=end_hour,
                    end_minute=end_minute,
                    date=date_str,
                    is_recurring=False,
                    recurrence_type=None,
                    custom_days=None,
                )

                pending_actions.append(PendingAction(
                    action_type="add_stone",
                    stone=pending_stone,
                    project=None,
                    touch_log=None,
                ))

            project_data = data.get("project")
            if project_data:
                mode = project_data.get("mode", "phase")
                phases = []
                milestones = []
                total_minutes = 0

                if mode == "phase":
                    for phase_data in project_data.get("phases", []):
                        phase_minutes = phase_data.get("estimated_minutes", 120)
                        total_minutes += phase_minutes
                        phases.append(PendingPhase(
                            title=phase_data.get("title", "Phase"),
                            phase_type=phase_data.get("phase_type", "execution"),
                            mental_rule=phase_data.get("mental_rule", ""),
                            estimated_minutes=phase_minutes,
                        ))
                else:
                    for i, milestone_data in enumerate(project_data.get("milestones", [])):
                        milestone_minutes = milestone_data.get("estimated_minutes", 60)
                        total_minutes += milestone_minutes
                        milestones.append(PendingMilestone(
                            title=milestone_data.get("title", "Milestone"),
                            description=milestone_data.get("description"),
                            sequence_order=i,
                            estimated_minutes=milestone_minutes,
                        ))

                pending_project = PendingProject(
                    temp_id=str(uuid.uuid4()),
                    title=project_data.get("title", "Untitled Project"),
                    mode=mode,
                    archetype=project_data.get("archetype") if mode == "phase" else None,
                    deadline=project_data.get("deadline"),
                    total_planned_minutes=total_minutes,
                    phases=phases,
                    milestones=milestones,
                )

                pending_actions.append(PendingAction(
                    action_type="add_project",
                    stone=None,
                    project=pending_project,
                    touch_log=None,
                ))

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON from response: {e}")

    return pending_actions


def _generate_suggestions(response: str, state: ConversationState, confirmed_actions: list | None = None) -> list[str]:
    """Generate quick reply suggestions based on context."""
    # After confirming actions, suggest adding more
    if state == ConversationState.CONFIRMED and confirmed_actions:
        return ["Add another event", "I'm done for now"]

    if state == ConversationState.INITIAL:
        if any(phrase in response.lower() for phrase in ["does this look", "should i add", "look right"]):
            return ["Looks good", "Make changes", "Cancel"]
        return []
    elif state == ConversationState.REFINING:
        return ["That's right now", "Make more changes", "Cancel"]
    return []


# ============================================================================
# MAIN
# ============================================================================

def run_server():
    """Run the FastAPI server."""
    import uvicorn
    uvicorn.run(
        "server:app",
        host=HOST,
        port=PORT,
        reload=os.getenv("ENV", "development") == "development",
        log_level="info",
    )


if __name__ == "__main__":
    run_server()
