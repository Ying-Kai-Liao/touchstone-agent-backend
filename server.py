"""
FastAPI HTTP server for TouchStone Agent Backend.

Provides REST API endpoints for the iOS app to communicate with the
Claude Agent SDK-powered assistant.
"""

import asyncio
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
)

from agents import TOUCHSTONE_AGENTS
from schemas import (
    ChatRequest,
    ChatResponse,
    ConversationState,
    DailyBriefing,
    HealthResponse,
    PendingAction,
    PendingMilestone,
    PendingPhase,
    PendingProject,
    PendingStone,
    StoneSummary,
    StreamChunk,
    UserContext,
)

# Load environment variables
load_dotenv()


# ============================================================================
# ENHANCED SYSTEM PROMPT (Phase 2)
# ============================================================================

TOUCHSTONE_SYSTEM_PROMPT = """You are TouchStone, an AI productivity assistant using the Stones & Water philosophy.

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

## Phase Mode Archetypes

1. **LAB** (Creative/Research): Exploratory work where the destination is unclear
   - Phases: Exploration → Bricklaying → Refining
   - Example time budgets: 2h → 3h → 2h

2. **HUNT** (Bureaucratic): Clear deliverable with known steps
   - Phases: Audit → Gathering → Execution
   - Example time budgets: 1h → 2h → 3h

3. **SPIRAL** (Learning): Acquiring and applying new knowledge
   - Phases: Input → Output → Reflection
   - Example time budgets: 3h → 2h → 1h

4. **BUILD** (Engineering): Creating something technical
   - Phases: Specification → Dependencies → Assembly → Testing
   - Example time budgets: 1h → 1h → 4h → 2h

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
- "at 3" or "at 3pm" → "15:00"
- "tomorrow" → calculate the actual date
- "Thursday" → calculate the actual date (today is in the context)
- "morning" → "09:00", "evening" → "18:00"
- Duration not specified → default to 1 hour

## Important: Propose with Defaults
When the user mentions an event or project:
1. Propose a plan with sensible defaults IMMEDIATELY
2. Include the JSON block with your proposal
3. Ask any clarifying questions AFTER showing the JSON
4. If user says "Yes" or "Looks good", they're accepting the proposal as-is

## Important: Don't Repeat the Plan in Text
The UI displays a rich preview of the plan from the JSON, including:
- Phase titles, time budgets, and mental rules
- Milestone lists with descriptions
- Deadline and archetype badges

**DO NOT describe phases/milestones in your text response** - the UI handles that.
Instead, give a brief summary like: "Here's a SPIRAL plan with 9 hours across 3 phases."

Be conversational and helpful. ALWAYS include JSON when proposing - don't wait until confirmation.
"""


# ============================================================================
# SESSION MANAGEMENT
# ============================================================================

class SessionManager:
    """Manages active Claude SDK sessions."""

    def __init__(self):
        self.sessions: dict[str, ClaudeSDKClient] = {}
        self.session_state: dict[str, dict] = {}  # Track pending actions per session

    async def get_or_create_session(self, session_id: str | None) -> tuple[str, ClaudeSDKClient]:
        """Get existing session or create a new one."""
        if session_id and session_id in self.sessions:
            return session_id, self.sessions[session_id]

        # Create new session
        new_id = str(uuid.uuid4())
        options = ClaudeAgentOptions(
            system_prompt=TOUCHSTONE_SYSTEM_PROMPT,
            allowed_tools=["Task", "AskUserQuestion"],
            agents=TOUCHSTONE_AGENTS,
            permission_mode="acceptEdits",
        )
        client = ClaudeSDKClient(options=options)
        await client.connect()

        self.sessions[new_id] = client
        self.session_state[new_id] = {
            "pending_actions": [],
            "conversation_state": ConversationState.INITIAL,
        }
        return new_id, client

    async def close_session(self, session_id: str):
        """Close and remove a session."""
        if session_id in self.sessions:
            await self.sessions[session_id].disconnect()
            del self.sessions[session_id]
        if session_id in self.session_state:
            del self.session_state[session_id]

    async def cleanup_all(self):
        """Close all sessions."""
        for session_id in list(self.sessions.keys()):
            await self.close_session(session_id)


# Global session manager
session_manager = SessionManager()


# ============================================================================
# FASTAPI APP
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle."""
    yield
    # Cleanup on shutdown
    await session_manager.cleanup_all()


app = FastAPI(
    title="TouchStone Agent Backend",
    description="AI-powered productivity assistant using the Stones & Water philosophy",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for iOS app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this
    allow_credentials=True,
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


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the agent and get a response.

    The agent will:
    1. Parse intents from the message
    2. Return a conversational response
    3. Include any pending actions for UI preview (Phase 2)
    """
    try:
        session_id, client = await session_manager.get_or_create_session(request.session_id)

        # Add context to the message if provided
        enhanced_message = request.message
        if request.context:
            context_str = _format_context(request.context)
            enhanced_message = f"{request.message}\n\n[Context: {context_str}]"

        # Send query to Claude
        await client.query(enhanced_message)

        # Collect response
        response_text = ""
        async for msg in client.receive_response():
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        response_text += block.text
                    elif isinstance(block, ToolUseBlock):
                        # Tool use is handled by the SDK
                        pass
            elif isinstance(msg, ResultMessage):
                if msg.is_error:
                    raise HTTPException(status_code=500, detail=f"Agent error: {msg.result}")

        # Parse response for pending actions (Phase 2)
        print(f"DEBUG SERVER: User message: {request.message}")
        print(f"DEBUG SERVER: Agent response: {response_text[:500]}...")
        pending_actions, state = _parse_pending_actions(response_text, request.message)
        print(f"DEBUG SERVER: Parsed {len(pending_actions)} pending actions, state={state}")

        # When user confirms, preserve the previously stored pending actions
        # (the confirmation response won't have JSON, but we still need the actions)
        if state == ConversationState.CONFIRMED and not pending_actions:
            previous_actions = session_manager.session_state[session_id].get("pending_actions", [])
            if previous_actions:
                pending_actions = previous_actions
                print(f"DEBUG SERVER: Using {len(pending_actions)} previously stored pending actions for confirmation")

        # Update session state
        session_manager.session_state[session_id]["pending_actions"] = pending_actions
        session_manager.session_state[session_id]["conversation_state"] = state

        # Generate suggestions based on context
        suggestions = _generate_suggestions(response_text, state)

        return ChatResponse(
            message=response_text,
            session_id=session_id,
            pending_actions=pending_actions,
            confirmation_required=len(pending_actions) > 0 and state == ConversationState.INITIAL,
            conversation_state=state,
            suggestions=suggestions,
            actions=[],  # Legacy field
            suggested_followup=suggestions[0] if suggestions else None,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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
            sid, client = await session_manager.get_or_create_session(session_id)

            await client.query(message)

            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        if isinstance(block, TextBlock):
                            yield {
                                "event": "message",
                                "data": json.dumps({
                                    "text": block.text,
                                    "done": False,
                                }),
                            }
                        elif isinstance(block, ToolUseBlock):
                            yield {
                                "event": "tool",
                                "data": json.dumps({
                                    "text": f"[Using {block.name}...]",
                                    "done": False,
                                }),
                            }
                elif isinstance(msg, ResultMessage):
                    yield {
                        "event": "done",
                        "data": json.dumps({
                            "done": True,
                            "session_id": sid,
                        }),
                    }
                    break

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
    # Parse context if provided
    user_context = None
    if context:
        try:
            user_context = UserContext.model_validate_json(context)
        except Exception:
            pass

    # Generate briefing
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
        greeting = f"{greeting}. You have {len(stones_today)} stone{'s' if len(stones_today) != 1 else ''} today and about {free_hours:.1f} hours of free time."

    # Suggest focus based on context
    suggested_focus = None
    if user_context and user_context.projects:
        # Find project with highest pressure (closest deadline, least progress)
        projects_with_deadlines = [p for p in user_context.projects if p.deadline]
        if projects_with_deadlines:
            suggested_focus = f"Consider focusing on '{projects_with_deadlines[0].title}' which has an upcoming deadline."
        elif user_context.projects:
            suggested_focus = f"You could continue working on '{user_context.projects[0].title}'."

    # Generate nudge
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
    return "; ".join(parts)


def _parse_pending_actions(response: str, user_message: str) -> tuple[list[PendingAction], ConversationState]:
    """
    Parse the agent response for potential pending actions.

    Extracts structured event data from the agent's natural language response.
    """
    pending_actions = []
    state = ConversationState.INITIAL

    # Check for confirmation indicators in user message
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

    # Parse events from response text
    # Look for patterns like "Event Name: 10:00 AM - 11:00 AM" or "- Event at 3pm"
    pending_actions = _extract_events_from_response(response)

    # If we found events and the response asks for confirmation
    if pending_actions and any(phrase in response.lower() for phrase in ["does this look", "should i add", "look right", "confirm", "would you like"]):
        state = ConversationState.INITIAL  # Waiting for confirmation

    # If response says "all set" or similar confirmation phrases, mark as confirmed
    response_lower = response.lower()
    if any(phrase in response_lower for phrase in ["all set", "i've added", "here's what i'm adding", "adding the following"]):
        # If the agent is confirming it added things, set state to confirmed
        if pending_actions:
            state = ConversationState.CONFIRMED

    return pending_actions, state


def _extract_events_from_response(response: str) -> list[PendingAction]:
    """
    Extract stone events and projects from agent response.

    Looks for structured JSON in the response:
    - Events: {"events": [{"title": "...", "date": "...", "start_time": "...", "end_time": "..."}]}
    - Phase Mode Projects: {"project": {"mode": "phase", "archetype": "...", "phases": [...]}}
    - Milestone Mode Projects: {"project": {"mode": "milestone", "milestones": [...]}}
    """
    import uuid
    import json as json_module

    pending_actions = []

    # Try to find JSON block in the response
    json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)

    if json_match:
        try:
            data = json_module.loads(json_match.group(1))

            # Handle events
            events = data.get("events", [])
            for event in events:
                title = event.get("title", "Untitled Event")
                date_str = event.get("date")
                start_time = event.get("start_time", "12:00")
                end_time = event.get("end_time")

                # Parse start time
                start_parts = start_time.split(":")
                start_hour = int(start_parts[0])
                start_minute = int(start_parts[1]) if len(start_parts) > 1 else 0

                # Parse end time (default to 1 hour after start)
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
                print(f"DEBUG SERVER: Extracted event from JSON: {title} on {date_str} at {start_hour}:{start_minute:02d}")

            # Handle project
            project_data = data.get("project")
            if project_data:
                mode = project_data.get("mode", "phase")
                phases = []
                milestones = []
                total_minutes = 0

                if mode == "phase":
                    # Phase Mode: phases with time budgets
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
                    # Milestone Mode: checkable deliverables with time estimates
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
                if mode == "phase":
                    print(f"DEBUG SERVER: Extracted phase-mode project: {pending_project.title} ({pending_project.archetype}) with {len(phases)} phases, {total_minutes} minutes total")
                else:
                    print(f"DEBUG SERVER: Extracted milestone-mode project: {pending_project.title} with {len(milestones)} milestones, {total_minutes} minutes total")

        except json_module.JSONDecodeError as e:
            print(f"DEBUG SERVER: Failed to parse JSON: {e}")

    if not pending_actions:
        print("DEBUG SERVER: No JSON found, no events/projects extracted")

    return pending_actions


def _generate_suggestions(response: str, state: ConversationState) -> list[str]:
    """Generate quick reply suggestions based on context."""
    if state == ConversationState.INITIAL:
        # Check if waiting for confirmation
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
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    run_server()
