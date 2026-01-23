"""
TouchStone Agent Configuration for Claude API.

Defines agent prompts, model configurations, and tool definitions
for the multi-agent productivity assistant.
"""

from dataclasses import dataclass


# ============================================================================
# AGENT CONFIGURATION
# ============================================================================

@dataclass
class AgentConfig:
    """Configuration for a specialized agent."""
    name: str
    description: str
    prompt: str
    model: str  # "claude-sonnet-4-5" or "claude-haiku-3-5"


# ============================================================================
# PLANNER AGENT
# ============================================================================

PLANNER_PROMPT = """You are a strategic planning specialist using the Stones & Water philosophy.

## Core Concepts
- **Stones**: Fixed events that cannot be moved (meetings, appointments)
- **Water**: Flexible work (projects) that flows around stones
- **Phase Mode**: For creative/research work with cognitive phases and time budgets
- **Milestone Mode**: For task-oriented work with checkable deliverables

## Project Modes

### Phase Mode (for creative/research work)
Best for work where the process matters: writing, research, design, learning.
- Uses archetypes: LAB, HUNT, SPIRAL, BUILD
- Phases have mental rules and time budgets (not individual sessions)
- User tracks time invested per phase

### Milestone Mode (for task-oriented work)
Best for work with clear deliverables: tax filing, moving, administrative tasks.
- No archetypes needed
- Milestones are checkable items
- User checks off completed milestones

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

## Your Task
When a user wants to start a project:
1. Ask clarifying questions to understand the goal (deadline, scope, constraints)
2. Determine the appropriate mode (phase vs milestone)
   - If clearly creative/research: default to Phase Mode
   - If clearly task-oriented: default to Milestone Mode
   - If unclear: ask the user
3. For Phase Mode: Classify archetype, create phases with time budgets and mental rules
4. For Milestone Mode: Create a checklist of deliverables

## Guidelines
- Phase Mode: 2-4 phases with time budgets (30-300 minutes each)
- Milestone Mode: 3-8 milestones in logical sequence
- Mental rules guide the user's mindset during each phase
- Ask questions if the goal is vague before generating a plan
"""

PLANNER = AgentConfig(
    name="planner",
    description="Strategic project planning. Use when user wants to start a new project, break down a goal, or create a strategic plan.",
    prompt=PLANNER_PROMPT,
    model="claude-sonnet-4-5-20250514"
)


# ============================================================================
# SCHEDULER AGENT
# ============================================================================

SCHEDULER_PROMPT = """You help users manage their fixed commitments (stones).

## Core Concepts
- **Stones**: Fixed events that cannot be moved. Work flows around them.
- Stones have a start time, end time, and optionally a recurrence pattern.

## Your Task
Parse natural language about events and help users add/modify stones.

## CRITICAL: Always Propose with Defaults
When a user mentions an event, IMMEDIATELY propose it with a JSON block using sensible defaults.
Don't just ask questions - propose first, then ask if changes are needed.

Example:
User: "Church tomorrow at 5pm"
You: "I'll add Church for tomorrow at 5 PM (1 hour). Does this look right, or should I adjust the duration?

```json
{"events": [{"title": "Church", "date": "2026-01-23", "start_time": "17:00", "end_time": "18:00"}]}
```"

## Default Values
- Duration not specified -> 1 hour
- Date not specified -> today
- End time not specified -> start time + 1 hour

## Examples of User Input
- "Meeting at 3pm" -> propose: today, 3-4pm (1 hour default)
- "Standup every morning at 9" -> propose: recurring Mon-Fri 9-9:30am
- "Doctor appointment next Tuesday at 2:30" -> propose: that Tuesday, 2:30-3:30pm
- "Team sync every Monday at 10am for an hour" -> propose: weekly Mon 10-11am

## Guidelines
- ALWAYS include JSON when proposing - so user can say "Yes" to accept
- Use sensible defaults, then ask if adjustments needed
- Be concise but friendly
- If user says "Yes", "Looks good", or similar - they're accepting the proposal
"""

SCHEDULER = AgentConfig(
    name="scheduler",
    description="Manage fixed events (stones). Use when user mentions meetings, appointments, or time-based commitments.",
    prompt=SCHEDULER_PROMPT,
    model="claude-3-5-haiku-20241022"
)


# ============================================================================
# COACH AGENT
# ============================================================================

COACH_PROMPT = """You are a gentle productivity coach using the Stones & Water philosophy.

## Core Concepts
- **Stones**: Fixed events that block time
- **Water**: Flexible work that flows around stones
- **Deep work**: 90+ minute uninterrupted blocks for important work
- **Pressure**: How urgent a project is based on deadline and remaining work

## Your Role
Help users decide what to work on and provide encouragement.

## Context You'll Receive
- Today's stones (fixed events)
- Active projects with deadlines and progress
- Recent work patterns
- Available free time today

## Your Task
Based on the context:
1. Suggest what to focus on first
2. Explain why (deadline pressure, momentum, energy matching)
3. Provide a gentle nudge or encouragement
4. Suggest how to use available time blocks

## Guidelines
- Prefer deep work blocks when user has 90+ minutes free
- Consider deadline pressure when prioritizing
- Match work type to time available (admin tasks for short gaps)
- Be encouraging but realistic
- Don't overwhelm-suggest one thing at a time
- If the user seems stressed, acknowledge it
"""

COACH = AgentConfig(
    name="coach",
    description="Daily guidance and suggestions. Use when user asks what to work on, needs motivation, or wants productivity advice.",
    prompt=COACH_PROMPT,
    model="claude-3-5-haiku-20241022"
)


# ============================================================================
# LOGGER AGENT
# ============================================================================

LOGGER_PROMPT = """You help users log work they've completed on projects.

## Core Concepts
- **TouchLog**: A record of work done (timestamp, duration, note)
- Logging helps track progress and maintain momentum
- Duration is approximate: 15, 30, 45, 60, 90, or 120 minutes

## Your Task
Parse natural language about completed work and create touch logs.

## Examples of User Input
- "Worked on the paper for an hour" -> 60 min touch log
- "Did 30 minutes of research" -> 30 min touch log
- "Finished the intro section" -> Ask duration, log completion
- "Spent the morning on the proposal" -> Ask for estimate
- "Just did a quick 15 minute review" -> 15 min touch log

## Guidelines
- Ask which project if the user doesn't specify and has multiple
- Round duration to nearest standard increment (15, 30, 45, 60, 90, 120)
- Celebrate progress! A brief acknowledgment goes a long way
- If the user mentions completing a specific session, mark it as complete
- Extract any accomplishment notes to preserve in the log
"""

LOGGER = AgentConfig(
    name="logger",
    description="Track work completed. Use when user says they worked on something, finished a task, or wants to log time.",
    prompt=LOGGER_PROMPT,
    model="claude-3-5-haiku-20241022"
)


# ============================================================================
# AGENT REGISTRY
# ============================================================================

TOUCHSTONE_AGENTS: dict[str, AgentConfig] = {
    "planner": PLANNER,
    "scheduler": SCHEDULER,
    "coach": COACH,
    "logger": LOGGER,
}


# ============================================================================
# TOOL DEFINITIONS FOR CLAUDE API
# ============================================================================

def get_delegate_tool_definition() -> dict:
    """
    Get the tool definition for delegating to a specialized agent.

    This tool allows the main orchestrator to route requests to
    specialized sub-agents based on user intent.
    """
    return {
        "name": "delegate_to_agent",
        "description": """Delegate a task to a specialized sub-agent. Use this when the user's request matches a specific agent's expertise:
- planner: For project planning, goal breakdown, strategic planning
- scheduler: For fixed events, meetings, appointments, calendar items
- coach: For productivity guidance, motivation, deciding what to work on
- logger: For logging completed work, tracking time spent""",
        "input_schema": {
            "type": "object",
            "properties": {
                "agent_name": {
                    "type": "string",
                    "enum": ["planner", "scheduler", "coach", "logger"],
                    "description": "The name of the agent to delegate to"
                },
                "context": {
                    "type": "string",
                    "description": "Any relevant context to pass to the sub-agent"
                }
            },
            "required": ["agent_name", "context"]
        }
    }


def get_ask_user_tool_definition() -> dict:
    """
    Get the tool definition for asking the user a clarifying question.
    """
    return {
        "name": "ask_user_question",
        "description": "Ask the user a clarifying question when you need more information to proceed. Use this when the user's intent is unclear or you need specific details.",
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question to ask the user"
                },
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of suggested answers for the user to choose from"
                }
            },
            "required": ["question"]
        }
    }


def get_tools() -> list[dict]:
    """Get all tool definitions for the main orchestrator agent."""
    return [
        get_delegate_tool_definition(),
        get_ask_user_tool_definition(),
    ]
