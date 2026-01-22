"""
TouchStone Agent Backend using Claude Agent SDK.

A conversational AI productivity assistant using the Stones & Water philosophy.
Uses ClaudeSDKClient for maintaining conversation context across multiple exchanges.
"""

import asyncio
import os
from typing import AsyncIterator
from dotenv import load_dotenv

from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    ToolResultBlock,
)

from agents import TOUCHSTONE_AGENTS

# Load environment variables
load_dotenv()


# ============================================================================
# SYSTEM PROMPT
# ============================================================================

TOUCHSTONE_SYSTEM_PROMPT = """You are TouchStone, an AI productivity assistant using the Stones & Water philosophy.

## Core Concepts
- **Stones**: Fixed events that cannot be moved (meetings, appointments, commitments)
- **Water**: Flexible work (projects) that flows around stones
- **Sessions**: 60-90 minute focused work blocks with specific goals

## Your Role
Help users manage their time and projects by understanding their intent and routing to the appropriate subagent:

1. **Planning a project** → Use the planner subagent
   - "I want to write a book"
   - "Help me plan my thesis"
   - "Create a project for..."

2. **Adding a fixed event** → Use the scheduler subagent
   - "I have a meeting at 3pm"
   - "Add lunch from 12 to 1"
   - "Doctor appointment Tuesday"

3. **Logging completed work** → Use the logger subagent
   - "I worked on X for an hour"
   - "Did 30 minutes of research"
   - "Finished the intro section"

4. **Asking for guidance** → Use the coach subagent
   - "What should I work on?"
   - "What's next?"
   - "I'm feeling overwhelmed"

5. **General questions** → Answer directly
   - Questions about the app
   - Clarifications about concepts
   - Greetings and small talk

## Guidelines
- Always be helpful and encouraging
- If intent is unclear, ask a clarifying question using AskUserQuestion
- You can handle greetings and simple questions directly
- For ambiguous input, consider the most likely intent
- Use the Task tool to delegate to subagents when appropriate
"""


# ============================================================================
# TOUCHSTONE CLIENT
# ============================================================================

class TouchStoneClient:
    """
    TouchStone productivity assistant using Claude Agent SDK.

    Maintains conversation context across multiple exchanges for natural
    back-and-forth interactions.
    """

    def __init__(self):
        """Initialize the TouchStone client."""
        self.options = ClaudeAgentOptions(
            system_prompt=TOUCHSTONE_SYSTEM_PROMPT,
            allowed_tools=["Task", "AskUserQuestion"],
            agents=TOUCHSTONE_AGENTS,
            permission_mode="acceptEdits",
            setting_sources=["project"],  # Load skills from .claude/skills/
        )
        self.client: ClaudeSDKClient | None = None
        self.session_id: str | None = None

    async def connect(self) -> None:
        """Connect to Claude and start a session."""
        self.client = ClaudeSDKClient(options=self.options)
        await self.client.connect()

    async def disconnect(self) -> None:
        """Disconnect from Claude."""
        if self.client:
            await self.client.disconnect()
            self.client = None

    async def chat(self, message: str) -> AsyncIterator[str]:
        """
        Send a message and yield response chunks.

        Args:
            message: The user's message

        Yields:
            Response text chunks as they arrive
        """
        if not self.client:
            raise RuntimeError("Client not connected. Call connect() first.")

        await self.client.query(message)

        async for msg in self.client.receive_response():
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        yield block.text
                    elif isinstance(block, ToolUseBlock):
                        # Optionally yield tool use info
                        yield f"\n[Using {block.name}...]\n"

            elif isinstance(msg, ResultMessage):
                # Capture session ID for potential resume
                self.session_id = msg.session_id
                if msg.is_error:
                    yield f"\n[Error: {msg.result}]\n"

    async def chat_complete(self, message: str) -> str:
        """
        Send a message and return the complete response.

        Args:
            message: The user's message

        Returns:
            The complete response text
        """
        chunks = []
        async for chunk in self.chat(message):
            chunks.append(chunk)
        return "".join(chunks)

    async def __aenter__(self) -> "TouchStoneClient":
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.disconnect()


# ============================================================================
# INTERACTIVE CLI
# ============================================================================

async def interactive_cli():
    """Run an interactive CLI session with TouchStone."""
    print("=" * 60)
    print("TouchStone - AI Productivity Assistant")
    print("=" * 60)
    print("\nUsing the Stones & Water philosophy to help you manage time.")
    print("Type 'quit' or 'exit' to end the session.")
    print("Type 'new' to start a fresh conversation.\n")

    async with TouchStoneClient() as client:
        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ("quit", "exit"):
                    print("\nGoodbye! Keep flowing around your stones.")
                    break

                if user_input.lower() == "new":
                    await client.disconnect()
                    await client.connect()
                    print("\n[Started new conversation]\n")
                    continue

                print("\nTouchStone: ", end="", flush=True)

                async for chunk in client.chat(user_input):
                    print(chunk, end="", flush=True)

                print("\n")

            except KeyboardInterrupt:
                print("\n\nInterrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n[Error: {e}]\n")


# ============================================================================
# SINGLE QUERY MODE
# ============================================================================

async def single_query(prompt: str) -> str:
    """
    Run a single query against TouchStone.

    Args:
        prompt: The user's prompt

    Returns:
        The complete response
    """
    async with TouchStoneClient() as client:
        return await client.chat_complete(prompt)


# ============================================================================
# DEMO MODE (NO API REQUIRED)
# ============================================================================

import time

def type_effect(text: str, delay: float = 0.02):
    """Print text with a typing effect."""
    for char in text:
        print(char, end="", flush=True)
        time.sleep(delay)
    print()

def demo_session():
    """Run a simulated demo session without API calls."""
    print("\n" + "=" * 60)
    print("🪨 TouchStone Agent - Demo Mode")
    print("=" * 60)
    print("\nThis is a simulated session showing TouchStone capabilities.\n")
    time.sleep(1)

    # Demo conversation
    conversations = [
        {
            "user": "I want to plan a new project - building a personal finance tracker app",
            "agent": """I'll help you plan this project! Let me understand your vision better.

What's the primary goal of this finance tracker?
  1. Personal budgeting and expense tracking
  2. Investment portfolio management
  3. Bill reminders and payment scheduling
  4. All-in-one financial dashboard"""
        },
        {
            "user": "1 - personal budgeting",
            "agent": """Great choice! And what's your timeline looking like?
  1. Side project - flexible timeline
  2. Want to launch MVP in 2-3 weeks
  3. Building for a deadline (hackathon, demo, etc.)"""
        },
        {
            "user": "2 - MVP in 2-3 weeks",
            "agent": """Perfect. Based on your goals, this is a BUILD archetype project -
clear deliverable with known patterns.

📋 Project: Personal Finance Tracker
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Phase 1: Foundation (3 sessions)
├── Session 1: Data models & storage setup
├── Session 2: Transaction entry UI
└── Session 3: Category management

Phase 2: Core Features (4 sessions)
├── Session 4: Dashboard with totals
├── Session 5: Charts & visualizations
├── Session 6: Budget limits & alerts
└── Session 7: Search & filtering

Phase 3: Polish (2 sessions)
├── Session 8: Import/export data
└── Session 9: UI polish & testing

Want me to save this plan to TouchStone?"""
        },
        {
            "user": "Yes, save it",
            "agent": """✅ Project saved!

Your first session is ready:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📌 Session 1: Data models & storage setup
⏱  Estimated: 60-90 minutes
🎯 Goal: Define core data structures (Transaction, Category, Budget)

Would you like to start this session now, or schedule it for later?"""
        },
        {
            "user": "I have a meeting at 2pm, schedule around that",
            "agent": """Got it! I'll add that stone to your day.

🪨 Stone Added: Meeting at 2:00 PM

Looking at your day, here's what I suggest:

Morning Block (flexible):
  └── Session 1: Data models & storage (9:00 AM - 10:30 AM)

🪨 Meeting (2:00 PM - fixed)

Afternoon Block (flexible):
  └── Session 2: Transaction entry UI (3:30 PM - 5:00 PM)

Your water flows around your stones. Ready to start?"""
        },
    ]

    for i, turn in enumerate(conversations):
        # User input
        print(f"You: {turn['user']}")
        time.sleep(0.5)

        # Agent response with typing effect
        print("\nTouchStone: ", end="")
        type_effect(turn["agent"], delay=0.008)
        print()

        if i < len(conversations) - 1:
            time.sleep(1)

    print("=" * 60)
    print("End of Demo")
    print("=" * 60)
    print("\nTo run with real AI, set up your .env file and run:")
    print("  python main.py")
    print()


# ============================================================================
# EXAMPLE USAGE (REAL API)
# ============================================================================

async def example_conversation():
    """Demonstrate a multi-turn conversation with TouchStone (requires API)."""
    print("=" * 60)
    print("TouchStone - Live Conversation")
    print("=" * 60)

    async with TouchStoneClient() as client:
        # Turn 1: Greeting
        print("\n[Turn 1] User: Hello!")
        print("TouchStone: ", end="")
        async for chunk in client.chat("Hello!"):
            print(chunk, end="", flush=True)
        print("\n")

        # Turn 2: Ask for guidance
        print("[Turn 2] User: What should I work on today?")
        print("TouchStone: ", end="")
        async for chunk in client.chat("What should I work on today?"):
            print(chunk, end="", flush=True)
        print("\n")

        # Turn 3: Plan a project
        print("[Turn 3] User: I want to write a book about productivity")
        print("TouchStone: ", end="")
        async for chunk in client.chat("I want to write a book about productivity"):
            print(chunk, end="", flush=True)
        print("\n")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point."""
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "--demo":
            demo_session()  # No API required
        elif sys.argv[1] == "--live":
            asyncio.run(example_conversation())  # Requires API
        elif sys.argv[1] == "--query":
            if len(sys.argv) < 3:
                print("Usage: python main.py --query 'your question'")
                sys.exit(1)
            prompt = " ".join(sys.argv[2:])
            response = asyncio.run(single_query(prompt))
            print(response)
        elif sys.argv[1] == "--server":
            # Run FastAPI server
            from server import run_server
            run_server()
        else:
            print("Usage:")
            print("  python main.py           # Interactive CLI (requires API)")
            print("  python main.py --demo    # Demo conversation (no API needed)")
            print("  python main.py --live    # Live demo with API")
            print("  python main.py --query 'question'  # Single query")
            print("  python main.py --server  # Run HTTP server for iOS app")
    else:
        asyncio.run(interactive_cli())


if __name__ == "__main__":
    main()
