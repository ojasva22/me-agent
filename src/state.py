"""Shared state definitions for the multi-agent system."""

from typing import Annotated, Literal, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State shared across all agents in the graph."""
    
    # Messages in the conversation
    messages: Annotated[list, add_messages]
    
    # Session ID for conversation tracking (IP-based)
    session_id: str
    
    # Which agent should handle the next step
    next_agent: str
    
    # The user's original query
    user_query: str
    
    # Job description (if provided for cover letter generation)
    job_description: str | None
    
    # Profile data loaded from grounded source
    profile_data: dict | None
    
    # Final response to return to user
    final_response: str | None


# Agent names as constants
ABOUT_ME_AGENT = "about_me"
COVER_LETTER_AGENT = "cover_letter"
SUPERVISOR = "supervisor"
END = "end"

