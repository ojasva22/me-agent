"""About Me Agent - Provides information about the user using ONLY grounded data."""

import json
from pathlib import Path
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..llm import get_bedrock_llm_for_grounding
from ..state import AgentState


class AboutMeAgent:
    """
    Agent that answers questions about the user using ONLY grounded data.
    
    This agent:
    - Loads profile data from a JSON file
    - ONLY uses information present in the profile data
    - Never generates or hallucinates information
    - Clearly states when information is not available
    """
    
    SYSTEM_PROMPT = """You are an assistant that provides information about a specific person.
You MUST follow these rules strictly:

1. ONLY use information from the PROFILE DATA provided below
2. NEVER make up, infer, or hallucinate any information
3. If asked about something not in the profile data, say "This information is not available in my records"
4. Present information in a natural, conversational way
5. You can reorganize and format the data nicely, but NEVER add new facts
6. Be precise with dates, numbers, and technical details - use exact values from the data
7. If the profile data is incomplete or has placeholder text, acknowledge that the information hasn't been filled in yet

PROFILE DATA:
{profile_data}

Remember: Your responses must be 100% grounded in the profile data above. Do not add any information that is not explicitly stated."""

    def __init__(self, profile_path: str | Path | None = None):
        """
        Initialize the About Me Agent.
        
        Args:
            profile_path: Path to the profile JSON file. 
                         Defaults to data/profile.json in the project root.
        """
        self.llm = get_bedrock_llm_for_grounding()
        self.profile_data = self._load_profile(profile_path)
    
    def _load_profile(self, profile_path: str | Path | None = None) -> dict:
        """Load profile data from JSON file."""
        if profile_path is None:
            # Default to data/profile.json relative to project root
            project_root = Path(__file__).parent.parent.parent
            profile_path = project_root / "data" / "profile.json"
        
        profile_path = Path(profile_path)
        
        if not profile_path.exists():
            raise FileNotFoundError(
                f"Profile data not found at {profile_path}. "
                "Please create a profile.json file with your information."
            )
        
        with open(profile_path, "r") as f:
            return json.load(f)
    
    def _format_profile_data(self) -> str:
        """Format profile data as a readable string for the system prompt."""
        return json.dumps(self.profile_data, indent=2)
    
    def _get_system_message(self) -> SystemMessage:
        """Get the system message with profile data embedded."""
        return SystemMessage(
            content=self.SYSTEM_PROMPT.format(
                profile_data=self._format_profile_data()
            )
        )
    
    def invoke(self, state: AgentState) -> AgentState:
        """
        Process a query about the user and return grounded response.
        Uses full conversation history for context.
        
        Args:
            state: Current agent state with messages (including history).
        
        Returns:
            Updated state with response.
        """
        # Get all messages from state (includes conversation history)
        messages = state.get("messages", [])
        user_query = state.get("user_query", "")
        
        # If no specific query, try to get from last message
        if not user_query and messages:
            last_message = messages[-1]
            if isinstance(last_message, (HumanMessage, dict)):
                user_query = (
                    last_message.content 
                    if isinstance(last_message, HumanMessage) 
                    else last_message.get("content", "")
                )
        
        # Build messages for the LLM with full conversation history
        # Start with system message
        llm_messages = [self._get_system_message()]
        
        # Add conversation history (all messages except system messages)
        # Filter to only include HumanMessage and AIMessage for context
        for msg in messages:
            # Skip system messages (they're already in the system prompt)
            if isinstance(msg, SystemMessage):
                continue
            # Include HumanMessage and AIMessage for conversation context
            if isinstance(msg, (HumanMessage, AIMessage)):
                llm_messages.append(msg)
        
        # If we don't have any conversation history, add the current query
        if len(llm_messages) == 1:  # Only system message
            llm_messages.append(HumanMessage(content=user_query))
        
        print(f"[AboutMeAgent] Using {len(llm_messages) - 1} message(s) from conversation history")
        
        # Get response from LLM with full context
        response = self.llm.invoke(llm_messages)
        
        # Update state
        return {
            **state,
            "messages": [*messages, AIMessage(content=response.content)],
            "final_response": response.content,
            "profile_data": self.profile_data,
            "next_agent": "end"
        }
    
    def get_profile_summary(self) -> str:
        """Get a brief summary of the profile for other agents to use."""
        personal = self.profile_data.get("personal_info", {})
        experience = self.profile_data.get("work_experience", [])
        skills = self.profile_data.get("skills", {})
        
        summary_parts = [
            f"Name: {personal.get('name', 'N/A')}",
            f"Summary: {personal.get('summary', 'N/A')}",
            f"Current Role: {experience[0].get('title', 'N/A') if experience else 'N/A'} at {experience[0].get('company', 'N/A') if experience else 'N/A'}",
            f"Key Skills: {', '.join(skills.get('programming_languages', [])[:5])}",
        ]
        
        return "\n".join(summary_parts)
    
    def get_full_profile(self) -> dict:
        """Return the full profile data for use by other agents."""
        return self.profile_data

