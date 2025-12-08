"""About Me Agent - Provides information about the user using ONLY grounded data."""

import json
import time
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
        
        Raises:
            FileNotFoundError: If profile file doesn't exist
            json.JSONDecodeError: If profile file is invalid JSON
            Exception: If LLM initialization fails
        """
        print(f"[AboutMeAgent] Initializing About Me Agent...")
        init_start = time.time()
        
        try:
            print(f"[AboutMeAgent] Initializing LLM...")
            llm_start = time.time()
            self.llm = get_bedrock_llm_for_grounding()
            print(f"[AboutMeAgent] ✓ LLM initialized in {time.time() - llm_start:.2f}s")
        except Exception as e:
            print(f"[AboutMeAgent] ✗ Failed to initialize LLM: {str(e)}")
            raise Exception(f"Failed to initialize Bedrock LLM for AboutMeAgent: {str(e)}") from e
        
        try:
            print(f"[AboutMeAgent] Loading profile data...")
            profile_start = time.time()
            self.profile_data = self._load_profile(profile_path)
            print(f"[AboutMeAgent] ✓ Profile loaded in {time.time() - profile_start:.2f}s")
            print(f"[AboutMeAgent]   Profile keys: {list(self.profile_data.keys())}")
        except FileNotFoundError as e:
            print(f"[AboutMeAgent] ✗ Profile file not found: {str(e)}")
            raise
        except json.JSONDecodeError as e:
            print(f"[AboutMeAgent] ✗ Invalid JSON in profile file: {str(e)}")
            raise Exception(f"Profile file contains invalid JSON: {str(e)}") from e
        except Exception as e:
            print(f"[AboutMeAgent] ✗ Error loading profile: {str(e)}")
            raise Exception(f"Failed to load profile data: {str(e)}") from e
        
        init_duration = time.time() - init_start
        print(f"[AboutMeAgent] ✓ About Me Agent initialized in {init_duration:.2f}s")
    
    def _load_profile(self, profile_path: str | Path | None = None) -> dict:
        """
        Load profile data from JSON file.
        
        Args:
            profile_path: Path to the profile JSON file.
        
        Returns:
            dict: Profile data loaded from JSON file.
        
        Raises:
            FileNotFoundError: If profile file doesn't exist
            json.JSONDecodeError: If profile file is invalid JSON
            PermissionError: If file cannot be read
        """
        # If no path given, try multiple default locations
        if profile_path is None:
            # Try Lambda path first, then local path
            possible_paths = [
                "/var/task/data/profile.json",  # Lambda path
                "data/profile.json",  # Local development path
                Path(__file__).parent.parent.parent / "data" / "profile.json"  # Relative to source
            ]
            
            for path in possible_paths:
                path_obj = Path(path)
                if path_obj.exists():
                    profile_path = path_obj
                    print(f"[AboutMeAgent] Found profile at: {profile_path}")
                    break
            else:
                # None of the default paths exist
                error_msg = f"Profile file not found in any default location: {possible_paths}"
                print(f"[AboutMeAgent] ✗ {error_msg}")
                raise FileNotFoundError(error_msg)
        else:
            profile_path = Path(profile_path)
        
        print(f"[AboutMeAgent] Loading profile from: {profile_path}")
        
        if not profile_path.exists():
            error_msg = f"Profile file not found at: {profile_path.absolute()}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise FileNotFoundError(error_msg)
        
        if not profile_path.is_file():
            error_msg = f"Profile path is not a file: {profile_path.absolute()}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise ValueError(error_msg)
        
        try:
            with profile_path.open("r", encoding="utf-8") as f:
                profile_data = json.load(f)
            
            # Validate profile data structure
            if not isinstance(profile_data, dict):
                error_msg = f"Profile data must be a JSON object, got {type(profile_data).__name__}"
                print(f"[AboutMeAgent] ✗ {error_msg}")
                raise ValueError(error_msg)
            
            if not profile_data:
                print(f"[AboutMeAgent] ⚠️  Warning: Profile data is empty")
            
            print(f"[AboutMeAgent] ✓ Profile loaded successfully ({len(profile_data)} top-level keys)")
            return profile_data
            
        except json.JSONDecodeError as e:
            error_msg = f"Invalid JSON in profile file: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise json.JSONDecodeError(error_msg, e.doc, e.pos) from e
        except PermissionError as e:
            error_msg = f"Permission denied reading profile file: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise PermissionError(error_msg) from e
        except Exception as e:
            error_msg = f"Unexpected error loading profile: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise Exception(error_msg) from e
    
    def _format_profile_data(self) -> str:
        """
        Format profile data as a readable string for the system prompt.
        
        Returns:
            str: Formatted JSON string of profile data.
        
        Raises:
            TypeError: If profile_data cannot be serialized to JSON
        """
        try:
            formatted = json.dumps(self.profile_data, indent=2)
            print(f"[AboutMeAgent] Formatted profile data ({len(formatted)} chars)")
            return formatted
        except (TypeError, ValueError) as e:
            error_msg = f"Failed to format profile data as JSON: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise TypeError(error_msg) from e
    
    def _get_system_message(self) -> SystemMessage:
        """
        Get the system message with profile data embedded.
        
        Returns:
            SystemMessage: System message with formatted profile data.
        
        Raises:
            KeyError: If SYSTEM_PROMPT format string is invalid
            TypeError: If profile data formatting fails
        """
        try:
            formatted_profile = self._format_profile_data()
            system_content = self.SYSTEM_PROMPT.format(profile_data=formatted_profile)
            print(f"[AboutMeAgent] System message created ({len(system_content)} chars)")
            return SystemMessage(content=system_content)
        except KeyError as e:
            error_msg = f"Invalid format string in SYSTEM_PROMPT: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise KeyError(error_msg) from e
        except Exception as e:
            error_msg = f"Failed to create system message: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise Exception(error_msg) from e
    
    def invoke(self, state: AgentState) -> AgentState:
        """
        Process a query about the user and return grounded response.
        Uses full conversation history for context.
        
        Args:
            state: Current agent state with messages (including history).
        
        Returns:
            Updated state with response.
        
        Raises:
            ValueError: If state is invalid or missing required fields
            Exception: If LLM invocation fails
        """
        print(f"[AboutMeAgent] ===== Invoke Started =====")
        invoke_start = time.time()
        
        if not state:
            error_msg = "AgentState is None or empty"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise ValueError(error_msg)
        
        # Get all messages from state (includes conversation history)
        messages = state.get("messages", [])
        user_query = state.get("user_query", "")
        
        print(f"[AboutMeAgent] State contains {len(messages)} message(s)")
        print(f"[AboutMeAgent] User query from state: {user_query[:100] if user_query else 'None'}...")
        
        # If no specific query, try to get from last message
        if not user_query and messages:
            last_message = messages[-1]
            if isinstance(last_message, (HumanMessage, dict)):
                user_query = (
                    last_message.content 
                    if isinstance(last_message, HumanMessage) 
                    else last_message.get("content", "")
                )
                print(f"[AboutMeAgent] Extracted query from last message: {user_query[:100]}...")
        
        if not user_query:
            error_msg = "No user query found in state or messages"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise ValueError(error_msg)
        
        # Build messages for the LLM with full conversation history
        print(f"[AboutMeAgent] Building LLM messages...")
        message_build_start = time.time()
        
        try:
            # Start with system message
            system_msg = self._get_system_message()
            llm_messages = [system_msg]
            
            # Add conversation history (all messages except system messages)
            # Filter to only include HumanMessage and AIMessage for context
            history_count = 0
            for msg in messages:
                # Skip system messages (they're already in the system prompt)
                if isinstance(msg, SystemMessage):
                    continue
                # Include HumanMessage and AIMessage for conversation context
                if isinstance(msg, (HumanMessage, AIMessage)):
                    llm_messages.append(msg)
                    history_count += 1
            
            # If we don't have any conversation history, add the current query
            if len(llm_messages) == 1:  # Only system message
                llm_messages.append(HumanMessage(content=user_query))
                print(f"[AboutMeAgent] Added current query as new HumanMessage")
            
            message_build_duration = time.time() - message_build_start
            print(f"[AboutMeAgent] ✓ Built {len(llm_messages)} message(s) in {message_build_duration:.2f}s")
            print(f"[AboutMeAgent]   - 1 system message")
            print(f"[AboutMeAgent]   - {history_count} history message(s)")
            print(f"[AboutMeAgent]   - {len(llm_messages) - 1 - history_count} new message(s)")
            
        except Exception as e:
            error_msg = f"Failed to build LLM messages: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise Exception(error_msg) from e
        
        # Get response from LLM with full context
        print(f"[AboutMeAgent] Invoking LLM (this may take time)...")
        llm_start = time.time()
        
        try:
            response = self.llm.invoke(llm_messages)
            llm_duration = time.time() - llm_start
            print(f"[AboutMeAgent] ✓ LLM response received in {llm_duration:.2f}s")
            print(f"[AboutMeAgent]   Response length: {len(response.content) if hasattr(response, 'content') else 'N/A'} chars")
            print(f"[AboutMeAgent]   Response preview: {response.content[:100] if hasattr(response, 'content') else 'N/A'}...")
            
            if not hasattr(response, 'content') or not response.content:
                error_msg = "LLM returned empty or invalid response"
                print(f"[AboutMeAgent] ✗ {error_msg}")
                raise ValueError(error_msg)
            
        except Exception as e:
            llm_duration = time.time() - llm_start
            error_msg = f"LLM invocation failed after {llm_duration:.2f}s: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise Exception(error_msg) from e
        
        # Update state
        try:
            updated_state = {
                **state,
                "messages": [*messages, AIMessage(content=response.content)],
                "final_response": response.content,
                "profile_data": self.profile_data,
                "next_agent": "end"
            }
            
            invoke_duration = time.time() - invoke_start
            print(f"[AboutMeAgent] ✓ Invoke completed in {invoke_duration:.2f}s")
            print(f"[AboutMeAgent] ===== Invoke Finished =====")
            
            return updated_state
            
        except Exception as e:
            error_msg = f"Failed to update state: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise Exception(error_msg) from e
    
    def get_profile_summary(self) -> str:
        """
        Get a brief summary of the profile for other agents to use.
        
        Returns:
            str: Formatted summary string.
        
        Raises:
            KeyError: If required profile keys are missing
        """
        try:
            if not self.profile_data:
                raise ValueError("Profile data is empty")
            
            personal = self.profile_data.get("personal_info", {})
            experience = self.profile_data.get("work_experience", [])
            skills = self.profile_data.get("skills", {})
            
            summary_parts = [
                f"Name: {personal.get('name', 'N/A')}",
                f"Summary: {personal.get('summary', 'N/A')}",
                f"Current Role: {experience[0].get('title', 'N/A') if experience else 'N/A'} at {experience[0].get('company', 'N/A') if experience else 'N/A'}",
                f"Key Skills: {', '.join(skills.get('programming_languages', [])[:5])}",
            ]
            
            summary = "\n".join(summary_parts)
            print(f"[AboutMeAgent] Generated profile summary ({len(summary)} chars)")
            return summary
            
        except Exception as e:
            error_msg = f"Failed to generate profile summary: {str(e)}"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise Exception(error_msg) from e
    
    def get_full_profile(self) -> dict:
        """
        Return the full profile data for use by other agents.
        
        Returns:
            dict: Full profile data dictionary.
        
        Raises:
            ValueError: If profile data is not available
        """
        if not self.profile_data:
            error_msg = "Profile data is not available"
            print(f"[AboutMeAgent] ✗ {error_msg}")
            raise ValueError(error_msg)
        
        print(f"[AboutMeAgent] Returning full profile ({len(self.profile_data)} keys)")
        return self.profile_data

