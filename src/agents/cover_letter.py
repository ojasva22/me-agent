"""Cover Letter Agent - Generates personalized cover letters based on job descriptions."""

import json
from pathlib import Path
from typing import Tuple
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..llm import get_bedrock_llm_for_generation
from ..state import AgentState


class CoverLetterAgent:
    """
    Agent that generates tailored cover letters based on job descriptions.
    
    This agent:
    - Analyzes job descriptions to identify key requirements
    - Uses the user's profile data to personalize the cover letter
    - Highlights relevant experience and skills
    - Maintains professional tone and formatting
    """
    
    SYSTEM_PROMPT = """You are an expert cover letter writer. Your task is to create compelling, 
personalized cover letters that highlight the candidate's relevant experience and skills.

CANDIDATE PROFILE:
{profile_data}

CRITICAL REQUIREMENT:
- You MUST have a complete job description to generate a cover letter
- DO NOT generate a cover letter if the job description is missing, incomplete, or too short
- If the job description is not provided, inform the user that a job description is required

INSTRUCTIONS:
1. Carefully analyze the job description to identify:
   - Key responsibilities
   - Required skills and qualifications
   - Company culture indicators
   - Specific technologies or tools mentioned

2. Match the candidate's experience to job requirements:
   - Highlight relevant work experience
   - Emphasize matching skills and technologies
   - Reference specific projects or achievements that align
   - Use quantifiable achievements where available

3. Structure the cover letter professionally:
   - Opening: Hook that shows genuine interest and mentions the specific role
   - Body Paragraph 1: Most relevant experience and achievements
   - Body Paragraph 2: Skills and how they match requirements
   - Body Paragraph 3: Cultural fit and enthusiasm for the company
   - Closing: Call to action and professional sign-off

4. Writing style:
   - Professional but personable tone
   - Confident without being arrogant
   - Specific rather than generic
   - Action-oriented language
   - Concise paragraphs (3-4 sentences each)

5. IMPORTANT:
   - Only reference information present in the candidate's profile
   - Do not make up achievements or experiences
   - If a required skill isn't in the profile, focus on transferable skills
   - Keep the letter to approximately 300-400 words

Generate a complete, ready-to-use cover letter based on the job description provided."""

    JD_EXTRACTION_PROMPT = """Analyze this job description and extract:
1. Job Title
2. Company Name (if mentioned)
3. Key Responsibilities (top 5)
4. Required Skills (technical and soft)
5. Preferred Qualifications
6. Company Values/Culture indicators

Job Description:
{job_description}

Provide a structured analysis."""

    def __init__(self, profile_path: str | Path | None = None):
        """
        Initialize the Cover Letter Agent.
        
        Args:
            profile_path: Path to the profile JSON file.
        """
        self.llm = get_bedrock_llm_for_generation()
        self.profile_data = self._load_profile(profile_path)
    
    def _load_profile(self, profile_path: str | Path | None = None) -> dict:
        """Load profile data from JSON file."""
        if profile_path is None:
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
        """Format profile data as a readable string."""
        return json.dumps(self.profile_data, indent=2)
    
    def _extract_job_description(self, query: str) -> str:
        """
        Extract job description from user query.
        
        The JD might be prefixed with instructions like:
        - "Generate a cover letter for: [JD]"
        - "Cover letter for this job: [JD]"
        - Or just the raw JD
        """
        # Common prefixes to strip
        prefixes = [
            "generate a cover letter for:",
            "generate cover letter for:",
            "cover letter for:",
            "write a cover letter for:",
            "create a cover letter for:",
            "cover letter:",
            "jd:",
            "job description:",
        ]
        
        query_lower = query.lower()
        for prefix in prefixes:
            if query_lower.startswith(prefix):
                extracted = query[len(prefix):].strip()
                if extracted:
                    return extracted
        
        return query.strip()
    
    def _validate_job_description(self, job_description: str) -> Tuple[bool, str]:
        """
        Validate that a job description is present and substantial.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not job_description:
            return False, "No job description provided."
        
        # Remove extra whitespace
        job_description = job_description.strip()
        
        if not job_description:
            return False, "Job description is empty."
        
        # Check minimum length - a real JD should be at least 50 characters
        if len(job_description) < 50:
            return False, (
                "The job description provided is too short. "
                "Please provide a complete job posting or description with details about "
                "the role, responsibilities, and requirements."
            )
        
        # Check if it looks like just a command without actual JD
        command_indicators = [
            "generate",
            "create",
            "write",
            "make",
            "cover letter",
        ]
        words = job_description.lower().split()
        if len(words) < 10 and any(indicator in words for indicator in command_indicators):
            return False, (
                "I don't see a job description in your request. "
                "Please provide the actual job posting or description. "
                "Example: 'Generate a cover letter for: [paste the full job description here]'"
            )
        
        return True, ""
    
    def _get_system_message(self) -> SystemMessage:
        """Get the system message with profile data embedded."""
        return SystemMessage(
            content=self.SYSTEM_PROMPT.format(
                profile_data=self._format_profile_data()
            )
        )
    
    def invoke(self, state: AgentState) -> AgentState:
        """
        Generate a cover letter based on the job description.
        
        Args:
            state: Current agent state with messages and job description.
        
        Returns:
            Updated state with generated cover letter.
        """
        messages = state.get("messages", [])
        user_query = state.get("user_query", "")
        job_description = state.get("job_description", "")
        
        # If no specific JD in state, try to extract from query
        if not job_description:
            if not user_query and messages:
                last_message = messages[-1]
                if isinstance(last_message, (HumanMessage, dict)):
                    user_query = (
                        last_message.content 
                        if isinstance(last_message, HumanMessage) 
                        else last_message.get("content", "")
                    )
            job_description = self._extract_job_description(user_query)
        
        # Validate that we have a proper job description
        is_valid, validation_error = self._validate_job_description(job_description)
        if not is_valid:
            error_msg = (
                f"❌ Cannot generate cover letter: {validation_error}\n\n"
                "Please provide a complete job description. You can format it like:\n"
                "- 'Generate a cover letter for: [paste full job description here]'\n"
                "- 'Cover letter for: [paste full job description here]'\n\n"
                "The job description should include details about:\n"
                "- Job title and company\n"
                "- Key responsibilities\n"
                "- Required skills and qualifications\n"
                "- Any other relevant details about the role"
            )
            return {
                **state,
                "messages": [*messages, AIMessage(content=error_msg)],
                "final_response": error_msg,
                "next_agent": "end"
            }
        
        # Generate the cover letter with conversation history context
        # Start with system message
        llm_messages = [self._get_system_message()]
        
        # Add conversation history for context (helps with follow-up questions)
        for msg in messages:
            # Skip system messages
            if isinstance(msg, SystemMessage):
                continue
            # Include HumanMessage and AIMessage for conversation context
            if isinstance(msg, (HumanMessage, AIMessage)):
                llm_messages.append(msg)
        
        # Add the current request if not already in messages
        current_request = f"Please write a cover letter for this job:\n\n{job_description}"
        # Check if this exact request is already in messages
        if not any(msg.content == current_request for msg in messages if hasattr(msg, 'content')):
            llm_messages.append(HumanMessage(content=current_request))
        
        print(f"[CoverLetterAgent] Using {len(llm_messages) - 1} message(s) from conversation history")
        
        response = self.llm.invoke(llm_messages)
        
        # Format the response with some context
        final_response = f"""Here's your personalized cover letter:

---

{response.content}

---

*This cover letter has been tailored based on your profile and the job description provided. 
Feel free to adjust the tone or add specific details as needed.*"""
        
        return {
            **state,
            "messages": [*messages, AIMessage(content=final_response)],
            "final_response": final_response,
            "job_description": job_description,
            "next_agent": "end"
        }
    
    def analyze_job_description(self, job_description: str) -> str:
        """
        Analyze a job description and return structured insights.
        
        Useful for understanding what the JD requires before generating a letter.
        """
        messages = [
            SystemMessage(content="You are a job description analyst."),
            HumanMessage(content=self.JD_EXTRACTION_PROMPT.format(
                job_description=job_description
            ))
        ]
        
        response = self.llm.invoke(messages)
        return response.content

