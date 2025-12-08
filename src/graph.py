"""LangGraph workflow for the multi-agent system."""

import time
from typing import Literal, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from .state import AgentState, ABOUT_ME_AGENT, COVER_LETTER_AGENT, SUPERVISOR
from .agents.about_me import AboutMeAgent
from .agents.cover_letter import CoverLetterAgent
from .llm import get_bedrock_llm_for_grounding
from .checkpoint import ConversationCheckpoint
from .conversation_manager import ConversationManager


# Supervisor prompt for routing queries
SUPERVISOR_SYSTEM_PROMPT = """You are a routing supervisor that directs user queries to the appropriate agent.

You have access to two specialized agents:
1. **about_me** - Handles questions about the person (their background, experience, skills, projects, education, etc.)
2. **cover_letter** - Generates cover letters based on job descriptions

ROUTING RULES:
- Route to "about_me" for:
  - Questions about work experience, skills, education
  - Questions about projects or achievements
  - Personal information queries
  - "Tell me about yourself" type questions
  - Any question asking for information about the person

- Route to "cover_letter" for:
  - Requests to generate/write a cover letter
  - Messages containing job descriptions/postings
  - Requests to apply for a job
  - Messages mentioning "JD", "job description", "position", "role" in context of applying

IMPORTANT: Respond with ONLY the agent name - either "about_me" or "cover_letter". Nothing else."""


def create_supervisor_node(llm):
    """Create a supervisor node that routes queries to the appropriate agent."""
    
    def supervisor(state: AgentState) -> AgentState:
        """Route the query to the appropriate agent."""
        print(f"[GRAPH] [SUPERVISOR] Starting routing decision...")
        supervisor_start = time.time()
        
        messages = state.get("messages", [])
        user_query = ""
        
        # Get the user query from messages
        print(f"[GRAPH] [SUPERVISOR] Extracting user query from {len(messages)} message(s)...")
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_query = msg.content
                break
            elif isinstance(msg, dict) and msg.get("role") == "user":
                user_query = msg.get("content", "")
                break
        
        if not user_query:
            user_query = state.get("user_query", "")
        
        print(f"[GRAPH] [SUPERVISOR] User query: {user_query[:100]}...")
        
        # Ask LLM to route the query
        print(f"[GRAPH] [SUPERVISOR] Invoking LLM for routing decision...")
        routing_start = time.time()
        routing_messages = [
            SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
            HumanMessage(content=f"Route this query: {user_query}")
        ]
        
        response = llm.invoke(routing_messages)
        routing_duration = time.time() - routing_start
        route = response.content.strip().lower()
        print(f"[GRAPH] [SUPERVISOR] LLM routing response received in {routing_duration:.2f}s")
        print(f"[GRAPH] [SUPERVISOR] Raw route response: {route}")
        
        # Validate and clean the route
        if "cover_letter" in route or "cover letter" in route:
            next_agent = COVER_LETTER_AGENT
        elif "about_me" in route or "about me" in route:
            next_agent = ABOUT_ME_AGENT
        else:
            # Default to about_me for ambiguous queries
            next_agent = ABOUT_ME_AGENT
            print(f"[GRAPH] [SUPERVISOR] ⚠️  Ambiguous route, defaulting to {next_agent}")
        
        supervisor_duration = time.time() - supervisor_start
        print(f"[GRAPH] [SUPERVISOR] ✓ Routing complete in {supervisor_duration:.2f}s -> {next_agent}")
        
        return {
            **state,
            "user_query": user_query,
            "next_agent": next_agent
        }
    
    return supervisor


def route_to_agent(state: AgentState) -> Literal["about_me", "cover_letter"]:
    """Determine which agent to route to based on state."""
    next_agent = state.get("next_agent", ABOUT_ME_AGENT)
    route = "cover_letter" if next_agent == COVER_LETTER_AGENT else "about_me"
    print(f"[GRAPH] [ROUTER] Routing to: {route} (from next_agent: {next_agent})")
    return route


def create_agent_graph(
    profile_path: str | None = None,
    conversation_manager: Optional[ConversationManager] = None,
    history_limit: int = 10
) -> StateGraph:
    """
    Create and compile the multi-agent graph with conversation history support.
    
    Args:
        profile_path: Optional path to profile.json
        conversation_manager: ConversationManager instance for history (optional)
        history_limit: Number of previous messages to include in context (default: 10)
    
    Returns:
        Compiled StateGraph ready for invocation.
    """
    print(f"[GRAPH] [INIT] Creating agent graph...")
    init_start = time.time()
    
    # Initialize checkpoint for conversation history
    print(f"[GRAPH] [INIT] Initializing ConversationCheckpoint (history_limit={history_limit})...")
    checkpoint_start = time.time()
    checkpoint = ConversationCheckpoint(
        conversation_manager=conversation_manager,
        history_limit=history_limit
    )
    print(f"[GRAPH] [INIT] ✓ ConversationCheckpoint initialized in {time.time() - checkpoint_start:.2f}s")
    
    # Initialize agents
    print(f"[GRAPH] [INIT] Initializing agents...")
    agents_start = time.time()
    about_me_agent = AboutMeAgent(profile_path)
    cover_letter_agent = CoverLetterAgent(profile_path)
    print(f"[GRAPH] [INIT] ✓ Agents initialized in {time.time() - agents_start:.2f}s")
    
    # Initialize supervisor LLM (using grounding LLM for consistent routing)
    print(f"[GRAPH] [INIT] Initializing supervisor LLM...")
    llm_start = time.time()
    supervisor_llm = get_bedrock_llm_for_grounding()
    supervisor_node = create_supervisor_node(supervisor_llm)
    print(f"[GRAPH] [INIT] ✓ Supervisor LLM initialized in {time.time() - llm_start:.2f}s")
    
    # Create wrapper nodes that handle conversation history
    def supervisor_with_history(state: AgentState) -> AgentState:
        """Supervisor node with conversation history support."""
        print(f"[GRAPH] [SUPERVISOR_WRAPPER] Starting supervisor with history...")
        wrapper_start = time.time()
        
        # Load history before processing
        history_start = time.time()
        enriched_state = checkpoint.enrich_state_with_history(state)
        history_duration = time.time() - history_start
        print(f"[GRAPH] [SUPERVISOR_WRAPPER] History loaded in {history_duration:.2f}s")
        
        # Process
        process_start = time.time()
        result = supervisor_node(enriched_state)
        process_duration = time.time() - process_start
        print(f"[GRAPH] [SUPERVISOR_WRAPPER] Supervisor processing completed in {process_duration:.2f}s")
        
        wrapper_duration = time.time() - wrapper_start
        print(f"[GRAPH] [SUPERVISOR_WRAPPER] ✓ Total supervisor time: {wrapper_duration:.2f}s")
        return result
    
    def about_me_with_history(state: AgentState) -> AgentState:
        """About Me agent with conversation history support."""
        print(f"[GRAPH] [ABOUT_ME_WRAPPER] Starting About Me agent with history...")
        wrapper_start = time.time()
        
        # Load history
        history_start = time.time()
        enriched_state = checkpoint.enrich_state_with_history(state)
        history_duration = time.time() - history_start
        print(f"[GRAPH] [ABOUT_ME_WRAPPER] History loaded in {history_duration:.2f}s")
        
        # Process
        agent_start = time.time()
        result = about_me_agent.invoke(enriched_state)
        agent_duration = time.time() - agent_start
        print(f"[GRAPH] [ABOUT_ME_WRAPPER] Agent processing completed in {agent_duration:.2f}s")
        
        # Save conversation after processing
        save_start = time.time()
        checkpoint.save_conversation_turn(result)
        save_duration = time.time() - save_start
        print(f"[GRAPH] [ABOUT_ME_WRAPPER] Conversation saved in {save_duration:.2f}s")
        
        wrapper_duration = time.time() - wrapper_start
        print(f"[GRAPH] [ABOUT_ME_WRAPPER] ✓ Total About Me agent time: {wrapper_duration:.2f}s")
        return result
    
    def cover_letter_with_history(state: AgentState) -> AgentState:
        """Cover Letter agent with conversation history support."""
        print(f"[GRAPH] [COVER_LETTER_WRAPPER] Starting Cover Letter agent with history...")
        wrapper_start = time.time()
        
        # Load history
        history_start = time.time()
        enriched_state = checkpoint.enrich_state_with_history(state)
        history_duration = time.time() - history_start
        print(f"[GRAPH] [COVER_LETTER_WRAPPER] History loaded in {history_duration:.2f}s")
        
        # Process
        agent_start = time.time()
        result = cover_letter_agent.invoke(enriched_state)
        agent_duration = time.time() - agent_start
        print(f"[GRAPH] [COVER_LETTER_WRAPPER] Agent processing completed in {agent_duration:.2f}s")
        
        # Save conversation
        save_start = time.time()
        checkpoint.save_conversation_turn(result)
        save_duration = time.time() - save_start
        print(f"[GRAPH] [COVER_LETTER_WRAPPER] Conversation saved in {save_duration:.2f}s")
        
        wrapper_duration = time.time() - wrapper_start
        print(f"[GRAPH] [COVER_LETTER_WRAPPER] ✓ Total Cover Letter agent time: {wrapper_duration:.2f}s")
        return result
    
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes with history support
    workflow.add_node("supervisor", supervisor_with_history)
    workflow.add_node("about_me", about_me_with_history)
    workflow.add_node("cover_letter", cover_letter_with_history)
    
    # Set entry point
    workflow.set_entry_point("supervisor")
    
    # Add conditional edges from supervisor to agents
    workflow.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "about_me": "about_me",
            "cover_letter": "cover_letter"
        }
    )
    
    # Add edges from agents to END
    workflow.add_edge("about_me", END)
    workflow.add_edge("cover_letter", END)
    
    # Compile the graph
    print(f"[GRAPH] [INIT] Compiling workflow graph...")
    compile_start = time.time()
    compiled_graph = workflow.compile()
    compile_duration = time.time() - compile_start
    init_duration = time.time() - init_start
    print(f"[GRAPH] [INIT] ✓ Graph compiled in {compile_duration:.2f}s")
    print(f"[GRAPH] [INIT] ✓ Total graph initialization time: {init_duration:.2f}s")
    return compiled_graph


def create_simple_graph(profile_path: str | None = None) -> StateGraph:
    """
    Create a simpler graph without supervisor (direct agent access).
    
    Useful for testing individual agents.
    """
    about_me_agent = AboutMeAgent(profile_path)
    cover_letter_agent = CoverLetterAgent(profile_path)
    
    workflow = StateGraph(AgentState)
    
    workflow.add_node("about_me", about_me_agent.invoke)
    workflow.add_node("cover_letter", cover_letter_agent.invoke)
    
    # Both are entry points in this simple version
    workflow.set_entry_point("about_me")
    
    workflow.add_edge("about_me", END)
    workflow.add_edge("cover_letter", END)
    
    return workflow.compile()

