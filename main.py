#!/usr/bin/env python3
"""
Me Agent - Multi-Agent System CLI

A conversational interface to interact with the multi-agent system that can:
1. Answer questions about you (using grounded data)
2. Generate cover letters based on job descriptions
"""

import sys
import uuid
from pathlib import Path
from langchain_core.messages import HumanMessage

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.graph import create_agent_graph
from src.agents.about_me import AboutMeAgent
from src.agents.cover_letter import CoverLetterAgent
from src.conversation_manager import ConversationManager


# ANSI color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header():
    """Print the application header."""
    header = f"""
{Colors.CYAN}╔══════════════════════════════════════════════════════════════╗
║                                                                ║
║   {Colors.BOLD}ME AGENT{Colors.ENDC}{Colors.CYAN} - Multi-Agent System                            ║
║                                                                ║
║   Powered by LangGraph & AWS Bedrock                           ║
║                                                                ║
╚══════════════════════════════════════════════════════════════╝{Colors.ENDC}

{Colors.YELLOW}Available Commands:{Colors.ENDC}
  • Ask about me: "What's your work experience?" "Tell me about your projects"
  • Generate cover letter: "Generate a cover letter for: [paste JD]"
  • Type 'quit' or 'exit' to end the session
  • Type 'help' for more information

"""
    print(header)


def print_help():
    """Print detailed help information."""
    help_text = f"""
{Colors.BOLD}ME AGENT - Help{Colors.ENDC}

{Colors.GREEN}About Me Agent:{Colors.ENDC}
  This agent answers questions about you using ONLY the data in your profile.
  It will never make up information.
  
  Example queries:
  - "What is your work experience?"
  - "Tell me about your skills"
  - "What projects have you worked on?"
  - "What is your educational background?"
  - "Summarize your profile"

{Colors.GREEN}Cover Letter Agent:{Colors.ENDC}
  This agent generates personalized cover letters based on job descriptions.
  It uses your profile data to tailor the letter.
  
  Example queries:
  - "Generate a cover letter for: [paste full JD]"
  - "Write a cover letter for this position: [paste JD]"
  - "Cover letter for: [paste JD]"

{Colors.YELLOW}Tips:{Colors.ENDC}
  - For cover letters, paste the complete job description
  - The more detailed your profile.json, the better the responses
  - Edit data/profile.json to update your information

{Colors.CYAN}Commands:{Colors.ENDC}
  quit/exit  - End the session
  help       - Show this message
  profile    - Show a summary of your loaded profile
  clear      - Clear the screen

"""
    print(help_text)


def print_profile_summary():
    """Print a summary of the loaded profile."""
    try:
        agent = AboutMeAgent()
        print(f"\n{Colors.GREEN}Profile Summary:{Colors.ENDC}")
        print(agent.get_profile_summary())
        print()
    except FileNotFoundError as e:
        print(f"\n{Colors.RED}Error: {e}{Colors.ENDC}\n")


def clear_screen():
    """Clear the terminal screen."""
    import os
    os.system('cls' if os.name == 'nt' else 'clear')


def run_interactive():
    """Run the interactive CLI session."""
    print_header()
    
    # Generate a session ID for this CLI session
    # In CLI mode, we use a single session per run
    session_id = f"cli-{uuid.uuid4().hex[:12]}"
    
    # Initialize conversation manager (optional - only if DynamoDB is configured)
    conversation_manager = None
    try:
        # Table name can be set via DYNAMODB_TABLE_NAME env var, or uses default
        conversation_manager = ConversationManager(table_name="me-agent-conversations")
        print(f"{Colors.CYAN}Conversation history enabled (DynamoDB){Colors.ENDC}")
    except Exception as e:
        # If DynamoDB is not available, continue without history
        print(f"{Colors.YELLOW}Note: Conversation history disabled ({str(e)[:50]}){Colors.ENDC}")
        conversation_manager = None
    
    # Initialize the graph
    try:
        print(f"{Colors.CYAN}Initializing agents...{Colors.ENDC}")
        graph = create_agent_graph(
            conversation_manager=conversation_manager,
            history_limit=10
        )
        print(f"{Colors.GREEN}✓ Agents initialized successfully!{Colors.ENDC}\n")
    except FileNotFoundError as e:
        print(f"{Colors.RED}Error: {e}{Colors.ENDC}")
        print(f"{Colors.YELLOW}Please create your profile at data/profile.json{Colors.ENDC}")
        return
    except Exception as e:
        print(f"{Colors.RED}Error initializing agents: {e}{Colors.ENDC}")
        print(f"\n{Colors.YELLOW}Troubleshooting:{Colors.ENDC}")
        print(f"  1. Check AWS credentials: export AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
        print(f"  2. Check AWS region: export AWS_DEFAULT_REGION=us-east-1")
        print(f"  3. Verify Bedrock model access in AWS Console")
        print(f"  4. Test with: aws bedrock list-foundation-models --region us-east-1")
        print(f"  5. Check if model 'meta.llama3-8b-instruct-v1:0' is available in your region")
        return
    
    # Main interaction loop
    while True:
        try:
            # Get user input
            user_input = input(f"{Colors.BOLD}You:{Colors.ENDC} ").strip()
            
            if not user_input:
                continue
            
            # Handle special commands
            lower_input = user_input.lower()
            
            if lower_input in ('quit', 'exit', 'q'):
                print(f"\n{Colors.CYAN}Goodbye! 👋{Colors.ENDC}\n")
                break
            
            if lower_input == 'help':
                print_help()
                continue
            
            if lower_input == 'profile':
                print_profile_summary()
                continue
            
            if lower_input == 'clear':
                clear_screen()
                print_header()
                continue
            
            # Process through the agent graph
            print(f"\n{Colors.CYAN}Processing...{Colors.ENDC}")
            
            result = graph.invoke({
                "messages": [HumanMessage(content=user_input)],
                "session_id": session_id,  # Include session ID for conversation history
                "user_query": user_input,
                "next_agent": "",
                "job_description": None,
                "profile_data": None,
                "final_response": None
            })
            
            # Display the response
            response = result.get("final_response", "No response generated.")
            print(f"\n{Colors.GREEN}Agent:{Colors.ENDC} {response}\n")
            
        except KeyboardInterrupt:
            print(f"\n\n{Colors.CYAN}Goodbye! 👋{Colors.ENDC}\n")
            break
        except Exception as e:
            print(f"\n{Colors.RED}Error: {e}{Colors.ENDC}\n")


def run_single_query(query: str):
    """Run a single query and print the result."""
    try:
        # For single queries, use a temporary session ID
        session_id = f"single-{uuid.uuid4().hex[:12]}"
        
        graph = create_agent_graph()
        result = graph.invoke({
            "messages": [HumanMessage(content=query)],
            "session_id": session_id,
            "user_query": query,
            "next_agent": "",
            "job_description": None,
            "profile_data": None,
            "final_response": None
        })
        print(result.get("final_response", "No response generated."))
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Me Agent - Multi-Agent System powered by LangGraph & AWS Bedrock"
    )
    parser.add_argument(
        "-q", "--query",
        type=str,
        help="Run a single query instead of interactive mode"
    )
    parser.add_argument(
        "--profile",
        type=str,
        help="Path to custom profile.json file"
    )
    
    args = parser.parse_args()
    
    if args.query:
        run_single_query(args.query)
    else:
        run_interactive()


if __name__ == "__main__":
    main()

