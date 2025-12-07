#!/usr/bin/env python3
"""
Example: Basic usage of the Me Agent system.

This script demonstrates how to use the multi-agent system programmatically.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.messages import HumanMessage
from src.graph import create_agent_graph
from src.agents.about_me import AboutMeAgent
from src.agents.cover_letter import CoverLetterAgent


def example_about_me():
    """Example: Using the About Me agent directly."""
    print("=" * 60)
    print("Example 1: About Me Agent (Direct Usage)")
    print("=" * 60)
    
    agent = AboutMeAgent()
    
    # Get profile summary
    print("\n📋 Profile Summary:")
    print(agent.get_profile_summary())
    
    # Query about experience
    result = agent.invoke({
        "messages": [],
        "user_query": "What is your work experience?",
        "next_agent": "",
        "job_description": None,
        "profile_data": None,
        "final_response": None
    })
    
    print("\n💬 Query: 'What is your work experience?'")
    print(f"📝 Response: {result['final_response']}")


def example_cover_letter():
    """Example: Using the Cover Letter agent directly."""
    print("\n" + "=" * 60)
    print("Example 2: Cover Letter Agent (Direct Usage)")
    print("=" * 60)
    
    # Sample job description
    sample_jd = """
    Software Engineer - AI/ML Platform
    
    We are looking for a passionate Software Engineer to join our AI/ML team.
    
    Responsibilities:
    - Design and implement ML pipelines
    - Work with LLMs and vector databases
    - Collaborate with data scientists
    - Build scalable APIs
    
    Requirements:
    - 3+ years of Python experience
    - Experience with AWS or GCP
    - Familiarity with ML frameworks (PyTorch, TensorFlow)
    - Strong communication skills
    
    Nice to have:
    - Experience with LangChain/LangGraph
    - Kubernetes experience
    """
    
    agent = CoverLetterAgent()
    
    result = agent.invoke({
        "messages": [],
        "user_query": f"Generate a cover letter for: {sample_jd}",
        "next_agent": "",
        "job_description": sample_jd,
        "profile_data": None,
        "final_response": None
    })
    
    print(f"\n📝 Generated Cover Letter:\n{result['final_response']}")


def example_full_graph():
    """Example: Using the full multi-agent graph with routing."""
    print("\n" + "=" * 60)
    print("Example 3: Full Graph with Supervisor Routing")
    print("=" * 60)
    
    graph = create_agent_graph()
    
    # Query 1: About Me (should route to about_me agent)
    print("\n🔀 Query 1: 'Tell me about your skills' (Should route to About Me)")
    result = graph.invoke({
        "messages": [HumanMessage(content="Tell me about your skills")],
        "user_query": "Tell me about your skills",
        "next_agent": "",
        "job_description": None,
        "profile_data": None,
        "final_response": None
    })
    print(f"✅ Routed to: {result.get('next_agent', 'unknown')}")
    print(f"📝 Response: {result['final_response'][:200]}...")
    
    # Query 2: Cover Letter (should route to cover_letter agent)
    print("\n🔀 Query 2: 'Generate a cover letter for a Python developer role'")
    print("    (Should route to Cover Letter)")
    result = graph.invoke({
        "messages": [HumanMessage(content="Generate a cover letter for: Python Developer at TechCorp. Requirements: 5 years Python, AWS, REST APIs")],
        "user_query": "Generate a cover letter for: Python Developer at TechCorp. Requirements: 5 years Python, AWS, REST APIs",
        "next_agent": "",
        "job_description": None,
        "profile_data": None,
        "final_response": None
    })
    print(f"✅ Routed to: {result.get('next_agent', 'unknown')}")
    print(f"📝 Response: {result['final_response'][:200]}...")


def main():
    """Run all examples."""
    print("\n🚀 Me Agent - Usage Examples\n")
    print("Make sure you have:")
    print("  1. Updated data/profile.json with your information")
    print("  2. Configured AWS credentials for Bedrock access")
    print()
    
    try:
        # Uncomment the examples you want to run
        # These require AWS Bedrock access to work
        
        example_about_me()
        # example_cover_letter()
        # example_full_graph()
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please create your profile at data/profile.json")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure AWS credentials are configured correctly.")


if __name__ == "__main__":
    main()

