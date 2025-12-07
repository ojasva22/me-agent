"""
AWS Lambda handler for the Me Agent API.

This handler extracts IP addresses from API Gateway events and uses them
to create session IDs for conversation tracking.
"""

import json
from src.conversation_manager import ConversationManager
from src.session_manager import SessionManager
from src.graph import create_agent_graph
from langchain_core.messages import HumanMessage


def lambda_handler(event, context):
    """
    AWS Lambda handler for the Me Agent API.
    
    Event structure (API Gateway):
    {
        "requestContext": {
            "http": {
                "sourceIp": "123.45.67.89"
            },
            "identity": {
                "sourceIp": "123.45.67.89"
            }
        },
        "headers": {
            "User-Agent": "...",
            "X-Forwarded-For": "123.45.67.89"
        },
        "body": "{\"message\": \"Tell me about your experience\"}"
    }
    """
    
    # Initialize conversation manager
    # Table name can be set via DYNAMODB_TABLE_NAME env var, or uses default
    conversation_manager = ConversationManager()
    
    # Extract IP and generate session ID
    client_ip = SessionManager.extract_ip_from_lambda_event(event)
    user_agent = SessionManager.extract_user_agent_from_lambda_event(event)
    
    if not client_ip:
        return {
            "statusCode": 400,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({
                "error": "Could not determine client IP address"
            })
        }
    
    # Generate session ID from IP (same IP = same session)
    session_id = SessionManager.generate_session_id_from_ip(
        ip_address=client_ip,
        user_agent=user_agent
    )
    
    # Parse request body
    try:
        if isinstance(event.get("body"), str):
            body = json.loads(event["body"])
        else:
            body = event.get("body", {})
        
        user_message = body.get("message", "")
        if not user_message:
            return {
                "statusCode": 400,
                "headers": {
                    "Content-Type": "application/json",
                    "Access-Control-Allow-Origin": "*"
                },
                "body": json.dumps({"error": "Message is required"})
            }
    except json.JSONDecodeError:
        return {
            "statusCode": 400,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({"error": "Invalid JSON in request body"})
        }
    
    # Initialize graph with conversation manager
    try:
        graph = create_agent_graph(
            conversation_manager=conversation_manager,
            history_limit=10
        )
    except Exception as e:
        return {
            "statusCode": 500,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({
                "error": f"Failed to initialize agent graph: {str(e)}"
            })
        }
    
    # Process the message
    try:
        result = graph.invoke({
            "messages": [HumanMessage(content=user_message)],
            "session_id": session_id,  # Auto-generated from IP
            "user_query": user_message,
            "next_agent": "",
            "job_description": None,
            "profile_data": None,
            "final_response": None
        })
        
        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({
                "response": result.get("final_response", ""),
                "session_id": session_id  # Return for debugging
            })
        }
    
    except Exception as e:
        return {
            "statusCode": 500,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({
                "error": str(e)
            })
        }

