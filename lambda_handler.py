"""
AWS Lambda handler for the Me Agent API.

This handler extracts IP addresses from API Gateway events and uses them
to create session IDs for conversation tracking.
"""

import json
import time
from src.conversation_manager import ConversationManager
from src.session_manager import SessionManager
from src.graph import create_agent_graph
from langchain_core.messages import HumanMessage


def lambda_handler(event, context):
    """Lambda handler with comprehensive logging for timeout debugging."""
    start_time = time.time()
    request_id = context.aws_request_id if context else "unknown"
    
    print(f"[LAMBDA] ===== Request Started ===== RequestId: {request_id}")
    print(f"[LAMBDA] Remaining time: {context.get_remaining_time_in_millis()/1000:.2f}s" if context else "[LAMBDA] Context not available")
    
    # Initialize conversation manager
    # Table name can be set via DYNAMODB_TABLE_NAME env var, or uses default
    print(f"[LAMBDA] [STEP 1/6] Initializing ConversationManager...")
    step_start = time.time()
    try:
        conversation_manager = ConversationManager()
        print(f"[LAMBDA] [STEP 1/6] ✓ ConversationManager initialized in {time.time() - step_start:.2f}s")
    except Exception as e:
        print(f"[LAMBDA] [STEP 1/6] ✗ ConversationManager failed: {str(e)}")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
            "body": json.dumps({"error": f"Failed to initialize ConversationManager: {str(e)}"})
        }
    
    # Extract IP and generate session ID
    print(f"[LAMBDA] [STEP 2/6] Extracting client IP and User-Agent...")
    step_start = time.time()
    client_ip = SessionManager.extract_ip_from_lambda_event(event)
    user_agent = SessionManager.extract_user_agent_from_lambda_event(event)
    print(f"[LAMBDA] [STEP 2/6] ✓ IP extraction completed in {time.time() - step_start:.2f}s")
    print(f"[LAMBDA]   Client IP: {client_ip}")
    print(f"[LAMBDA]   User-Agent: {user_agent[:50] if user_agent else 'None'}...")
    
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
    print(f"[LAMBDA] [STEP 3/6] Generating session ID...")
    step_start = time.time()
    session_id = SessionManager.generate_session_id_from_ip(
        ip_address=client_ip,
        user_agent=user_agent
    )
    print(f"[LAMBDA] [STEP 3/6] ✓ Session ID generated in {time.time() - step_start:.2f}s")
    print(f"[LAMBDA]   Session ID: {session_id}")
    
    # Parse request body
    print(f"[LAMBDA] [STEP 4/6] Parsing request body...")
    step_start = time.time()
    try:
        if isinstance(event.get("body"), str):
            body = json.loads(event["body"])
        else:
            body = event.get("body", {})
        
        user_message = body.get("message", "")
        print(f"[LAMBDA] [STEP 4/6] ✓ Body parsed in {time.time() - step_start:.2f}s")
        print(f"[LAMBDA]   Message length: {len(user_message)} chars")
        print(f"[LAMBDA]   Message preview: {user_message[:100]}...")
        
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
    print(f"[LAMBDA] [STEP 5/6] Initializing agent graph...")
    step_start = time.time()
    try:
        graph = create_agent_graph(
            conversation_manager=conversation_manager,
            history_limit=10
        )
        print(f"[LAMBDA] [STEP 5/6] ✓ Agent graph initialized in {time.time() - step_start:.2f}s")
    except Exception as e:
        print(f"[LAMBDA] [STEP 5/6] ✗ Agent graph initialization failed in {time.time() - step_start:.2f}s: {str(e)}")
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
    print(f"[LAMBDA] [STEP 6/6] Invoking agent graph (this may take time)...")
    step_start = time.time()
    remaining_before_invoke = context.get_remaining_time_in_millis()/1000 if context else 0
    print(f"[LAMBDA]   Remaining time before invoke: {remaining_before_invoke:.2f}s")
    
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
        
        invoke_duration = time.time() - step_start
        remaining_after_invoke = context.get_remaining_time_in_millis()/1000 if context else 0
        print(f"[LAMBDA] [STEP 6/6] ✓ Graph invoke completed in {invoke_duration:.2f}s")
        print(f"[LAMBDA]   Remaining time after invoke: {remaining_after_invoke:.2f}s")
        print(f"[LAMBDA]   Response length: {len(result.get('final_response', ''))} chars")
        
        total_duration = time.time() - start_time
        print(f"[LAMBDA] ===== Request Completed ===== Total duration: {total_duration:.2f}s")
        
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
        invoke_duration = time.time() - step_start
        remaining_after_error = context.get_remaining_time_in_millis()/1000 if context else 0
        total_duration = time.time() - start_time
        print(f"[LAMBDA] [STEP 6/6] ✗ Graph invoke failed after {invoke_duration:.2f}s")
        print(f"[LAMBDA]   Remaining time: {remaining_after_error:.2f}s")
        print(f"[LAMBDA]   Error: {str(e)}")
        print(f"[LAMBDA]   Error type: {type(e).__name__}")
        import traceback
        print(f"[LAMBDA]   Traceback: {traceback.format_exc()}")
        print(f"[LAMBDA] ===== Request Failed ===== Total duration: {total_duration:.2f}s")
        
        return {
            "statusCode": 500,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({
                "error": str(e),
                "error_type": type(e).__name__,
                "duration": f"{total_duration:.2f}s"
            })
        }

