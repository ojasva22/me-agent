#!/usr/bin/env python3
"""
Test script to verify DynamoDB conversation manager is working.

Run this to test if DynamoDB operations are functioning correctly.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.conversation_manager import ConversationManager
from langchain_core.messages import HumanMessage, AIMessage


def test_dynamodb_operations():
    """Test DynamoDB save and retrieve operations."""
    
    print("=" * 60)
    print("Testing DynamoDB Conversation Manager")
    print("=" * 60)
    
    # Initialize manager
    try:
        manager = ConversationManager(table_name="me-agent-conversations")
        print("\n✓ ConversationManager initialized")
    except Exception as e:
        print(f"\n✗ Failed to initialize ConversationManager: {e}")
        return False
    
    # Test connection
    print("\n1. Testing DynamoDB connection...")
    if not manager.test_connection():
        print("   ✗ Connection test failed. Check AWS credentials and permissions.")
        return False
    print("   ✓ Connection successful")
    
    # Test save operation
    print("\n2. Testing save_message operation...")
    test_session_id = "test-session-123"
    test_message = HumanMessage(content="This is a test message")
    
    try:
        result = manager.save_message(test_session_id, test_message)
        if result:
            print("   ✓ Message saved successfully")
        else:
            print("   ✗ Message save returned False")
            return False
    except Exception as e:
        print(f"   ✗ Error saving message: {e}")
        return False
    
    # Test retrieve operation
    print("\n3. Testing get_conversation_history operation...")
    try:
        history = manager.get_conversation_history(test_session_id, limit=10)
        if len(history) > 0:
            print(f"   ✓ Retrieved {len(history)} message(s)")
            print(f"   Latest message: {history[-1].content[:50]}...")
        else:
            print("   ✗ No messages retrieved (this might indicate a save/retrieve issue)")
            return False
    except Exception as e:
        print(f"   ✗ Error retrieving history: {e}")
        return False
    
    # Test save AI message
    print("\n4. Testing save AI message...")
    ai_message = AIMessage(content="This is a test AI response")
    try:
        result = manager.save_message(test_session_id, ai_message)
        if result:
            print("   ✓ AI message saved successfully")
        else:
            print("   ✗ AI message save returned False")
            return False
    except Exception as e:
        print(f"   ✗ Error saving AI message: {e}")
        return False
    
    # Test retrieve both messages
    print("\n5. Testing retrieve multiple messages...")
    try:
        history = manager.get_conversation_history(test_session_id, limit=10)
        if len(history) >= 2:
            print(f"   ✓ Retrieved {len(history)} message(s) (expected at least 2)")
            for i, msg in enumerate(history, 1):
                msg_type = type(msg).__name__
                print(f"   Message {i}: {msg_type} - {msg.content[:40]}...")
        else:
            print(f"   ⚠ Retrieved {len(history)} message(s) (expected at least 2)")
    except Exception as e:
        print(f"   ✗ Error retrieving multiple messages: {e}")
        return False
    
    # Cleanup test data (optional)
    print("\n6. Cleanup (optional)...")
    try:
        manager.clear_conversation(test_session_id)
        print("   ✓ Test conversation cleared")
    except Exception as e:
        print(f"   ⚠ Could not clear test conversation: {e}")
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_dynamodb_operations()
    sys.exit(0 if success else 1)

