"""Conversation checkpoint that loads and saves history from DynamoDB."""

import time
from typing import Any, Dict
from langchain_core.messages import HumanMessage, AIMessage
from .state import AgentState
from .conversation_manager import ConversationManager


class ConversationCheckpoint:
    """Manages conversation history loading and saving."""
    
    def __init__(
        self,
        conversation_manager: ConversationManager | None = None,
        history_limit: int = 10
    ):
        """
        Initialize the checkpoint.
        
        Args:
            conversation_manager: ConversationManager instance (creates default if None)
            history_limit: Number of previous messages to include in context
        """
        if conversation_manager is None:
            conversation_manager = ConversationManager()
        self.conversation_manager = conversation_manager
        self.history_limit = history_limit
    
    def load_conversation_history(self, session_id: str, limit: int | None = None) -> list:
        """
        Load conversation history for a session.
        
        Args:
            session_id: Session identifier
            limit: Optional limit (defaults to self.history_limit)
        
        Returns:
            List of previous messages
        """
        if not session_id:
            return []
        
        limit = limit or self.history_limit
        print(f"[CHECKPOINT] Loading conversation history for session: {session_id} (limit: {limit})...")
        load_start = time.time()
        history = self.conversation_manager.get_conversation_history(
            session_id=session_id,
            limit=limit,
            include_system=False
        )
        load_duration = time.time() - load_start
        print(f"[CHECKPOINT] ✓ Loaded {len(history)} message(s) in {load_duration:.2f}s")
        return history
    
    def save_user_message(self, session_id: str, message: HumanMessage):
        """Save a user message to conversation history."""
        if session_id and self.conversation_manager:
            try:
                save_start = time.time()
                result = self.conversation_manager.save_message(session_id, message)
                save_duration = time.time() - save_start
                if not result:
                    print(f"[CHECKPOINT] WARNING: Failed to save user message for session {session_id} (took {save_duration:.2f}s)")
                else:
                    print(f"[CHECKPOINT] ✓ User message saved in {save_duration:.2f}s")
            except Exception as e:
                print(f"[CHECKPOINT] ERROR saving user message: {e}")
    
    def save_ai_message(self, session_id: str, message: AIMessage):
        """Save an AI response to conversation history."""
        if session_id and self.conversation_manager:
            try:
                save_start = time.time()
                result = self.conversation_manager.save_message(session_id, message)
                save_duration = time.time() - save_start
                if not result:
                    print(f"[CHECKPOINT] WARNING: Failed to save AI message for session {session_id} (took {save_duration:.2f}s)")
                else:
                    print(f"[CHECKPOINT] ✓ AI message saved in {save_duration:.2f}s")
            except Exception as e:
                print(f"[CHECKPOINT] ERROR saving AI message: {e}")
    
    def enrich_state_with_history(self, state: AgentState) -> AgentState:
        """
        Load conversation history and add to state messages.
        
        Args:
            state: Current agent state
        
        Returns:
            State with conversation history prepended to messages
        """
        enrich_start = time.time()
        session_id = state.get("session_id", "")
        if not session_id:
            print(f"[CHECKPOINT] No session_id, skipping history enrichment")
            return state
        
        # Load previous conversation history
        history = self.load_conversation_history(session_id)
        
        # Get current messages
        current_messages = state.get("messages", [])
        
        # Combine history with current messages (avoid duplicates)
        # Only add history messages that aren't already in current_messages
        existing_contents = {msg.content for msg in current_messages if hasattr(msg, 'content')}
        
        new_history = [
            msg for msg in history 
            if hasattr(msg, 'content') and msg.content not in existing_contents
        ]
        
        # Prepend history to current messages
        enriched_messages = new_history + current_messages
        
        enrich_duration = time.time() - enrich_start
        print(f"[CHECKPOINT] ✓ Enriched state with {len(new_history)} new history message(s) in {enrich_duration:.2f}s")
        print(f"[CHECKPOINT]   Total messages in state: {len(enriched_messages)}")
        
        return {
            **state,
            "messages": enriched_messages
        }
    
    def save_conversation_turn(self, state: AgentState):
        """
        Save the current conversation turn (user message + AI response).
        Only saves NEW messages that haven't been saved yet.
        
        Args:
            state: Final agent state after processing
        """
        save_turn_start = time.time()
        session_id = state.get("session_id", "")
        print(f"[CHECKPOINT] Saving conversation turn for session ID: {session_id}")
        if not session_id:
            print(f"[CHECKPOINT] No session ID found in state")
            return
        
        messages = state.get("messages", [])
        
        # Load existing history to check what's already saved
        check_start = time.time()
        existing_history = self.load_conversation_history(session_id, limit=100)
        existing_contents = {msg.content for msg in existing_history if hasattr(msg, 'content')}
        check_duration = time.time() - check_start
        print(f"[CHECKPOINT] Checked existing history in {check_duration:.2f}s")
        
        # Find the NEW user message and AI response (not in history)
        user_msg = None
        ai_msg = None
        
        # Go through messages in reverse to find the most recent new messages
        for msg in reversed(messages):
            if not hasattr(msg, 'content'):
                continue
                
            # Skip if this message is already in history
            if msg.content in existing_contents:
                continue
            
            # Find the most recent new AI message
            if isinstance(msg, AIMessage) and not ai_msg:
                ai_msg = msg
            # Find the most recent new user message (but stop after finding AI)
            elif isinstance(msg, HumanMessage) and not user_msg:
                user_msg = msg
                # If we've found both, we can stop
                if ai_msg:
                    break
        
        # Save only new messages
        saved_count = 0
        if user_msg:
            print(f"[CHECKPOINT] Saving new user message: {user_msg.content[:50]}...")
            self.save_user_message(session_id, user_msg)
            saved_count += 1
        else:
            print(f"[CHECKPOINT] No new user message to save (may already be in history)")
            
        if ai_msg:
            print(f"[CHECKPOINT] Saving new AI message: {ai_msg.content[:50]}...")
            self.save_ai_message(session_id, ai_msg)
            saved_count += 1
        else:
            print(f"[CHECKPOINT] No new AI message to save (may already be in history)")
        
        save_turn_duration = time.time() - save_turn_start
        print(f"[CHECKPOINT] ✓ Saved {saved_count} new message(s) to DynamoDB in {save_turn_duration:.2f}s")

