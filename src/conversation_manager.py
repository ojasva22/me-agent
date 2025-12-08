"""DynamoDB-based conversation history manager."""

import json
import os
import time
from typing import List, Dict, Any, Optional
import boto3
from botocore.exceptions import ClientError
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage


class ConversationManager:
    """
    Manages conversation history using DynamoDB.
    
    Table Structure:
    - Partition Key: session_id (String)
    - Sort Key: timestamp (Number) - Unix timestamp in milliseconds
    - Attributes: message_type, content, role, metadata, ttl
    """
    
    def __init__(
        self,
        table_name: Optional[str] = None,
        region_name: Optional[str] = None,
        ttl_days: int = 30
    ):
        """
        Initialize the conversation manager.
        
        Args:
            table_name: DynamoDB table name (defaults to env DYNAMODB_TABLE_NAME or "me-agent-conversations")
            region_name: AWS region (defaults to env AWS_DEFAULT_REGION or us-east-1)
            ttl_days: Days before conversation expires (for TTL)
        """
        self.table_name = table_name or os.getenv("DYNAMODB_TABLE_NAME", "me-agent-conversations")
        # In Lambda, use AWS_REGION; otherwise fall back to AWS_DEFAULT_REGION or default
        self.region_name = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION", "us-east-2")
        self.ttl_days = ttl_days
        self.dynamodb = boto3.resource("dynamodb", region_name=self.region_name)
        self.table = self.dynamodb.Table(self.table_name)  # Use self.table_name, not table_name parameter
        self._ensure_table_exists()
    
    def _ensure_table_exists(self):
        """Ensure the DynamoDB table exists, create if it doesn't."""
        try:
            self.table.load()
            print(f"[ConversationManager] ✓ Table '{self.table_name}' exists in region '{self.region_name}'")
        except ClientError as e:
            if e.response["Error"]["Code"] == "ResourceNotFoundException":
                # Table doesn't exist, create it
                print(f"[ConversationManager] Table '{self.table_name}' not found. Creating...")
                self._create_table()
            else:
                print(f"[ConversationManager] ✗ Error checking table: {e}")
                raise
    
    def _create_table(self):
        """Create the DynamoDB table."""
        try:
            print(f"[ConversationManager] Creating DynamoDB table:")
            print(f"  Table Name: {self.table_name}")
            print(f"  Region: {self.region_name}")
            
            response = self.dynamodb.create_table(
                TableName=self.table_name,
                KeySchema=[
                    {"AttributeName": "session_id", "KeyType": "HASH"},
                    {"AttributeName": "timestamp", "KeyType": "RANGE"}
                ],
                AttributeDefinitions=[
                    {"AttributeName": "session_id", "AttributeType": "S"},
                    {"AttributeName": "timestamp", "AttributeType": "N"}
                ],
                BillingMode="PAY_PER_REQUEST",
            )
            
            print(f"[ConversationManager] Table creation initiated. Waiting for table to be active...")
            # Wait for table to be created
            self.table.wait_until_exists()
            print(f"[ConversationManager] ✓ Table '{self.table_name}' created successfully!")
            print(f"[ConversationManager] You can view it in AWS Console:")
            print(f"  https://{self.region_name}.console.aws.amazon.com/dynamodbv2/home?region={self.region_name}#table?name={self.table_name}")
            
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            error_msg = e.response.get("Error", {}).get("Message", str(e))
            
            if error_code == "ResourceInUseException":
                print(f"[ConversationManager] Table '{self.table_name}' already exists")
            elif error_code == "AccessDeniedException":
                print(f"[ConversationManager] ✗ Access denied. Check IAM permissions for dynamodb:CreateTable")
                raise Exception(f"Cannot create table: Access denied. Need dynamodb:CreateTable permission.") from e
            else:
                print(f"[ConversationManager] ✗ Error creating table: {error_code} - {error_msg}")
                raise Exception(f"Failed to create DynamoDB table: {error_msg}") from e
        except Exception as e:
            print(f"[ConversationManager] ✗ Unexpected error creating table: {e}")
            raise
    
    def _message_to_dict(self, message: BaseMessage) -> Dict[str, Any]:
        """Convert LangChain message to dictionary for storage."""
        return {
            "message_type": type(message).__name__,
            "content": message.content,
            "role": getattr(message, "role", None),
            "additional_kwargs": getattr(message, "additional_kwargs", {}),
        }
    
    def _dict_to_message(self, data: Dict[str, Any]) -> BaseMessage:
        """Convert stored dictionary back to LangChain message."""
        msg_type = data.get("message_type", "HumanMessage")
        content = data.get("content", "")
        
        if msg_type == "HumanMessage":
            return HumanMessage(content=content)
        elif msg_type == "AIMessage":
            return AIMessage(content=content)
        elif msg_type == "SystemMessage":
            return SystemMessage(content=content)
        else:
            return HumanMessage(content=content)
    
    def save_message(
        self,
        session_id: str,
        message: BaseMessage,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Save a single message to DynamoDB.
        
        Args:
            session_id: Unique session identifier
            message: LangChain message object
            metadata: Optional metadata to store with message
        
        Returns:
            bool: True if successful, False otherwise
        
        Raises:
            ClientError: If DynamoDB operation fails
        """
        if not session_id:
            print(f"WARNING: Attempted to save message with empty session_id")
            return False
        
        try:
            timestamp = int(time.time() * 1000)  # Milliseconds
            ttl = int(time.time()) + (self.ttl_days * 24 * 60 * 60)  # Unix timestamp
            
            item = {
                "session_id": session_id,
                "timestamp": timestamp,
                "ttl": ttl,  # For automatic cleanup
                **self._message_to_dict(message)
            }
            
            if metadata:
                item["metadata"] = json.dumps(metadata)
            
            print(f"[ConversationManager] Saving message to DynamoDB:")
            print(f"  Session ID: {session_id}")
            print(f"  Timestamp: {timestamp}")
            print(f"  Message Type: {item.get('message_type')}")
            print(f"  Content Preview: {item.get('content', '')[:50]}...")
            
            # Perform the put_item operation
            response = self.table.put_item(Item=item)
            
            # Verify the item was saved by reading it back
            verification = self.table.get_item(
                Key={
                    "session_id": session_id,
                    "timestamp": timestamp
                }
            )
            
            if "Item" in verification:
                print(f"[ConversationManager] ✓ Message saved and verified successfully")
                return True
            else:
                print(f"[ConversationManager] ✗ WARNING: Message saved but verification failed")
                return False
                
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            error_msg = e.response.get("Error", {}).get("Message", str(e))
            print(f"[ConversationManager] ✗ ERROR saving message: {error_code} - {error_msg}")
            raise
        except Exception as e:
            print(f"[ConversationManager] ✗ UNEXPECTED ERROR saving message: {str(e)}")
            raise
    
    def save_messages(
        self,
        session_id: str,
        messages: List[BaseMessage],
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Save multiple messages in a batch.
        
        Args:
            session_id: Unique session identifier
            messages: List of LangChain message objects
            metadata: Optional metadata to store with messages
        """
        with self.table.batch_writer() as batch:
            for message in messages:
                timestamp = int(time.time() * 1000)
                ttl = int(time.time()) + (self.ttl_days * 24 * 60 * 60)
                
                item = {
                    "session_id": session_id,
                    "timestamp": timestamp,
                    "ttl": ttl,
                    **self._message_to_dict(message)
                }
                
                if metadata:
                    item["metadata"] = json.dumps(metadata)
                
                batch.put_item(Item=item)
    
    def verify_save(self, session_id: str, timestamp: int) -> bool:
        """
        Verify that a message was saved successfully.
        
        Args:
            session_id: Session ID to check
            timestamp: Timestamp of the message
        
        Returns:
            bool: True if message exists, False otherwise
        """
        try:
            response = self.table.get_item(
                Key={
                    "session_id": session_id,
                    "timestamp": timestamp
                }
            )
            return "Item" in response
        except ClientError as e:
            print(f"[ConversationManager] Error verifying save: {e}")
            return False
    
    def test_connection(self) -> bool:
        """
        Test DynamoDB connection and table access.
        
        Returns:
            bool: True if connection works, False otherwise
        """
        try:
            # Try to describe the table
            table_description = self.table.load()
            print(f"[ConversationManager] ✓ DynamoDB connection successful")
            print(f"[ConversationManager] Table: {self.table_name}")
            print(f"[ConversationManager] Region: {self.region_name}")
            print(f"[ConversationManager] Table Status: {table_description.table_status}")
            print(f"[ConversationManager] Item Count: {table_description.item_count if hasattr(table_description, 'item_count') else 'N/A'}")
            print(f"[ConversationManager] AWS Console URL:")
            print(f"  https://{self.region_name}.console.aws.amazon.com/dynamodbv2/home?region={self.region_name}#table?name={self.table_name}")
            return True
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            error_msg = e.response.get("Error", {}).get("Message", str(e))
            print(f"[ConversationManager] ✗ Connection test failed: {error_code}")
            print(f"[ConversationManager] Error: {error_msg}")
            
            if error_code == "ResourceNotFoundException":
                print(f"[ConversationManager] Table '{self.table_name}' does not exist in region '{self.region_name}'")
                print(f"[ConversationManager] It will be created automatically on first use, or you can create it manually:")
                print(f"  aws dynamodb create-table --table-name {self.table_name} --region {self.region_name} \\")
                print(f"    --attribute-definitions AttributeName=session_id,AttributeType=S AttributeName=timestamp,AttributeType=N \\")
                print(f"    --key-schema AttributeName=session_id,KeyType=HASH AttributeName=timestamp,KeyType=RANGE \\")
                print(f"    --billing-mode PAY_PER_REQUEST")
            
            return False
        except Exception as e:
            print(f"[ConversationManager] ✗ Unexpected error testing connection: {e}")
            return False
    
    def list_all_tables(self) -> list:
        """
        List all DynamoDB tables in the region.
        
        Returns:
            List of table names
        """
        try:
            tables = []
            paginator = self.dynamodb.meta.client.get_paginator('list_tables')
            for page in paginator.paginate():
                tables.extend(page.get('TableNames', []))
            
            print(f"[ConversationManager] Found {len(tables)} table(s) in region '{self.region_name}':")
            for table in tables:
                marker = "✓" if table == self.table_name else " "
                print(f"  {marker} {table}")
            
            if self.table_name not in tables:
                print(f"\n[ConversationManager] ⚠ Target table '{self.table_name}' not found in the list above!")
                print(f"[ConversationManager] Check if you're looking in the correct region: {self.region_name}")
            
            return tables
        except Exception as e:
            print(f"[ConversationManager] ✗ Error listing tables: {e}")
            return []
    
    def get_conversation_history(
        self,
        session_id: str,
        limit: int = 10,
        include_system: bool = False
    ) -> List[BaseMessage]:
        """
        Retrieve conversation history for a session.
        
        Args:
            session_id: Unique session identifier
            limit: Maximum number of messages to retrieve (default: 10)
            include_system: Whether to include system messages
        
        Returns:
            List of messages in chronological order
        """
        try:
            response = self.table.query(
                KeyConditionExpression="session_id = :sid",
                ExpressionAttributeValues={":sid": session_id},
                ScanIndexForward=False,  # Most recent first
                Limit=limit * 2  # Get more to filter system messages
            )
            
            messages = []
            for item in response.get("Items", []):
                msg = self._dict_to_message(item)
                
                # Filter system messages if requested
                if not include_system and isinstance(msg, SystemMessage):
                    continue
                
                messages.append(msg)
                
                if len(messages) >= limit:
                    break
            
            # Reverse to get chronological order (oldest first)
            return list(reversed(messages))
            
        except ClientError as e:
            if e.response["Error"]["Code"] == "ResourceNotFoundException":
                return []
            raise
    
    def get_all_conversation_history(
        self,
        session_id: str,
        include_system: bool = False
    ) -> List[BaseMessage]:
        """
        Retrieve all conversation history for a session.
        
        Args:
            session_id: Unique session identifier
            include_system: Whether to include system messages
        
        Returns:
            List of all messages in chronological order
        """
        messages = []
        last_evaluated_key = None
        
        while True:
            query_params = {
                "KeyConditionExpression": "session_id = :sid",
                "ExpressionAttributeValues": {":sid": session_id},
                "ScanIndexForward": True  # Oldest first
            }
            
            if last_evaluated_key:
                query_params["ExclusiveStartKey"] = last_evaluated_key
            
            try:
                response = self.table.query(**query_params)
                
                for item in response.get("Items", []):
                    msg = self._dict_to_message(item)
                    
                    if not include_system and isinstance(msg, SystemMessage):
                        continue
                    
                    messages.append(msg)
                
                last_evaluated_key = response.get("LastEvaluatedKey")
                if not last_evaluated_key:
                    break
                    
            except ClientError as e:
                if e.response["Error"]["Code"] == "ResourceNotFoundException":
                    return []
                raise
        
        return messages
    
    def clear_conversation(self, session_id: str):
        """
        Delete all messages for a session.
        
        Args:
            session_id: Unique session identifier
        """
        messages = self.get_all_conversation_history(session_id, include_system=True)
        
        with self.table.batch_writer() as batch:
            for item in self.table.query(
                KeyConditionExpression="session_id = :sid",
                ExpressionAttributeValues={":sid": session_id}
            ).get("Items", []):
                batch.delete_item(
                    Key={
                        "session_id": item["session_id"],
                        "timestamp": item["timestamp"]
                    }
                )

