#!/usr/bin/env python3
"""
Script to check DynamoDB table status and list all tables.

This helps verify where messages are being saved.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.conversation_manager import ConversationManager
import os

def main():
    print("=" * 60)
    print("DynamoDB Table Checker")
    print("=" * 60)
    
    # Get configuration
    table_name = os.getenv("DYNAMODB_TABLE_NAME", "me-agent-conversations")
    region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    
    print(f"\nConfiguration:")
    print(f"  Table Name: {table_name}")
    print(f"  Region: {region}")
    print(f"  AWS_ACCESS_KEY_ID: {'Set' if os.getenv('AWS_ACCESS_KEY_ID') else 'Not Set'}")
    print(f"  AWS_SECRET_ACCESS_KEY: {'Set' if os.getenv('AWS_SECRET_ACCESS_KEY') else 'Not Set'}")
    
    # Initialize manager
    try:
        manager = ConversationManager(table_name=table_name)
        print(f"\n✓ ConversationManager initialized")
    except Exception as e:
        print(f"\n✗ Failed to initialize: {e}")
        return
    
    # List all tables
    print(f"\n" + "=" * 60)
    print("1. Listing All Tables in Region")
    print("=" * 60)
    tables = manager.list_all_tables()
    
    # Test connection
    print(f"\n" + "=" * 60)
    print("2. Testing Table Connection")
    print("=" * 60)
    if manager.test_connection():
        print(f"\n✓ Table exists and is accessible")
        
        # Try to get item count
        try:
            response = manager.table.scan(Select='COUNT')
            item_count = response.get('Count', 0)
            print(f"\nCurrent item count in table: {item_count}")
        except Exception as e:
            print(f"\nCould not get item count: {e}")
    else:
        print(f"\n✗ Table does not exist or is not accessible")
        print(f"\nThe table will be created automatically when you save the first message,")
        print(f"or you can create it manually using the AWS CLI command shown above.")
    
    print(f"\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Table Name: {table_name}")
    print(f"Region: {region}")
    print(f"Status: {'✓ Exists' if manager.test_connection() else '✗ Not Found'}")
    print(f"\nAWS Console Link:")
    print(f"https://{region}.console.aws.amazon.com/dynamodbv2/home?region={region}#tables")

if __name__ == "__main__":
    main()

