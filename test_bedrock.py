#!/usr/bin/env python3
"""
Test script to verify AWS Bedrock access and configuration.

Run this to diagnose Bedrock connection issues.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("Testing AWS Bedrock Configuration")
print("=" * 60)

# 1. Check environment variables
print("\n1. Checking Environment Variables...")
aws_key = os.getenv("AWS_ACCESS_KEY_ID")
aws_secret = os.getenv("AWS_SECRET_ACCESS_KEY")
aws_region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
bedrock_model = os.getenv("BEDROCK_MODEL_ID", "meta.llama3-8b-instruct-v1:0")

if aws_key:
    print(f"   ✓ AWS_ACCESS_KEY_ID: {aws_key[:10]}...")
else:
    print(f"   ✗ AWS_ACCESS_KEY_ID: Not set")

if aws_secret:
    print(f"   ✓ AWS_SECRET_ACCESS_KEY: {'*' * 10}...")
else:
    print(f"   ✗ AWS_SECRET_ACCESS_KEY: Not set")

print(f"   ✓ AWS_DEFAULT_REGION: {aws_region}")
print(f"   ✓ BEDROCK_MODEL_ID: {bedrock_model}")

# 2. Test boto3 credentials
print("\n2. Testing AWS Credentials...")
try:
    import boto3
    sts = boto3.client("sts", region_name=aws_region)
    identity = sts.get_caller_identity()
    print(f"   ✓ AWS credentials valid")
    print(f"   Account: {identity.get('Account')}")
    print(f"   User/Role: {identity.get('Arn')}")
except Exception as e:
    print(f"   ✗ AWS credentials invalid: {e}")
    print(f"   Please configure AWS credentials:")
    print(f"     export AWS_ACCESS_KEY_ID=your_key")
    print(f"     export AWS_SECRET_ACCESS_KEY=your_secret")
    sys.exit(1)

# 3. Test Bedrock client
print("\n3. Testing Bedrock Client...")
try:
    bedrock = boto3.client("bedrock", region_name=aws_region)
    print(f"   ✓ Bedrock client created")
except Exception as e:
    print(f"   ✗ Failed to create Bedrock client: {e}")
    sys.exit(1)

# 4. List available models
print("\n4. Checking Available Bedrock Models...")
try:
    response = bedrock.list_foundation_models()
    models = response.get("modelSummaries", [])
    print(f"   ✓ Found {len(models)} available models")
    
    # Check if our model is available
    model_ids = [m.get("modelId", "") for m in models]
    if bedrock_model in model_ids:
        print(f"   ✓ Model '{bedrock_model}' is available")
    else:
        print(f"   ⚠ Model '{bedrock_model}' not found in available models")
        print(f"   Available models (first 5):")
        for model_id in model_ids[:5]:
            print(f"     - {model_id}")
except Exception as e:
    error_msg = str(e)
    if "AccessDenied" in error_msg or "UnauthorizedOperation" in error_msg:
        print(f"   ✗ Access denied. Check IAM permissions for bedrock:ListFoundationModels")
    else:
        print(f"   ✗ Error listing models: {e}")

# 5. Test LangChain Bedrock integration
print("\n5. Testing LangChain Bedrock Integration...")
try:
    from langchain_aws import ChatBedrock
    
    print(f"   Initializing ChatBedrock with model: {bedrock_model}")
    llm = ChatBedrock(
        model_id=bedrock_model,
        region_name=aws_region,
        model_kwargs={
            "temperature": 0.7,
            "max_tokens": 100,
        }
    )
    print(f"   ✓ ChatBedrock initialized")
    
    # Try a simple invoke
    print(f"   Testing model invocation...")
    response = llm.invoke("Say 'Hello' in one word.")
    print(f"   ✓ Model response: {response.content}")
    
except Exception as e:
    error_msg = str(e)
    print(f"   ✗ Error: {error_msg}")
    
    if "Required parameter" in error_msg or "name" in error_msg.lower():
        print(f"\n   This error usually means:")
        print(f"   - Model ID format is incorrect")
        print(f"   - Model is not available in the region")
        print(f"   - Missing required parameters in model_kwargs")
    elif "credentials" in error_msg.lower():
        print(f"\n   Credentials issue. Check AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
    elif "AccessDenied" in error_msg:
        print(f"\n   Access denied. Check IAM permissions for bedrock:InvokeModel")
    else:
        print(f"\n   Unknown error. Check AWS Console for Bedrock model access.")
    
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ All Bedrock tests passed!")
print("=" * 60)

