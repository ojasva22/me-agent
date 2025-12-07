# Deployment Guide - Lambda with DynamoDB

This guide explains how to deploy the Me Agent system to AWS Lambda with DynamoDB conversation history.

## Architecture

```
API Gateway → Lambda → Bedrock (LLM)
                ↓
            DynamoDB (Conversation History)
```

## Prerequisites

1. AWS Account with:
   - Bedrock access (request model access if needed)
   - DynamoDB permissions
   - Lambda execution role with proper permissions

2. Required IAM Permissions:
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Effect": "Allow",
         "Action": [
           "bedrock:InvokeModel",
           "dynamodb:PutItem",
           "dynamodb:GetItem",
           "dynamodb:Query",
           "dynamodb:DeleteItem",
           "dynamodb:CreateTable"
         ],
         "Resource": "*"
       }
     ]
   }
   ```

## Step 1: Create DynamoDB Table

```bash
aws dynamodb create-table \
    --table-name me-agent-conversations \
    --attribute-definitions \
        AttributeName=session_id,AttributeType=S \
        AttributeName=timestamp,AttributeType=N \
    --key-schema \
        AttributeName=session_id,KeyType=HASH \
        AttributeName=timestamp,KeyType=RANGE \
    --billing-mode PAY_PER_REQUEST
```

## Step 2: Package Lambda Function

Create a deployment package:

```bash
# Create deployment directory
mkdir lambda-package
cd lambda-package

# Install dependencies
pip install -r ../requirements.txt -t .

# Copy source code
cp -r ../src .
cp ../lambda_handler.py .
cp -r ../data .

# Create zip
zip -r ../me-agent-lambda.zip .
```

## Step 3: Create Lambda Function

```bash
aws lambda create-function \
    --function-name me-agent \
    --runtime python3.11 \
    --role arn:aws:iam::YOUR_ACCOUNT:role/lambda-execution-role \
    --handler lambda_handler.lambda_handler \
    --zip-file fileb://me-agent-lambda.zip \
    --timeout 300 \
    --memory-size 512 \
    --environment Variables="{
        AWS_DEFAULT_REGION=us-east-1,
        BEDROCK_MODEL_ID=meta.llama3-8b-instruct-v1:0
    }"
```

## Step 4: Create API Gateway

### Option A: HTTP API (Recommended)

```bash
# Create API
aws apigatewayv2 create-api \
    --name me-agent-api \
    --protocol-type HTTP

# Create integration
aws apigatewayv2 create-integration \
    --api-id YOUR_API_ID \
    --integration-type AWS_PROXY \
    --integration-uri arn:aws:lambda:REGION:ACCOUNT:function:me-agent

# Create route
aws apigatewayv2 create-route \
    --api-id YOUR_API_ID \
    --route-key "POST /chat" \
    --target integrations/YOUR_INTEGRATION_ID
```

### Option B: REST API

Use AWS Console or CloudFormation/SAM to create REST API with Lambda proxy integration.

## Step 5: Test the Deployment

```bash
curl -X POST https://YOUR_API_URL/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Tell me about your work experience"}'
```

## Session Management

### How It Works

1. **IP Extraction**: Lambda extracts client IP from API Gateway event
2. **Session ID Generation**: IP address is hashed to create deterministic session ID
3. **History Loading**: Last 10 messages for that session are loaded from DynamoDB
4. **Context Enrichment**: Previous messages are added to current conversation
5. **Response Generation**: Agent processes with full context
6. **History Saving**: New messages are saved to DynamoDB

### Session ID Format

- Format: `ip-{hash}`
- Same IP = Same Session ID = Same Conversation History
- Different IP = Different Session ID = New Conversation

### Example Flow

```
Request 1 (IP: 1.2.3.4):
  "Tell me about your experience"
  → Session ID: ip-abc123...
  → History: [] (empty)
  → Response: "I have experience at..."

Request 2 (IP: 1.2.3.4):
  "What about at Amazon?"
  → Session ID: ip-abc123... (same)
  → History: [previous Q&A]
  → Response: "At Amazon, I worked on..." (with context)

Request 3 (IP: 5.6.7.8):
  "Tell me about your experience"
  → Session ID: ip-xyz789... (different)
  → History: [] (new session)
  → Response: "I have experience at..." (fresh start)
```

## Environment Variables

Set in Lambda configuration:

- `AWS_DEFAULT_REGION`: AWS region (e.g., `us-east-1`)
- `BEDROCK_MODEL_ID`: Bedrock model ID (default: `meta.llama3-8b-instruct-v1:0`)
- `DYNAMODB_TABLE_NAME`: DynamoDB table name (default: `me-agent-conversations`)

## Monitoring

### CloudWatch Metrics

Monitor:
- Lambda invocations
- Lambda errors
- DynamoDB read/write capacity
- API Gateway 4xx/5xx errors

### CloudWatch Logs

Lambda automatically logs:
- Session ID generation
- Conversation history loading
- Agent responses
- Errors

## Cost Optimization

1. **DynamoDB**: PAY_PER_REQUEST billing (no provisioned capacity)
2. **TTL**: Automatic cleanup after 30 days (configurable)
3. **Lambda**: Use appropriate memory/timeout settings
4. **Bedrock**: Pay per token usage

## Troubleshooting

### "Could not determine client IP address"
- Check API Gateway event structure
- Verify `X-Forwarded-For` headers if behind proxy
- Check CloudFront configuration if using CloudFront

### "ResourceNotFoundException" for DynamoDB
- Table doesn't exist - will be auto-created on first use
- Check IAM permissions for DynamoDB

### Conversation history not working
- Verify DynamoDB table exists
- Check IAM permissions
- Verify session_id is being passed correctly
- Check CloudWatch logs for errors

## Security Considerations

1. **IP-based sessions**: Users behind same NAT/proxy share sessions
2. **API Authentication**: Add API keys or Cognito authentication
3. **Rate Limiting**: Implement rate limiting at API Gateway
4. **Data Privacy**: Consider encryption at rest for DynamoDB
5. **VPC**: Deploy Lambda in VPC if needed for private resources

