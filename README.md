# Me Agent - Multi-Agent System with LangGraph & AWS Bedrock

A multi-agent system built with LangGraph and AWS Bedrock that provides:
1. **About Me Agent** - Answers questions about you using grounded data only
2. **Cover Letter Agent** - Generates tailored cover letters based on job descriptions

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Supervisor/Router                       │
│         (Routes queries to appropriate agent)                │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
┌─────────────────┐     ┌─────────────────────┐
│  About Me Agent │     │ Cover Letter Agent  │
│                 │     │                     │
│ • Profile info  │     │ • JD analysis       │
│ • Work history  │     │ • Letter generation │
│ • Projects      │     │ • Personalization   │
│ • Skills        │     │                     │
│                 │     │ Uses About Me data  │
│ GROUNDED DATA   │     │ for personalization │
│ ONLY            │     │                     │
└─────────────────┘     └─────────────────────┘
```

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure AWS credentials**
   
   Set up your AWS credentials with Bedrock access:
   ```bash
   export AWS_ACCESS_KEY_ID=your_access_key
   export AWS_SECRET_ACCESS_KEY=your_secret_key
   export AWS_DEFAULT_REGION=us-east-1
   ```
   
   Or use AWS CLI profile configuration.

3. **Customize your profile**
   
   Edit `data/profile.json` with your personal information, work experience, and projects.

## Usage

### Interactive CLI
```bash
python main.py
```

### Programmatic Usage
```python
from src.graph import create_agent_graph

graph = create_agent_graph()

# Ask about yourself
result = graph.invoke({
    "messages": [{"role": "user", "content": "Tell me about your work experience"}]
})

# Generate a cover letter
result = graph.invoke({
    "messages": [{"role": "user", "content": "Generate a cover letter for: [paste JD here]"}]
})
```

## Project Structure

```
me-agent/
├── data/
│   └── profile.json          # Your grounded profile data
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── about_me.py       # About Me Agent
│   │   └── cover_letter.py   # Cover Letter Agent
│   ├── graph.py              # LangGraph workflow
│   ├── llm.py                # Bedrock LLM configuration
│   └── state.py              # Shared state definitions
├── main.py                   # CLI entry point
├── requirements.txt
└── README.md
```

## Conversation History (DynamoDB)

The system supports multi-turn conversations with history stored in DynamoDB. Each IP address gets its own session, maintaining conversation context across requests.

### Features
- **IP-based session management**: Same IP = same conversation session
- **Last 10 messages in context**: Automatically includes previous 10 messages
- **Lambda-ready**: Stateless design perfect for serverless deployment
- **Automatic cleanup**: TTL-based expiration (30 days default)

### DynamoDB Setup

The table is created automatically on first use, or you can create it manually:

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

### Lambda Deployment

Use `lambda_handler.py` for Lambda deployment. The handler automatically:
- Extracts IP from API Gateway events
- Generates session IDs from IP addresses
- Loads conversation history (last 10 messages)
- Saves new messages to DynamoDB

Example API Gateway event:
```json
{
  "requestContext": {
    "http": {
      "sourceIp": "123.45.67.89"
    }
  },
  "body": "{\"message\": \"Tell me about your experience\"}"
}
```

## Customization

### Adding more agents
Create a new agent in `src/agents/` and register it in `src/graph.py`.

### Changing LLM model
Update the model ID in `src/llm.py` to use different Bedrock models. The default is Meta Llama 3 8B Instruct (`meta.llama3-8b-instruct-v1:0`).

You can also set the `BEDROCK_MODEL_ID` environment variable to use a different model. Other popular options:
- `meta.llama3-70b-instruct-v1:0` - Larger, more capable model
- `amazon.titan-text-express-v1` - Amazon Titan model
- `mistral.mixtral-8x7b-instruct-v0:1` - Mistral Mixtral model
- `cohere.command-text-v14` - Cohere Command model

### Conversation History Settings

Adjust history limit when creating the graph:
```python
from src.graph import create_agent_graph
from src.conversation_manager import ConversationManager

conversation_manager = ConversationManager(
    table_name="me-agent-conversations",
    ttl_days=30  # Change expiration time
)

graph = create_agent_graph(
    conversation_manager=conversation_manager,
    history_limit=10  # Number of previous messages to include
)
```

