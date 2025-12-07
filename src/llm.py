"""AWS Bedrock LLM configuration."""

import os
from langchain_aws import ChatBedrock


def get_bedrock_llm(
    model_id: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096
) -> ChatBedrock:
    """
    Initialize and return an AWS Bedrock LLM.
    
    Args:
        model_id: The Bedrock model ID. Defaults to Meta Llama 3 8B Instruct.
        temperature: Sampling temperature (0.0 to 1.0).
        max_tokens: Maximum tokens in the response.
    
    Returns:
        ChatBedrock: Configured Bedrock chat model.
    
    Raises:
        ValueError: If model_id is empty or invalid
        Exception: If Bedrock initialization fails
    """
    if model_id is None:
        model_id = os.getenv(
            "BEDROCK_MODEL_ID", 
            "meta.llama3-8b-instruct-v1:0"
        )
    
    if not model_id or not model_id.strip():
        raise ValueError(
            "Bedrock model_id is required. Set BEDROCK_MODEL_ID environment variable "
            "or pass model_id parameter."
        )
    
    region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    
    if not region:
        raise ValueError(
            "AWS region is required. Set AWS_DEFAULT_REGION environment variable."
        )
    
    try:
        print(f"[LLM] Initializing Bedrock LLM:")
        print(f"  Model ID: {model_id}")
        print(f"  Region: {region}")
        print(f"  Temperature: {temperature}")
        print(f"  Max Tokens: {max_tokens}")
        
        llm = ChatBedrock(
            model_id=model_id,
            region_name=region,
            model_kwargs={
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        
        print(f"[LLM] ✓ Bedrock LLM initialized successfully")
        return llm
        
    except Exception as e:
        error_msg = str(e)
        print(f"[LLM] ✗ Error initializing Bedrock LLM: {error_msg}")
        
        # Provide helpful error messages
        if "credentials" in error_msg.lower() or "authentication" in error_msg.lower():
            raise Exception(
                "AWS credentials not configured. Please set AWS_ACCESS_KEY_ID and "
                "AWS_SECRET_ACCESS_KEY environment variables or configure AWS CLI."
            ) from e
        elif "model" in error_msg.lower() or "not found" in error_msg.lower():
            raise Exception(
                f"Bedrock model '{model_id}' not found or not accessible in region '{region}'. "
                "Check if the model is available in your AWS account and region."
            ) from e
        else:
            raise Exception(
                f"Failed to initialize Bedrock LLM: {error_msg}. "
                "Check AWS credentials, region, and model availability."
            ) from e


def get_bedrock_llm_for_grounding(model_id: str | None = None) -> ChatBedrock:
    """
    Get a Bedrock LLM configured for grounded responses (low temperature).
    
    This configuration is ideal for the About Me agent where we want
    factual, grounded responses without creative embellishment.
    """
    return get_bedrock_llm(
        model_id=model_id,
        temperature=0.1,  # Low temperature for factual responses
        max_tokens=2048
    )


def get_bedrock_llm_for_generation(model_id: str | None = None) -> ChatBedrock:
    """
    Get a Bedrock LLM configured for creative generation.
    
    This configuration is ideal for the Cover Letter agent where we want
    more creative and personalized content generation.
    """
    return get_bedrock_llm(
        model_id=model_id,
        temperature=0.7,  # Higher temperature for creative writing
        max_tokens=4096
    )

