"""AWS Bedrock LLM configuration."""

import os
import time
from typing import Optional
from langchain_aws import ChatBedrock
from botocore.exceptions import ClientError, BotoCoreError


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
        ValueError: If model_id is empty, invalid, or parameters are out of range
        FileNotFoundError: If AWS credentials are missing
        PermissionError: If AWS credentials lack Bedrock permissions
        ConnectionError: If unable to connect to Bedrock service
        Exception: If Bedrock initialization fails for other reasons
    """


    print(f"[LLM] Initializing Bedrock LLM with model_id: {model_id}")
    print(f"[LLM] ===== Initializing Bedrock LLM =====")
    init_start = time.time()
    
    # Validate and get model_id
    print(f"[LLM] [STEP 1/4] Validating model_id...")
    if model_id is None:
        model_id = os.getenv(
            "BEDROCK_MODEL_ID", 
            "us.meta.llama3-1-8b-instruct-v1:0"
        )
        print(f"[LLM]   Using model_id from environment/default: {model_id}")
    else:
        print(f"[LLM]   Using provided model_id: {model_id}")
    
    if not model_id or not model_id.strip():
        error_msg = "Bedrock model_id is required. Set BEDROCK_MODEL_ID environment variable or pass model_id parameter."
        print(f"[LLM] ✗ {error_msg}")
        raise ValueError(error_msg)
    
    model_id = model_id.strip()
    
    # Validate temperature
    print(f"[LLM] [STEP 2/4] Validating parameters...")
    if not isinstance(temperature, (int, float)) or temperature < 0.0 or temperature > 1.0:
        error_msg = f"Temperature must be between 0.0 and 1.0, got {temperature}"
        print(f"[LLM] ✗ {error_msg}")
        raise ValueError(error_msg)
    
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        error_msg = f"max_tokens must be a positive integer, got {max_tokens}"
        print(f"[LLM] ✗ {error_msg}")
        raise ValueError(error_msg)
    
    print(f"[LLM]   Temperature: {temperature}")
    print(f"[LLM]   Max Tokens: {max_tokens}")
    
    # Get and validate region
    print(f"[LLM] [STEP 3/4] Determining AWS region...")
    region = "us-east-2"
    
    if not region or not region.strip():
        error_msg = "AWS region is required. Set AWS_REGION or AWS_DEFAULT_REGION environment variable."
        print(f"[LLM] ✗ {error_msg}")
        raise ValueError(error_msg)
    
    region = region.strip()
    print(f"[LLM]   Region: {region}")
    
    # Check AWS credentials availability
    print(f"[LLM] [STEP 4/4] Checking AWS credentials...")
    try:
        import boto3
        try:
            bedrock_client = boto3.client("bedrock-runtime", region_name=region)
            print(f"[LLM]   ✓ Bedrock client created successfully")          
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            if error_code == "AccessDeniedException":
                error_msg = f"Access denied to Bedrock in region '{region}'. Check IAM permissions for bedrock:InvokeModel."
                print(f"[LLM] ✗ {error_msg}")
                raise PermissionError(error_msg) from e
            else:
                raise
        except BotoCoreError as e:
            error_msg = f"Failed to create Bedrock client: {str(e)}"
            print(f"[LLM] ✗ {error_msg}")
            raise ConnectionError(error_msg) from e
        except Exception as e:
            error_msg = f"Unexpected error creating Bedrock client: {str(e)}"
            print(f"[LLM] ✗ {error_msg}")
            print(f"[LLM]   Error type: {type(e).__name__}")
            raise ConnectionError(error_msg) from e
            
    except ImportError:
        error_msg = "boto3 is not installed. Install it with: pip install boto3"
        print(f"[LLM] ✗ {error_msg}")
        raise ImportError(error_msg)
    except Exception as e:
        if isinstance(e, (FileNotFoundError, PermissionError, ConnectionError, ImportError)):
            raise
        error_msg = f"Unexpected error checking AWS credentials: {str(e)}"
        print(f"[LLM] ✗ {error_msg}")
        raise Exception(error_msg) from e
    
    # Initialize ChatBedrock
    print(f"[LLM] Initializing ChatBedrock...")
    llm_init_start = time.time()
    
    try:
        print(f"[LLM]   Model ID: {model_id}")
        print(f"[LLM]   Region: {region}")
        print(f"[LLM]   Temperature: {temperature}")
        print(f"[LLM]   Max Tokens: {max_tokens}")

        llm = ChatBedrock(
            model_id=model_id,
            client=bedrock_client,
            model_kwargs={
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        
        print(f"[LLM]   [TIMING] ChatBedrock() call completed at {time.time():.3f}")
        
        # Verify the LLM object was created
        if llm is None:
            raise ValueError("ChatBedrock returned None")
        
        print(f"[LLM]   ✓ ChatBedrock instance created")
        print(f"[LLM]   Verifying LLM object attributes...")
        
        # Try to access a property to ensure it's fully initialized
        # But don't trigger any network calls
        try:
            # Just check if the object has expected attributes without calling them
            if hasattr(llm, 'model_id'):
                print(f"[LLM]   ✓ LLM has model_id attribute")
            if hasattr(llm, 'client'):
                print(f"[LLM]   ✓ LLM has client attribute")
            print(f"[LLM]   ✓ LLM object verified (no network calls made)")
        except Exception as verify_error:
            print(f"[LLM]   ⚠️  Warning: LLM verification failed: {verify_error}")
            # Continue anyway as this might not be critical
        
        llm_init_duration = time.time() - llm_init_start
        init_duration = time.time() - init_start
        
        if llm_init_duration > 5.0:
            print(f"[LLM]   ⚠️  WARNING: ChatBedrock initialization took {llm_init_duration:.2f}s (unusually slow)")
        
        print(f"[LLM] ✓ ChatBedrock initialized in {llm_init_duration:.2f}s")
        print(f"[LLM] ✓ Total initialization time: {init_duration:.2f}s")
        print(f"[LLM] ===== Bedrock LLM Ready =====")
        return llm
        
    except ClientError as e:
        llm_init_duration = time.time() - llm_init_start
        error_code = e.response.get("Error", {}).get("Code", "Unknown")
        error_message = e.response.get("Error", {}).get("Message", str(e))
        
        print(f"[LLM] ✗ AWS ClientError after {llm_init_duration:.2f}s")
        print(f"[LLM]   Error Code: {error_code}")
        print(f"[LLM]   Error Message: {error_message}")
        
        if error_code == "ValidationException":
            error_msg = (
                f"Invalid model configuration: {error_message}. "
                f"Model '{model_id}' may not be available in region '{region}' or the model ID format is incorrect."
            )
            raise ValueError(error_msg) from e
        elif error_code == "AccessDeniedException":
            error_msg = (
                f"Access denied to Bedrock model '{model_id}' in region '{region}'. "
                "Check IAM permissions for bedrock:InvokeModel and ensure you have requested access to the model."
            )
            raise PermissionError(error_msg) from e
        elif error_code == "ResourceNotFoundException":
            error_msg = (
                f"Bedrock model '{model_id}' not found in region '{region}'. "
                "Check if the model is available in your AWS account and region."
            )
            raise FileNotFoundError(error_msg) from e
        elif error_code == "ThrottlingException":
            error_msg = (
                f"Bedrock service is throttling requests. "
                "Please retry after a short delay."
            )
            raise ConnectionError(error_msg) from e
        else:
            error_msg = (
                f"AWS Bedrock error ({error_code}): {error_message}. "
                f"Model: {model_id}, Region: {region}"
            )
            raise Exception(error_msg) from e
            
    except BotoCoreError as e:
        llm_init_duration = time.time() - llm_init_start
        error_msg = f"Boto3 core error initializing Bedrock LLM: {str(e)}"
        print(f"[LLM] ✗ {error_msg} (after {llm_init_duration:.2f}s)")
        raise ConnectionError(error_msg) from e
        
    except ValueError as e:
        # Re-raise ValueError as-is (from parameter validation)
        raise
        
    except TimeoutError as e:
        llm_init_duration = time.time() - llm_init_start
        error_msg = f"Timeout initializing ChatBedrock after {llm_init_duration:.2f}s: {str(e)}"
        print(f"[LLM] ✗ {error_msg}")
        print(f"[LLM]   This usually indicates:")
        print(f"[LLM]   - Network connectivity issues")
        print(f"[LLM]   - Bedrock service unavailable in region '{region}'")
        print(f"[LLM]   - Lambda timeout settings too low")
        raise ConnectionError(error_msg) from e
        
    except KeyboardInterrupt as e:
        llm_init_duration = time.time() - llm_init_start
        error_msg = f"Interrupted during ChatBedrock initialization after {llm_init_duration:.2f}s"
        print(f"[LLM] ✗ {error_msg}")
        raise Exception(error_msg) from e
        
    except Exception as e:
        llm_init_duration = time.time() - llm_init_start
        error_msg = str(e)
        error_type = type(e).__name__
        print(f"[LLM] ✗ Unexpected error ({error_type}) after {llm_init_duration:.2f}s: {error_msg}")
        print(f"[LLM]   [TIMING] Error occurred at {time.time():.3f}")
        
        # If it took a very long time, it might be a timeout/hanging issue
        if llm_init_duration > 10.0:
            print(f"[LLM]   ⚠️  WARNING: Initialization took {llm_init_duration:.2f}s before error")
            print(f"[LLM]   This suggests the process may have been hanging/stuck")
        
        # Provide helpful error messages for common cases
        if "credentials" in error_msg.lower() or "authentication" in error_msg.lower():
            raise FileNotFoundError(
                "AWS credentials not configured. Please set AWS_ACCESS_KEY_ID and "
                "AWS_SECRET_ACCESS_KEY environment variables or configure AWS CLI."
            ) from e
        elif "model" in error_msg.lower() or "not found" in error_msg.lower() or "invalid" in error_msg.lower():
            raise ValueError(
                f"Bedrock model '{model_id}' not found or invalid in region '{region}'. "
                "Check if the model is available in your AWS account and region."
            ) from e
        elif "timeout" in error_msg.lower() or "connection" in error_msg.lower() or "timed out" in error_msg.lower():
            raise ConnectionError(
                f"Failed to connect to Bedrock service in region '{region}': {error_msg}"
            ) from e
        else:
            raise Exception(
                f"Failed to initialize Bedrock LLM: {error_msg}. "
                f"Model: {model_id}, Region: {region}. "
                f"Initialization took {llm_init_duration:.2f}s before failing. "
                "Check AWS credentials, region, and model availability."
            ) from e


def get_bedrock_llm_for_grounding(model_id: str | None = None) -> ChatBedrock:
    """
    Get a Bedrock LLM configured for grounded responses (low temperature).
    
    This configuration is ideal for the About Me agent where we want
    factual, grounded responses without creative embellishment.
    
    Args:
        model_id: Optional model ID override.
    
    Returns:
        ChatBedrock: Configured Bedrock chat model with low temperature.
    
    Raises:
        Same exceptions as get_bedrock_llm()
    """
    print(f"[LLM] Creating Bedrock LLM for grounding (temperature=0.1, max_tokens=2048)")
    try:
        llm = get_bedrock_llm(
            model_id=model_id,
            temperature=0.1,  # Low temperature for factual responses
            max_tokens=2048
        )
        print(f"[LLM] ✓ Grounding LLM ready")
        return llm
    except Exception as e:
        print(f"[LLM] ✗ Failed to create grounding LLM: {str(e)}")
        raise


def get_bedrock_llm_for_generation(model_id: str | None = None) -> ChatBedrock:
    """
    Get a Bedrock LLM configured for creative generation.
    
    This configuration is ideal for the Cover Letter agent where we want
    more creative and personalized content generation.
    
    Args:
        model_id: Optional model ID override.
    
    Returns:
        ChatBedrock: Configured Bedrock chat model with higher temperature.
    
    Raises:
        Same exceptions as get_bedrock_llm()
    """
    print(f"[LLM] Creating Bedrock LLM for generation (temperature=0.7, max_tokens=4096)")
    try:
        llm = get_bedrock_llm(
            model_id=model_id,
            temperature=0.7,  # Higher temperature for creative writing
            max_tokens=4096
        )
        print(f"[LLM] ✓ Generation LLM ready")
        return llm
    except Exception as e:
        print(f"[LLM] ✗ Failed to create generation LLM: {str(e)}")
        raise

