"""Session management with IP-based identification."""

import hashlib
from typing import Optional
from datetime import datetime


class SessionManager:
    """
    Manages session IDs with IP-based identification.
    Same IP address = same session (conversation history).
    """
    
    @staticmethod
    def generate_session_id_from_ip(
        ip_address: str,
        user_agent: Optional[str] = None,
        additional_context: Optional[str] = None
    ) -> str:
        """
        Generate a deterministic session ID from IP address.
        
        Args:
            ip_address: Client IP address
            user_agent: Optional user agent string
            additional_context: Optional additional context (e.g., API key)
        
        Returns:
            Session ID in format: ip-{hash}
        """
        # Normalize IP (handle IPv6, remove port if present)
        ip = ip_address.split(':')[0].strip()
        
        # Create hash input
        hash_input = ip
        if user_agent:
            hash_input += f"|{user_agent}"
        if additional_context:
            hash_input += f"|{additional_context}"
        
        # Generate deterministic hash (first 16 chars for readability)
        hash_value = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        
        return f"ip-{hash_value}"
    
    @staticmethod
    def extract_ip_from_lambda_event(event: dict) -> Optional[str]:
        """
        Extract client IP from Lambda/API Gateway event.
        
        Args:
            event: Lambda event dictionary
        
        Returns:
            IP address or None if not found
        """
        # Try multiple sources (API Gateway provides IP in different places)
        
        # Method 1: API Gateway v2 (HTTP API)
        if "requestContext" in event:
            ctx = event["requestContext"]
            # HTTP API
            if "http" in ctx:
                source_ip = ctx.get("http", {}).get("sourceIp")
                if source_ip:
                    return source_ip
            # REST API
            if "identity" in ctx:
                source_ip = ctx.get("identity", {}).get("sourceIp")
                if source_ip:
                    return source_ip
        
        # Method 2: Direct headers (X-Forwarded-For, X-Real-IP)
        headers = event.get("headers", {})
        if isinstance(headers, dict):
            # X-Forwarded-For can have multiple IPs, take the first
            forwarded_for = headers.get("X-Forwarded-For") or headers.get("x-forwarded-for")
            if forwarded_for:
                return forwarded_for.split(",")[0].strip()
            
            # X-Real-IP
            real_ip = headers.get("X-Real-IP") or headers.get("x-real-ip")
            if real_ip:
                return real_ip
        
        # Method 3: CloudFront (if using CloudFront)
        if "requestContext" in event:
            cf = event.get("requestContext", {}).get("identity", {})
            source_ip = cf.get("sourceIp")
            if source_ip:
                return source_ip
        
        return None
    
    @staticmethod
    def extract_user_agent_from_lambda_event(event: dict) -> Optional[str]:
        """Extract User-Agent from Lambda event."""
        headers = event.get("headers", {})
        if isinstance(headers, dict):
            return headers.get("User-Agent") or headers.get("user-agent")
        return None
    
    @staticmethod
    def extract_ip_from_request(request_data: dict) -> Optional[str]:
        """
        Extract IP from various request formats.
        
        Supports:
        - Lambda/API Gateway events
        - Flask request objects (dict-like)
        - FastAPI request objects (dict-like)
        - Direct IP string
        """
        # If it's already a string, return it
        if isinstance(request_data, str):
            return request_data
        
        # Lambda/API Gateway
        return SessionManager.extract_ip_from_lambda_event(request_data)

