import hmac
from typing import Optional
from fastapi import Header, HTTPException, status, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from app.core.config import settings
from app.core.logger import logger

security_scheme = HTTPBearer(auto_error=False)

async def verify_internal_token(
    x_internal_token: Optional[str] = Header(None, alias="X-Internal-Token"),
    bearer_auth: Optional[HTTPAuthorizationCredentials] = Security(security_scheme)
) -> bool:
    """
    Validates that incoming requests to the FastAPI microservices
    originate strictly from the trusted MERN API Gateway.
    """
    if not settings.REQUIRE_INTERNAL_AUTH:
        return True

    token_to_check = None
    if x_internal_token:
        token_to_check = x_internal_token.strip()
    elif bearer_auth and bearer_auth.credentials:
        token_to_check = bearer_auth.credentials.strip()

    if not token_to_check:
        logger.warning("[Security] Unauthorized request: Missing internal token header")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "UNAUTHORIZED_INTERNAL_CALL",
                "message": "Missing 'X-Internal-Token' or Bearer header for internal AI microservice"
            }
        )

    # Constant-time comparison to prevent timing attacks
    is_valid = hmac.compare_digest(token_to_check, settings.INTERNAL_API_KEY)
    if not is_valid:
        logger.warning("[Security] Unauthorized request: Invalid internal token provided")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "FORBIDDEN_INTERNAL_CALL",
                "message": "Invalid internal service token"
            }
        )

    return True
