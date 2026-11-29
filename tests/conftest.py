import pytest
from typing import AsyncGenerator
import httpx
from asgi_lifespan import LifespanManager
from app.main import app
from app.core.config import settings

@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"

@pytest.fixture
def auth_headers():
    return {
        "X-Internal-Token": settings.INTERNAL_API_KEY,
        "Content-Type": "application/json"
    }

@pytest.fixture
async def async_client() -> AsyncGenerator[httpx.AsyncClient, None]:
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
