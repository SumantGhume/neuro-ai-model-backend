import pytest
import httpx

@pytest.mark.asyncio
async def test_health_check(async_client: httpx.AsyncClient):
    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "models_ready" in data
    assert "hardware" in data
    assert "cpu_percent" in data["hardware"]

@pytest.mark.asyncio
async def test_root_endpoint(async_client: httpx.AsyncClient):
    response = await async_client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
