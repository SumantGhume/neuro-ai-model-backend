import pytest
import httpx

@pytest.mark.asyncio
async def test_llm_chat_unauthorized(async_client: httpx.AsyncClient):
    payload = {
        "model": "qwen2.5:7b",
        "messages": [{"role": "user", "content": "Hello NeuroAI"}]
    }
    # No auth header passed
    response = await async_client.post("/api/v1/llm/chat", json=payload)
    assert response.status_code == 401

@pytest.mark.asyncio
async def test_llm_chat_completion(async_client: httpx.AsyncClient, auth_headers: dict):
    payload = {
        "model": "qwen2.5:7b",
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "Explain neural networks in one sentence."}
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }
    response = await async_client.post("/api/v1/llm/chat", json=payload, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert "choices" in data
    assert len(data["choices"]) > 0
    assert "content" in data["choices"][0]["message"]
    assert "usage" in data
    assert data["usage"]["total_tokens"] > 0
