import os
from unittest.mock import patch
import pytest

# Simulated LLM Client for demonstration
class SimpleLLMClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("LLM_API_KEY", "dummy-key")

    def generate_response(self, prompt: str) -> str:
        # In real life, this makes an expensive network call to OpenAI/Anthropic
        raise NotImplementedError("Network call should not happen during unit tests!")

# Business logic function that uses the LLM client
def analyze_sentiment(client: SimpleLLMClient, text: str) -> str:
    prompt = f"Analyze sentiment of this text: {text}"
    response = client.generate_response(prompt)
    return response.strip().upper()


# --- PYTEST UNIT TESTS WITH ZERO COST ---

@patch.object(SimpleLLMClient, "generate_response")
def class_mock_test(mock_generate):
    # Setup the mock to return a fake response instantly with zero cost
    mock_generate.return_value = "POSITIVE"

    client = SimpleLLMClient(api_key="fake-key")
    result = analyze_sentiment(client, "This product is amazing!")

    # Assertions
    assert result == "POSITIVE"
    mock_generate.assert_called_once()


@pytest.fixture
">
def mock_llm():
    with patch.object(SimpleLLMClient, "generate_response") as mock:
        mock.return_value = "NEUTRAL"
        yield mock

def test_sentiment_with_fixture(mock_llm):
    client = SimpleLLMClient(api_key="fake-key")
    result = analyze_sentiment(client, "It is just an ordinary item.")
    
    assert result == "NEUTRAL"
    print("\nTest passed successfully with zero API cost!")
