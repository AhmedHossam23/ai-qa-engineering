"""Pytest configuration and fixtures."""

import pytest
from unittest.mock import AsyncMock, Mock
from ai_tool_invoke.services import (
    PDFTextExtractor,
    TextSummarizer,
    SimpleTextChunker,
    LanguageDetector,
    WeatherAPIClient,
    ExchangeRateAPIClient,
    OpenAILLMProvider,
)
from ai_tool_invoke.tools import (
    ExtractPDFTextTool,
    SummarizeTextTool,
    SummarizePDFTool,
    DetectLanguageTool,
    FetchWeatherTool,
    FetchExchangeRateTool,
)


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider for testing."""
    mock = AsyncMock(spec=OpenAILLMProvider)
    mock.complete.return_value = "This is a test summary of the provided text."
    return mock


@pytest.fixture
def text_chunker():
    """Real text chunker instance."""
    return SimpleTextChunker()


@pytest.fixture
def text_summarizer(mock_llm_provider):
    """Text summarizer with mock LLM."""
    return TextSummarizer(mock_llm_provider)


@pytest.fixture
def language_detector():
    """Real language detector instance."""
    return LanguageDetector()


@pytest.fixture
def pdf_extractor():
    """PDF text extractor instance."""
    return PDFTextExtractor()


@pytest.fixture
def weather_client():
    """Weather API client instance."""
    return WeatherAPIClient()


@pytest.fixture
def exchange_rate_client():
    """Exchange rate API client instance."""
    return ExchangeRateAPIClient()


@pytest.fixture
def extract_pdf_tool(pdf_extractor):
    """Extract PDF text tool."""
    return ExtractPDFTextTool(pdf_extractor)


@pytest.fixture
def summarize_text_tool(text_summarizer):
    """Summarize text tool."""
    return SummarizeTextTool(text_summarizer)


@pytest.fixture
def summarize_pdf_tool(pdf_extractor, text_summarizer, text_chunker):
    """Summarize PDF tool."""
    return SummarizePDFTool(pdf_extractor, text_summarizer, text_chunker)


@pytest.fixture
def detect_language_tool(language_detector):
    """Detect language tool."""
    return DetectLanguageTool(language_detector)


@pytest.fixture
def fetch_weather_tool(weather_client):
    """Fetch weather tool."""
    return FetchWeatherTool(weather_client)


@pytest.fixture
def fetch_exchange_rate_tool(exchange_rate_client):
    """Fetch exchange rate tool."""
    return FetchExchangeRateTool(exchange_rate_client)
