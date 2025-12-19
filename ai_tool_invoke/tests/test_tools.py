"""Unit tests for tool implementations."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from ai_tool_invoke.tools import (
    ExtractPDFTextTool,
    SummarizeTextTool,
    SummarizePDFTool,
    DetectLanguageTool,
    FetchWeatherTool,
    FetchExchangeRateTool,
)
from ai_tool_invoke.interfaces import ToolResult


class TestExtractPDFTextTool:
    """Test ExtractPDFTextTool."""

    def test_tool_properties(self, extract_pdf_tool):
        """Test tool name and description."""
        assert extract_pdf_tool.name == "extract_pdf_text"
        assert extract_pdf_tool.description != ""

    def test_get_schema(self, extract_pdf_tool):
        """Test tool schema generation."""
        schema = extract_pdf_tool.get_schema()

        assert schema["name"] == "extract_pdf_text"
        assert "parameters" in schema
        assert "source" in schema["parameters"]["properties"]
        assert "source" in schema["parameters"]["required"]

    @pytest.mark.asyncio
    async def test_execute_with_nonexistent_file(self, extract_pdf_tool):
        """Test execution with non-existent file."""
        result = await extract_pdf_tool.execute(source="/nonexistent/file.pdf")

        assert isinstance(result, ToolResult)
        assert result.success is False
        assert result.error is not None
        assert result.data is None

    @pytest.mark.asyncio
    async def test_execute_success(self, extract_pdf_tool, tmp_path):
        """Test successful execution."""
        # Create a mock extractor that returns success
        mock_extractor = AsyncMock()
        mock_extractor.extract_from_pdf.return_value = {
            "success": True,
            "extracted_text": "Test content",
            "num_pages": 1,
        }

        tool = ExtractPDFTextTool(mock_extractor)
        result = await tool.execute(source="test.pdf")

        assert result.success is True
        assert result.data is not None
        assert result.data["extracted_text"] == "Test content"
        assert result.data["num_pages"] == 1


class TestSummarizeTextTool:
    """Test SummarizeTextTool."""

    def test_tool_properties(self, summarize_text_tool):
        """Test tool name and description."""
        assert summarize_text_tool.name == "summarize_text"
        assert summarize_text_tool.description != ""

    def test_get_schema(self, summarize_text_tool):
        """Test tool schema generation."""
        schema = summarize_text_tool.get_schema()

        assert schema["name"] == "summarize_text"
        assert "parameters" in schema
        assert "text" in schema["parameters"]["properties"]
        assert "system_prompt" in schema["parameters"]["properties"]
        assert "max_length" in schema["parameters"]["properties"]
        assert "text" in schema["parameters"]["required"]

    @pytest.mark.asyncio
    async def test_execute_empty_text(self, summarize_text_tool):
        """Test execution with empty text."""
        result = await summarize_text_tool.execute(text="")

        assert isinstance(result, ToolResult)
        assert result.success is False
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_execute_success(self, summarize_text_tool):
        """Test successful execution."""
        result = await summarize_text_tool.execute(
            text="This is a test document with content."
        )

        assert result.success is True
        assert result.data is not None
        assert "summary" in result.data
        assert "prompt" in result.data
        assert "metadata" in result.data

    @pytest.mark.asyncio
    async def test_execute_with_custom_prompt(self, summarize_text_tool):
        """Test execution with custom system prompt."""
        result = await summarize_text_tool.execute(
            text="Test content",
            system_prompt="Custom prompt",
        )

        assert result.success is True
        assert result.data["prompt"]["system"] == "Custom prompt"

    @pytest.mark.asyncio
    async def test_execute_with_max_length(self, summarize_text_tool):
        """Test execution with max length."""
        result = await summarize_text_tool.execute(
            text="Test content",
            max_length=50,
        )

        assert result.success is True


class TestSummarizePDFTool:
    """Test SummarizePDFTool."""

    def test_tool_properties(self, summarize_pdf_tool):
        """Test tool name and description."""
        assert summarize_pdf_tool.name == "summarize_pdf"
        assert summarize_pdf_tool.description != ""

    def test_get_schema(self, summarize_pdf_tool):
        """Test tool schema generation."""
        schema = summarize_pdf_tool.get_schema()

        assert schema["name"] == "summarize_pdf"
        assert "parameters" in schema
        assert "source" in schema["parameters"]["properties"]
        assert "chunk_size" in schema["parameters"]["properties"]
        assert "stream" in schema["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_execute_extraction_failure(self, text_summarizer, text_chunker):
        """Test handling of extraction failure."""
        mock_extractor = AsyncMock()
        mock_extractor.extract_from_pdf.return_value = {
            "success": False,
            "error": "File not found",
        }

        tool = SummarizePDFTool(mock_extractor, text_summarizer, text_chunker)
        result = await tool.execute(source="nonexistent.pdf")

        assert result.success is False
        assert "error" in result.error.lower() or "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_success_single_chunk(self, text_chunker, mock_llm_provider):
        """Test successful execution with single chunk."""
        # Mock extractor
        mock_extractor = AsyncMock()
        mock_extractor.extract_from_pdf.return_value = {
            "success": True,
            "extracted_text": "Short text that fits in one chunk.",
            "num_pages": 1,
        }

        # Create summarizer with mock LLM
        from ai_tool_invoke.services import TextSummarizer
        summarizer = TextSummarizer(mock_llm_provider)

        tool = SummarizePDFTool(mock_extractor, summarizer, text_chunker)
        result = await tool.execute(source="test.pdf", chunk_size=1000)

        assert result.success is True
        assert result.data is not None
        assert "final_summary" in result.data
        assert "num_chunks" in result.data

    @pytest.mark.asyncio
    async def test_execute_success_multiple_chunks(self, text_chunker, mock_llm_provider):
        """Test successful execution with multiple chunks."""
        # Create long text that will be chunked
        long_text = " ".join([f"This is sentence {i}." for i in range(100)])

        mock_extractor = AsyncMock()
        mock_extractor.extract_from_pdf.return_value = {
            "success": True,
            "extracted_text": long_text,
            "num_pages": 2,
        }

        from ai_tool_invoke.services import TextSummarizer
        summarizer = TextSummarizer(mock_llm_provider)

        tool = SummarizePDFTool(mock_extractor, summarizer, text_chunker)
        result = await tool.execute(source="test.pdf", chunk_size=200)

        assert result.success is True
        assert result.data["num_chunks"] > 1
        assert len(result.data["chunk_summaries"]) > 1

    @pytest.mark.asyncio
    async def test_execute_streaming(self, text_chunker, mock_llm_provider):
        """Test streaming execution."""
        mock_extractor = AsyncMock()
        mock_extractor.extract_from_pdf.return_value = {
            "success": True,
            "extracted_text": "Test content. " * 50,
            "num_pages": 1,
        }

        from ai_tool_invoke.services import TextSummarizer
        summarizer = TextSummarizer(mock_llm_provider)

        tool = SummarizePDFTool(mock_extractor, summarizer, text_chunker)

        chunks_received = []
        async for chunk in tool.execute_streaming(source="test.pdf", chunk_size=100):
            chunks_received.append(chunk)

        assert len(chunks_received) > 0
        assert any("final_summary" in chunk for chunk in chunks_received)


class TestDetectLanguageTool:
    """Test DetectLanguageTool."""

    def test_tool_properties(self, detect_language_tool):
        """Test tool name and description."""
        assert detect_language_tool.name == "detect_language"
        assert detect_language_tool.description != ""

    def test_get_schema(self, detect_language_tool):
        """Test tool schema generation."""
        schema = detect_language_tool.get_schema()

        assert schema["name"] == "detect_language"
        assert "parameters" in schema
        assert "text" in schema["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_execute_english(self, detect_language_tool):
        """Test execution with English text."""
        result = await detect_language_tool.execute(
            text="This is a sample text in English."
        )

        assert result.success is True
        assert result.data["language"] == "en"

    @pytest.mark.asyncio
    async def test_execute_empty_text(self, detect_language_tool):
        """Test execution with empty text."""
        result = await detect_language_tool.execute(text="")

        assert result.success is True
        assert result.data["language"] == "unknown"


class TestFetchWeatherTool:
    """Test FetchWeatherTool."""

    def test_tool_properties(self, fetch_weather_tool):
        """Test tool name and description."""
        assert fetch_weather_tool.name == "fetch_weather"
        assert fetch_weather_tool.description != ""

    def test_get_schema(self, fetch_weather_tool):
        """Test tool schema generation."""
        schema = fetch_weather_tool.get_schema()

        assert schema["name"] == "fetch_weather"
        assert "parameters" in schema
        assert "city" in schema["parameters"]["properties"]
        assert "units" in schema["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_execute_success(self, fetch_weather_tool):
        """Test successful execution."""
        result = await fetch_weather_tool.execute(city="London", units="metric")

        assert result.success is True
        assert result.data is not None
        assert "weather" in result.data
        assert "api_call" in result.data

    @pytest.mark.asyncio
    async def test_execute_default_units(self, fetch_weather_tool):
        """Test execution with default units."""
        result = await fetch_weather_tool.execute(city="Paris")

        assert result.success is True
        assert result.data["weather"]["units"] == "metric"


class TestFetchExchangeRateTool:
    """Test FetchExchangeRateTool."""

    def test_tool_properties(self, fetch_exchange_rate_tool):
        """Test tool name and description."""
        assert fetch_exchange_rate_tool.name == "fetch_exchange_rate"
        assert fetch_exchange_rate_tool.description != ""

    def test_get_schema(self, fetch_exchange_rate_tool):
        """Test tool schema generation."""
        schema = fetch_exchange_rate_tool.get_schema()

        assert schema["name"] == "fetch_exchange_rate"
        assert "parameters" in schema
        assert "base_currency" in schema["parameters"]["properties"]
        assert "target_currency" in schema["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_execute_success(self, fetch_exchange_rate_tool):
        """Test successful execution."""
        result = await fetch_exchange_rate_tool.execute(
            base_currency="USD",
            target_currency="EUR",
        )

        assert result.success is True
        assert result.data is not None
        assert "exchange_rate" in result.data
        assert "api_call" in result.data

    @pytest.mark.asyncio
    async def test_execute_case_handling(self, fetch_exchange_rate_tool):
        """Test that tool handles case properly."""
        result = await fetch_exchange_rate_tool.execute(
            base_currency="usd",
            target_currency="eur",
        )

        assert result.success is True
