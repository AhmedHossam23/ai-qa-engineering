"""Unit tests for service implementations."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from ai_tool_invoke.services import (
    PDFTextExtractor,
    SimpleTextChunker,
    TextSummarizer,
    LanguageDetector,
    WeatherAPIClient,
    ExchangeRateAPIClient,
)


class TestPDFTextExtractor:
    """Test PDFTextExtractor service."""

    @pytest.mark.asyncio
    async def test_extract_nonexistent_file(self, pdf_extractor):
        """Test extraction with non-existent file."""
        result = await pdf_extractor.extract_from_pdf("/nonexistent/file.pdf")

        assert result["success"] is False
        assert "not found" in result["error"].lower()
        assert result["num_pages"] == 0
        assert result["extracted_text"] == ""

    @pytest.mark.asyncio
    async def test_extract_with_invalid_pdf(self, pdf_extractor, tmp_path):
        """Test extraction with invalid PDF content."""
        invalid_pdf = tmp_path / "invalid.pdf"
        invalid_pdf.write_text("This is not a PDF")

        result = await pdf_extractor.extract_from_pdf(str(invalid_pdf))

        assert result["success"] is False
        assert "error" in result
        assert result["num_pages"] == 0

    @pytest.mark.asyncio
    async def test_extract_empty_pdf(self, pdf_extractor, tmp_path):
        """Test extraction with empty PDF."""
        # Create a minimal PDF with no pages
        from PyPDF2 import PdfWriter

        empty_pdf = tmp_path / "empty.pdf"
        writer = PdfWriter()
        with open(empty_pdf, "wb") as f:
            writer.write(f)

        result = await pdf_extractor.extract_from_pdf(str(empty_pdf))

        assert result["success"] is False
        assert "no pages" in result["error"].lower()


class TestSimpleTextChunker:
    """Test SimpleTextChunker service."""

    def test_chunk_empty_text(self, text_chunker):
        """Test chunking empty text."""
        chunks = text_chunker.chunk("")
        assert chunks == []

    def test_chunk_small_text(self, text_chunker):
        """Test chunking text smaller than chunk size."""
        text = "This is a small text."
        chunks = text_chunker.chunk(text, chunk_size=1000)

        assert len(chunks) == 1
        assert chunks[0] == text

    def test_chunk_large_text(self, text_chunker):
        """Test chunking text larger than chunk size."""
        # Create text with multiple sentences
        sentences = [f"This is sentence number {i}." for i in range(100)]
        text = " ".join(sentences)

        chunks = text_chunker.chunk(text, chunk_size=200)

        assert len(chunks) > 1
        # Verify all text is preserved
        combined = " ".join(chunks)
        assert len(combined) >= len(text) - len(chunks)  # Allow for spacing differences

    def test_chunk_respects_sentence_boundaries(self, text_chunker):
        """Test that chunking respects sentence boundaries."""
        text = "First sentence. Second sentence. Third sentence."
        chunks = text_chunker.chunk(text, chunk_size=20)

        # Each chunk should contain complete sentences
        for chunk in chunks:
            if not chunk.endswith("."):
                # Last sentence might not end with period in chunk
                assert chunks.index(chunk) < len(chunks) - 1 or text.endswith(chunk)


class TestTextSummarizer:
    """Test TextSummarizer service."""

    @pytest.mark.asyncio
    async def test_summarize_empty_text(self, text_summarizer):
        """Test summarizing empty text."""
        result = await text_summarizer.summarize("")

        assert result["success"] is False
        assert "empty" in result["error"].lower()
        assert result["summary"] == ""

    @pytest.mark.asyncio
    async def test_summarize_valid_text(self, text_summarizer, mock_llm_provider):
        """Test summarizing valid text."""
        text = "This is a test document with some content that needs summarization."
        result = await text_summarizer.summarize(text)

        assert result["success"] is True
        assert result["summary"] != ""
        assert "prompt" in result
        assert "system" in result["prompt"]
        assert "user" in result["prompt"]
        assert "metadata" in result
        assert result["metadata"]["original_length"] == len(text)

        # Verify LLM was called
        mock_llm_provider.complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_summarize_with_custom_prompt(self, text_summarizer, mock_llm_provider):
        """Test summarizing with custom system prompt."""
        text = "Test content"
        custom_prompt = "Summarize this in one sentence."

        result = await text_summarizer.summarize(text, system_prompt=custom_prompt)

        assert result["success"] is True
        assert result["prompt"]["system"] == custom_prompt

        # Verify custom prompt was used
        call_args = mock_llm_provider.complete.call_args
        assert call_args[1]["system_prompt"] == custom_prompt

    @pytest.mark.asyncio
    async def test_summarize_with_max_length(self, text_summarizer, mock_llm_provider):
        """Test summarizing with max length constraint."""
        text = "Test content"
        max_length = 50

        result = await text_summarizer.summarize(text, max_length=max_length)

        assert result["success"] is True

        # Verify max_length was included in user prompt
        call_args = mock_llm_provider.complete.call_args
        user_prompt = call_args[1]["user_prompt"]
        assert str(max_length) in user_prompt

    @pytest.mark.asyncio
    async def test_summarize_handles_llm_error(self, mock_llm_provider):
        """Test handling of LLM errors."""
        mock_llm_provider.complete.side_effect = Exception("LLM API error")
        summarizer = TextSummarizer(mock_llm_provider)

        result = await summarizer.summarize("Test text")

        assert result["success"] is False
        assert "failed" in result["error"].lower()
        assert result["summary"] == ""


class TestLanguageDetector:
    """Test LanguageDetector service."""

    def test_detect_empty_text(self, language_detector):
        """Test detection with empty text."""
        result = language_detector.detect("")
        assert result == "unknown"

    def test_detect_english_text(self, language_detector):
        """Test detection of English text."""
        text = "This is a sample text in English language."
        result = language_detector.detect(text)
        assert result == "en"

    def test_detect_spanish_text(self, language_detector):
        """Test detection of Spanish text."""
        text = "Este es un texto de ejemplo en español."
        result = language_detector.detect(text)
        assert result == "es"

    def test_detect_french_text(self, language_detector):
        """Test detection of French text."""
        text = "Ceci est un exemple de texte en français."
        result = language_detector.detect(text)
        assert result == "fr"

    def test_detect_handles_short_text(self, language_detector):
        """Test detection with short text."""
        result = language_detector.detect("Hello")
        # Should return something, even if not perfectly accurate
        assert result != ""


class TestWeatherAPIClient:
    """Test WeatherAPIClient service."""

    @pytest.mark.asyncio
    async def test_fetch_weather_success(self, weather_client):
        """Test successful weather fetching."""
        result = await weather_client.fetch("London", units="metric")

        assert result["success"] is True
        assert "weather" in result
        assert result["weather"]["city"] == "London"
        assert "temperature" in result["weather"]
        assert "wind_speed" in result["weather"]
        assert "conditions" in result["weather"]
        assert result["weather"]["units"] == "metric"
        assert "api_call" in result

    @pytest.mark.asyncio
    async def test_fetch_weather_imperial_units(self, weather_client):
        """Test weather fetching with imperial units."""
        result = await weather_client.fetch("New York", units="imperial")

        assert result["success"] is True
        assert result["weather"]["units"] == "imperial"

    @pytest.mark.asyncio
    async def test_fetch_weather_returns_metadata(self, weather_client):
        """Test that weather result includes API call metadata."""
        result = await weather_client.fetch("Paris")

        assert result["success"] is True
        assert "api_call" in result
        assert "endpoint" in result["api_call"]
        assert "parameters" in result["api_call"]


class TestExchangeRateAPIClient:
    """Test ExchangeRateAPIClient service."""

    @pytest.mark.asyncio
    async def test_fetch_exchange_rate_success(self, exchange_rate_client):
        """Test successful exchange rate fetching."""
        result = await exchange_rate_client.fetch("USD", "EUR")

        assert result["success"] is True
        assert "exchange_rate" in result
        assert result["exchange_rate"]["base"] == "USD"
        assert result["exchange_rate"]["target"] == "EUR"
        assert "rate" in result["exchange_rate"]
        assert isinstance(result["exchange_rate"]["rate"], (int, float))
        assert "api_call" in result

    @pytest.mark.asyncio
    async def test_fetch_exchange_rate_case_insensitive(self, exchange_rate_client):
        """Test that currency codes are case-insensitive."""
        result = await exchange_rate_client.fetch("usd", "eur")

        assert result["success"] is True
        assert result["exchange_rate"]["base"] == "USD"
        assert result["exchange_rate"]["target"] == "EUR"

    @pytest.mark.asyncio
    async def test_fetch_exchange_rate_returns_metadata(self, exchange_rate_client):
        """Test that result includes API call metadata."""
        result = await exchange_rate_client.fetch("GBP", "JPY")

        assert result["success"] is True
        assert "api_call" in result
        assert "endpoint" in result["api_call"]
        assert "status_code" in result["api_call"]

    @pytest.mark.asyncio
    async def test_fetch_exchange_rate_invalid_currency(self, exchange_rate_client):
        """Test handling of invalid currency code."""
        result = await exchange_rate_client.fetch("USD", "INVALID")

        # Depending on API, this might fail or return error
        # Either way, should handle gracefully
        assert "success" in result
        if not result["success"]:
            assert "error" in result
