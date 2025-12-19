"""
Core service implementations following SOLID principles.
Single Responsibility: Each service has one clear purpose.
"""

import re
from typing import Any, Dict, Optional
from pathlib import Path
import httpx
from PyPDF2 import PdfReader
from io import BytesIO
from langdetect import detect, DetectorFactory
from ai_tool_invoke.interfaces import (
    ITextExtractor,
    ITextSummarizer,
    ILanguageDetector,
    ILLMProvider,
    ITextChunker,
    IAPIClient,
)

# Set seed for consistent language detection
DetectorFactory.seed = 0


class PDFTextExtractor(ITextExtractor):
    """
    Extracts text from PDF files or URLs.
    Single Responsibility: Only handles PDF text extraction.
    """

    def __init__(self, http_client: Optional[httpx.AsyncClient] = None):
        self.http_client = http_client or httpx.AsyncClient(timeout=30.0)

    async def extract_from_pdf(self, source: str) -> Dict[str, Any]:
        """
        Extract text from PDF source.

        Args:
            source: File path or HTTP URL to PDF

        Returns:
            Dict with extracted_text, num_pages, and metadata
        """
        try:
            if source.startswith(("http://", "https://")):
                pdf_bytes = await self._download_pdf(source)
                pdf_file = BytesIO(pdf_bytes)
            else:
                path = Path(source)
                if not path.exists():
                    return {
                        "success": False,
                        "error": f"File not found: {source}",
                        "extracted_text": "",
                        "num_pages": 0,
                    }
                pdf_file = open(path, "rb")

            reader = PdfReader(pdf_file)
            num_pages = len(reader.pages)

            if num_pages == 0:
                return {
                    "success": False,
                    "error": "PDF has no pages",
                    "extracted_text": "",
                    "num_pages": 0,
                }

            text_parts = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)

            extracted_text = "\n".join(text_parts)

            if not extracted_text.strip():
                return {
                    "success": False,
                    "error": "PDF contains no extractable text",
                    "extracted_text": "",
                    "num_pages": num_pages,
                }

            if not source.startswith(("http://", "https://")):
                pdf_file.close()

            return {
                "success": True,
                "extracted_text": extracted_text,
                "num_pages": num_pages,
                "source": source,
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to extract PDF: {str(e)}",
                "extracted_text": "",
                "num_pages": 0,
            }

    async def _download_pdf(self, url: str) -> bytes:
        """Download PDF from URL."""
        response = await self.http_client.get(url)
        response.raise_for_status()
        return response.content


class SimpleTextChunker(ITextChunker):
    """
    Chunks text into manageable pieces.
    Single Responsibility: Text chunking logic only.
    """

    def chunk(self, text: str, chunk_size: int = 1000) -> list[str]:
        """
        Split text into chunks of approximately chunk_size characters.
        Tries to break at sentence boundaries.
        """
        if not text:
            return []

        # Split by sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = []
        current_size = 0

        for sentence in sentences:
            sentence_size = len(sentence)

            if current_size + sentence_size > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_size = sentence_size
            else:
                current_chunk.append(sentence)
                current_size += sentence_size

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks


class OpenAILLMProvider(ILLMProvider):
    """
    LLM provider using OpenAI API.
    Open/Closed: Can be extended with other providers without modifying existing code.
    """

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def complete(
        self, system_prompt: str, user_prompt: str, **kwargs
    ) -> str:
        """Generate completion from OpenAI."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **kwargs,
        )
        return response.choices[0].message.content


class TextSummarizer(ITextSummarizer):
    """
    Summarizes text using an LLM provider.
    Dependency Inversion: Depends on ILLMProvider abstraction, not concrete implementation.
    """

    DEFAULT_SYSTEM_PROMPT = """You are a professional text summarizer. Your task is to create concise, accurate summaries that capture the main points and key information from the provided text. Focus on:
- Main ideas and key concepts
- Important facts and data
- Critical conclusions or outcomes
Keep the summary clear, well-structured, and in the same language as the input text."""

    def __init__(self, llm_provider: ILLMProvider):
        self.llm_provider = llm_provider

    async def summarize(
        self,
        text: str,
        system_prompt: Optional[str] = None,
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Summarize the given text.

        Returns:
            Dict with summary, prompts used, and metadata
        """
        if not text.strip():
            return {
                "success": False,
                "error": "Empty text provided",
                "summary": "",
            }

        system_prompt_used = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        user_prompt = f"Please summarize the following text:\n\n{text}"

        if max_length:
            user_prompt += f"\n\nKeep the summary under {max_length} words."

        try:
            summary = await self.llm_provider.complete(
                system_prompt=system_prompt_used,
                user_prompt=user_prompt,
            )

            return {
                "success": True,
                "summary": summary.strip(),
                "prompt": {
                    "system": system_prompt_used,
                    "user": user_prompt,
                },
                "metadata": {
                    "original_length": len(text),
                    "summary_length": len(summary),
                },
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"Summarization failed: {str(e)}",
                "summary": "",
            }


class LanguageDetector(ILanguageDetector):
    """
    Detects the language of text.
    Single Responsibility: Language detection only.
    """

    def detect(self, text: str) -> str:
        """Detect language of the given text."""
        if not text.strip():
            return "unknown"

        try:
            # Use first 1000 characters for detection
            sample = text[:1000]
            lang_code = detect(sample)
            return lang_code
        except Exception:
            return "unknown"


class WeatherAPIClient(IAPIClient):
    """
    Fetches weather data from a public API.
    Single Responsibility: Weather data fetching only.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        self.api_key = api_key
        self.http_client = http_client or httpx.AsyncClient(timeout=10.0)
        # Using OpenWeatherMap API as an example
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"

    async def fetch(self, city: str, units: str = "metric") -> Dict[str, Any]:
        """
        Fetch weather data for a city.

        Args:
            city: City name
            units: Temperature units (metric/imperial)

        Returns:
            Dict with weather information and API call metadata
        """
        try:
            params = {
                "q": city,
                "units": units,
                "appid": self.api_key or "demo",  # Use demo for testing
            }

            response = await self.http_client.get(self.base_url, params=params)

            if response.status_code == 401:
                # For testing purposes, return mock data
                return self._get_mock_weather(city, units)

            response.raise_for_status()
            data = response.json()

            return {
                "success": True,
                "weather": {
                    "city": data["name"],
                    "temperature": data["main"]["temp"],
                    "feels_like": data["main"]["feels_like"],
                    "humidity": data["main"]["humidity"],
                    "wind_speed": data["wind"]["speed"],
                    "conditions": data["weather"][0]["description"],
                    "units": units,
                },
                "api_call": {
                    "endpoint": self.base_url,
                    "parameters": params,
                    "status_code": response.status_code,
                    "timestamp": response.headers.get("Date", ""),
                },
            }

        except httpx.HTTPStatusError as e:
            return {
                "success": False,
                "error": f"HTTP error: {e.response.status_code}",
                "api_call": {
                    "endpoint": self.base_url,
                    "status_code": e.response.status_code,
                },
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to fetch weather: {str(e)}",
            }

    def _get_mock_weather(self, city: str, units: str) -> Dict[str, Any]:
        """Return mock weather data for testing."""
        return {
            "success": True,
            "weather": {
                "city": city,
                "temperature": 22.5 if units == "metric" else 72.5,
                "feels_like": 21.0 if units == "metric" else 70.0,
                "humidity": 65,
                "wind_speed": 5.2,
                "conditions": "partly cloudy",
                "units": units,
            },
            "api_call": {
                "endpoint": self.base_url,
                "parameters": {"q": city, "units": units},
                "status_code": 200,
                "timestamp": "mock",
                "note": "Mock data - API key not configured",
            },
        }


class ExchangeRateAPIClient(IAPIClient):
    """
    Fetches exchange rate data from a public API.
    Single Responsibility: Exchange rate fetching only.
    """

    def __init__(self, http_client: Optional[httpx.AsyncClient] = None):
        self.http_client = http_client or httpx.AsyncClient(timeout=10.0)
        # Using exchangerate-api.com as an example (has free tier)
        self.base_url = "https://api.exchangerate-api.com/v4/latest"

    async def fetch(
        self, base_currency: str, target_currency: str
    ) -> Dict[str, Any]:
        """
        Fetch exchange rate between two currencies.

        Args:
            base_currency: Base currency code (e.g., 'USD')
            target_currency: Target currency code (e.g., 'EUR')

        Returns:
            Dict with exchange rate and API call metadata
        """
        try:
            url = f"{self.base_url}/{base_currency.upper()}"
            response = await self.http_client.get(url)
            response.raise_for_status()
            data = response.json()

            target = target_currency.upper()
            if target not in data.get("rates", {}):
                return {
                    "success": False,
                    "error": f"Currency {target} not found in rates",
                }

            exchange_rate = data["rates"][target]

            return {
                "success": True,
                "exchange_rate": {
                    "base": base_currency.upper(),
                    "target": target,
                    "rate": exchange_rate,
                    "date": data.get("date", ""),
                },
                "api_call": {
                    "endpoint": url,
                    "status_code": response.status_code,
                    "timestamp": response.headers.get("Date", ""),
                },
            }

        except httpx.HTTPStatusError as e:
            return {
                "success": False,
                "error": f"HTTP error: {e.response.status_code}",
                "api_call": {
                    "endpoint": url,
                    "status_code": e.response.status_code,
                },
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to fetch exchange rate: {str(e)}",
            }
