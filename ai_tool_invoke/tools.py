"""
Tool implementations following SOLID principles.
Each tool wraps a service and provides a standardized interface for LLM invocation.
"""

from typing import Any, Dict, AsyncGenerator, Optional
from ai_tool_invoke.interfaces import ITool, ToolResult
from ai_tool_invoke.services import (
    PDFTextExtractor,
    TextSummarizer,
    LanguageDetector,
    SimpleTextChunker,
    WeatherAPIClient,
    ExchangeRateAPIClient,
    ITextExtractor,
    ITextSummarizer,
    ILanguageDetector,
    IAPIClient,
    ITextChunker,
)


class ExtractPDFTextTool(ITool):
    """
    Tool for extracting text from PDFs.
    Dependency Inversion: Depends on ITextExtractor interface.
    """

    def __init__(self, text_extractor: ITextExtractor):
        self.text_extractor = text_extractor

    @property
    def name(self) -> str:
        return "extract_pdf_text"

    @property
    def description(self) -> str:
        return "Extracts text content from a PDF file (local path or HTTP URL)"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Local file path or HTTP URL to the PDF file",
                    }
                },
                "required": ["source"],
            },
        }

    async def execute(self, source: str) -> ToolResult:
        """Execute PDF text extraction."""
        result = await self.text_extractor.extract_from_pdf(source)

        return ToolResult(
            success=result.get("success", False),
            data={
                "extracted_text": result.get("extracted_text", ""),
                "num_pages": result.get("num_pages", 0),
            }
            if result.get("success")
            else None,
            error=result.get("error"),
            metadata={"source": source},
        )


class SummarizeTextTool(ITool):
    """
    Tool for summarizing text using LLM.
    Dependency Inversion: Depends on ITextSummarizer interface.
    """

    def __init__(self, text_summarizer: ITextSummarizer):
        self.text_summarizer = text_summarizer

    @property
    def name(self) -> str:
        return "summarize_text"

    @property
    def description(self) -> str:
        return "Summarizes the provided text using an LLM"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to summarize",
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": "Optional custom system prompt to guide summarization",
                    },
                    "max_length": {
                        "type": "integer",
                        "description": "Optional maximum length of summary in words",
                    },
                },
                "required": ["text"],
            },
        }

    async def execute(
        self,
        text: str,
        system_prompt: Optional[str] = None,
        max_length: Optional[int] = None,
    ) -> ToolResult:
        """Execute text summarization."""
        result = await self.text_summarizer.summarize(
            text=text,
            system_prompt=system_prompt,
            max_length=max_length,
        )

        return ToolResult(
            success=result.get("success", False),
            data={
                "summary": result.get("summary", ""),
                "prompt": result.get("prompt", {}),
                "metadata": result.get("metadata", {}),
            }
            if result.get("success")
            else None,
            error=result.get("error"),
            metadata={"text_length": len(text)},
        )


class SummarizePDFTool(ITool):
    """
    Tool for summarizing PDF documents.
    Combines extraction, chunking, and summarization.
    Single Responsibility: Orchestrates PDF summarization workflow.
    """

    def __init__(
        self,
        text_extractor: ITextExtractor,
        text_summarizer: ITextSummarizer,
        text_chunker: ITextChunker,
    ):
        self.text_extractor = text_extractor
        self.text_summarizer = text_summarizer
        self.text_chunker = text_chunker

    @property
    def name(self) -> str:
        return "summarize_pdf"

    @property
    def description(self) -> str:
        return "Extracts text from a PDF and generates a comprehensive summary"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Local file path or HTTP URL to the PDF file",
                    },
                    "chunk_size": {
                        "type": "integer",
                        "description": "Size of text chunks for summarization (default: 2000)",
                        "default": 2000,
                    },
                    "stream": {
                        "type": "boolean",
                        "description": "Stream partial results as they're generated",
                        "default": False,
                    },
                },
                "required": ["source"],
            },
        }

    async def execute(
        self,
        source: str,
        chunk_size: int = 2000,
        stream: bool = False,
    ) -> ToolResult:
        """Execute PDF summarization."""
        # Step 1: Extract text from PDF
        extraction_result = await self.text_extractor.extract_from_pdf(source)

        if not extraction_result.get("success"):
            return ToolResult(
                success=False,
                error=extraction_result.get("error", "Extraction failed"),
                metadata={"source": source},
            )

        extracted_text = extraction_result["extracted_text"]
        num_pages = extraction_result["num_pages"]

        # Step 2: Chunk the text
        chunks = self.text_chunker.chunk(extracted_text, chunk_size)

        if not chunks:
            return ToolResult(
                success=False,
                error="No text chunks generated",
                metadata={"source": source, "num_pages": num_pages},
            )

        # Step 3: Summarize each chunk
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            summary_result = await self.text_summarizer.summarize(chunk)

            if not summary_result.get("success"):
                return ToolResult(
                    success=False,
                    error=f"Failed to summarize chunk {i+1}: {summary_result.get('error')}",
                    metadata={
                        "source": source,
                        "num_pages": num_pages,
                        "chunk_number": i + 1,
                    },
                )

            chunk_summaries.append(summary_result["summary"])

        # Step 4: Combine summaries
        if len(chunk_summaries) == 1:
            final_summary = chunk_summaries[0]
        else:
            combined_text = "\n\n".join(
                f"Part {i+1}: {summary}"
                for i, summary in enumerate(chunk_summaries)
            )
            final_result = await self.text_summarizer.summarize(
                combined_text,
                system_prompt="Create a cohesive summary from the following partial summaries of a document:",
            )

            if not final_result.get("success"):
                # Fallback: concatenate summaries
                final_summary = "\n\n".join(chunk_summaries)
            else:
                final_summary = final_result["summary"]

        return ToolResult(
            success=True,
            data={
                "final_summary": final_summary,
                "chunk_summaries": chunk_summaries,
                "num_chunks": len(chunks),
            },
            metadata={
                "source": source,
                "num_pages": num_pages,
                "chunk_size": chunk_size,
                "total_chunks": len(chunks),
            },
        )

    async def execute_streaming(
        self, source: str, chunk_size: int = 2000
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute PDF summarization with streaming results."""
        # Step 1: Extract text
        extraction_result = await self.text_extractor.extract_from_pdf(source)

        if not extraction_result.get("success"):
            yield {
                "error": extraction_result.get("error", "Extraction failed"),
                "final": True,
            }
            return

        extracted_text = extraction_result["extracted_text"]
        num_pages = extraction_result["num_pages"]

        # Step 2: Chunk the text
        chunks = self.text_chunker.chunk(extracted_text, chunk_size)

        yield {
            "status": "extraction_complete",
            "num_pages": num_pages,
            "num_chunks": len(chunks),
        }

        # Step 3: Summarize each chunk
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            summary_result = await self.text_summarizer.summarize(chunk)

            if not summary_result.get("success"):
                yield {
                    "error": f"Failed to summarize chunk {i+1}",
                    "final": True,
                }
                return

            chunk_summary = summary_result["summary"]
            chunk_summaries.append(chunk_summary)

            yield {
                "chunk": i + 1,
                "total_chunks": len(chunks),
                "partial_summary": chunk_summary,
            }

        # Step 4: Combine summaries
        if len(chunk_summaries) == 1:
            final_summary = chunk_summaries[0]
        else:
            combined_text = "\n\n".join(
                f"Part {i+1}: {summary}"
                for i, summary in enumerate(chunk_summaries)
            )
            final_result = await self.text_summarizer.summarize(
                combined_text,
                system_prompt="Create a cohesive summary from the following partial summaries:",
            )

            final_summary = (
                final_result["summary"]
                if final_result.get("success")
                else "\n\n".join(chunk_summaries)
            )

        yield {
            "final_summary": final_summary,
            "final": True,
        }


class DetectLanguageTool(ITool):
    """
    Tool for detecting text language.
    Dependency Inversion: Depends on ILanguageDetector interface.
    """

    def __init__(self, language_detector: ILanguageDetector):
        self.language_detector = language_detector

    @property
    def name(self) -> str:
        return "detect_language"

    @property
    def description(self) -> str:
        return "Detects the language of the provided text"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to detect language for",
                    }
                },
                "required": ["text"],
            },
        }

    async def execute(self, text: str) -> ToolResult:
        """Execute language detection."""
        try:
            language = self.language_detector.detect(text)

            return ToolResult(
                success=True,
                data={"language": language},
                metadata={"text_length": len(text)},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=f"Language detection failed: {str(e)}",
                metadata={"text_length": len(text)},
            )


class FetchWeatherTool(ITool):
    """
    Tool for fetching weather data.
    Dependency Inversion: Depends on IAPIClient interface.
    """

    def __init__(self, api_client: IAPIClient):
        self.api_client = api_client

    @property
    def name(self) -> str:
        return "fetch_weather"

    @property
    def description(self) -> str:
        return "Retrieves current weather information for a specified city"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city name to get weather for",
                    },
                    "units": {
                        "type": "string",
                        "description": "Temperature units: 'metric' (Celsius) or 'imperial' (Fahrenheit)",
                        "enum": ["metric", "imperial"],
                        "default": "metric",
                    },
                },
                "required": ["city"],
            },
        }

    async def execute(self, city: str, units: str = "metric") -> ToolResult:
        """Execute weather data fetching."""
        result = await self.api_client.fetch(city=city, units=units)

        return ToolResult(
            success=result.get("success", False),
            data={
                "weather": result.get("weather", {}),
                "api_call": result.get("api_call", {}),
            }
            if result.get("success")
            else None,
            error=result.get("error"),
            metadata={"city": city, "units": units},
        )


class FetchExchangeRateTool(ITool):
    """
    Tool for fetching exchange rates.
    Dependency Inversion: Depends on IAPIClient interface.
    """

    def __init__(self, api_client: IAPIClient):
        self.api_client = api_client

    @property
    def name(self) -> str:
        return "fetch_exchange_rate"

    @property
    def description(self) -> str:
        return "Retrieves the latest exchange rate between two currencies"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "base_currency": {
                        "type": "string",
                        "description": "Base currency code (e.g., 'USD', 'EUR')",
                    },
                    "target_currency": {
                        "type": "string",
                        "description": "Target currency code (e.g., 'EUR', 'GBP')",
                    },
                },
                "required": ["base_currency", "target_currency"],
            },
        }

    async def execute(
        self, base_currency: str, target_currency: str
    ) -> ToolResult:
        """Execute exchange rate fetching."""
        result = await self.api_client.fetch(
            base_currency=base_currency,
            target_currency=target_currency,
        )

        return ToolResult(
            success=result.get("success", False),
            data={
                "exchange_rate": result.get("exchange_rate", {}),
                "api_call": result.get("api_call", {}),
            }
            if result.get("success")
            else None,
            error=result.get("error"),
            metadata={
                "base_currency": base_currency,
                "target_currency": target_currency,
            },
        )
