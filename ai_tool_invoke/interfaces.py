"""
Base interfaces for the tool invocation system.
Following the Interface Segregation Principle (ISP) and Dependency Inversion Principle (DIP).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel


class ToolResult(BaseModel):
    """Base result model for all tool outputs."""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = {}


class ITool(ABC):
    """
    Interface for all tools.
    Single Responsibility: Each tool does one thing well.
    """

    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with given parameters."""
        pass

    @abstractmethod
    def get_schema(self) -> Dict[str, Any]:
        """Return the tool's input schema for LLM."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the tool name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Return the tool description."""
        pass


class ITextExtractor(ABC):
    """Interface for text extraction services."""

    @abstractmethod
    async def extract_from_pdf(self, source: str) -> Dict[str, Any]:
        """Extract text from PDF source (file path or URL)."""
        pass


class ITextSummarizer(ABC):
    """Interface for text summarization services."""

    @abstractmethod
    async def summarize(self, text: str, **kwargs) -> Dict[str, Any]:
        """Summarize the given text."""
        pass


class ILanguageDetector(ABC):
    """Interface for language detection services."""

    @abstractmethod
    def detect(self, text: str) -> str:
        """Detect the language of the given text."""
        pass


class IAPIClient(ABC):
    """Interface for external API clients."""

    @abstractmethod
    async def fetch(self, **params) -> Dict[str, Any]:
        """Fetch data from the API."""
        pass


class ILLMProvider(ABC):
    """Interface for LLM providers (Open/Closed Principle)."""

    @abstractmethod
    async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        """Generate completion from the LLM."""
        pass


class ITextChunker(ABC):
    """Interface for text chunking strategies."""

    @abstractmethod
    def chunk(self, text: str, chunk_size: int = 1000) -> list[str]:
        """Split text into chunks."""
        pass


class IResponseEvaluator(ABC):
    """Interface for evaluating LLM responses against ground truth."""

    @abstractmethod
    def evaluate(self, ground_truth: str, response: str) -> Dict[str, Any]:
        """
        Evaluate response against ground truth.

        Returns:
            Dict with similarity metrics and conciseness score
        """
        pass


class IHallucinationChecker(ABC):
    """Interface for checking hallucinations in LLM responses."""

    @abstractmethod
    async def check(self, ground_truth: str, response: str) -> Dict[str, Any]:
        """
        Check if response contains information not in ground truth.

        Returns:
            Dict with hallucination detection results
        """
        pass
