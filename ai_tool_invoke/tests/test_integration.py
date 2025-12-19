"""Integration tests for tool orchestration."""

import pytest
from unittest.mock import AsyncMock
from ai_tool_invoke.orchestrator import ToolOrchestrator, ToolRegistry
from ai_tool_invoke.services import OpenAILLMProvider


class TestToolOrchestrator:
    """Test ToolOrchestrator integration."""

    @pytest.fixture
    def orchestrator(self, mock_llm_provider):
        """Create orchestrator with all tools."""
        return ToolRegistry.create_orchestrator(mock_llm_provider)

    def test_register_tool(self, mock_llm_provider):
        """Test tool registration."""
        orchestrator = ToolOrchestrator(mock_llm_provider)

        from ai_tool_invoke.tools import DetectLanguageTool
        from ai_tool_invoke.services import LanguageDetector

        tool = DetectLanguageTool(LanguageDetector())
        orchestrator.register_tool(tool)

        assert "detect_language" in orchestrator.tools
        assert orchestrator.tools["detect_language"] == tool

    def test_register_multiple_tools(self, orchestrator):
        """Test that all tools are registered."""
        expected_tools = [
            "extract_pdf_text",
            "summarize_text",
            "summarize_pdf",
            "detect_language",
            "fetch_weather",
            "fetch_exchange_rate",
            "evaluate_llm_responses",
            "hallucination_checker",
        ]

        for tool_name in expected_tools:
            assert tool_name in orchestrator.tools

    def test_get_tools_schema(self, orchestrator):
        """Test getting schema for all tools."""
        schemas = orchestrator.get_tools_schema()

        assert len(schemas) == 8
        for schema in schemas:
            assert "name" in schema
            assert "description" in schema
            assert "parameters" in schema

    @pytest.mark.asyncio
    async def test_execute_tool_success(self, orchestrator):
        """Test successful tool execution."""
        result = await orchestrator.execute_tool(
            "detect_language",
            text="This is English text",
        )

        assert result["success"] is True
        assert result["tool"] == "detect_language"
        assert result["data"]["language"] == "en"

    @pytest.mark.asyncio
    async def test_execute_tool_not_found(self, orchestrator):
        """Test execution with non-existent tool."""
        result = await orchestrator.execute_tool("nonexistent_tool")

        assert result["success"] is False
        assert "not found" in result["error"]
        assert "available_tools" in result

    @pytest.mark.asyncio
    async def test_execute_tool_with_error(self, orchestrator):
        """Test tool execution that fails."""
        # Try to extract from non-existent file
        result = await orchestrator.execute_tool(
            "extract_pdf_text",
            source="/nonexistent/file.pdf",
        )

        assert result["success"] is False
        assert result["error"] is not None

    @pytest.mark.asyncio
    async def test_invoke_from_prompt_language_detection(self, mock_llm_provider):
        """Test LLM-driven tool invocation for language detection."""
        # Mock LLM to return tool call
        mock_llm_provider.complete.return_value = """{
            "tool_name": "detect_language",
            "parameters": {"text": "Bonjour le monde"},
            "reasoning": "User wants to detect the language of French text"
        }"""

        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        result = await orchestrator.invoke_from_prompt(
            "What language is 'Bonjour le monde'?"
        )

        assert result["success"] is True
        assert result["tool_call"]["tool_name"] == "detect_language"
        assert "execution" in result
        assert result["execution"]["success"] is True

    @pytest.mark.asyncio
    async def test_invoke_from_prompt_weather(self, mock_llm_provider):
        """Test LLM-driven tool invocation for weather."""
        mock_llm_provider.complete.return_value = """{
            "tool_name": "fetch_weather",
            "parameters": {"city": "London", "units": "metric"},
            "reasoning": "User wants current weather for London"
        }"""

        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        result = await orchestrator.invoke_from_prompt(
            "What's the weather like in London?"
        )

        assert result["success"] is True
        assert result["tool_call"]["tool_name"] == "fetch_weather"
        assert result["tool_call"]["parameters"]["city"] == "London"

    @pytest.mark.asyncio
    async def test_invoke_from_prompt_exchange_rate(self, mock_llm_provider):
        """Test LLM-driven tool invocation for exchange rate."""
        mock_llm_provider.complete.return_value = """{
            "tool_name": "fetch_exchange_rate",
            "parameters": {"base_currency": "USD", "target_currency": "EUR"},
            "reasoning": "User wants USD to EUR exchange rate"
        }"""

        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        result = await orchestrator.invoke_from_prompt(
            "What's the exchange rate from USD to EUR?"
        )

        assert result["success"] is True
        assert result["tool_call"]["tool_name"] == "fetch_exchange_rate"

    @pytest.mark.asyncio
    async def test_invoke_from_prompt_without_execution(self, mock_llm_provider):
        """Test LLM-driven tool invocation without auto-execution."""
        mock_llm_provider.complete.return_value = """{
            "tool_name": "detect_language",
            "parameters": {"text": "Hello world"},
            "reasoning": "Language detection needed"
        }"""

        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        result = await orchestrator.invoke_from_prompt(
            "Detect language of 'Hello world'",
            auto_execute=False,
        )

        assert result["success"] is True
        assert "tool_call" in result
        assert "execution" not in result  # Should not execute

    @pytest.mark.asyncio
    async def test_invoke_from_prompt_invalid_json(self, mock_llm_provider):
        """Test handling of invalid LLM response."""
        mock_llm_provider.complete.return_value = "This is not valid JSON"

        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        result = await orchestrator.invoke_from_prompt("Some query")

        assert result["success"] is False
        assert "error" in result

    @pytest.mark.asyncio
    async def test_invoke_from_prompt_missing_tool_name(self, mock_llm_provider):
        """Test handling of response without tool_name."""
        mock_llm_provider.complete.return_value = """{
            "parameters": {"text": "test"}
        }"""

        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        result = await orchestrator.invoke_from_prompt("Some query")

        assert result["success"] is False
        assert "tool_name" in result["error"]


class TestToolRegistry:
    """Test ToolRegistry."""

    def test_create_all_tools(self, mock_llm_provider):
        """Test creation of all tools."""
        tools = ToolRegistry.create_all_tools(mock_llm_provider)

        assert len(tools) == 8

        tool_names = [tool.name for tool in tools]
        expected_names = [
            "extract_pdf_text",
            "summarize_text",
            "summarize_pdf",
            "detect_language",
            "fetch_weather",
            "fetch_exchange_rate",
            "evaluate_llm_responses",
            "hallucination_checker",
        ]

        for name in expected_names:
            assert name in tool_names

    def test_create_all_tools_with_weather_key(self, mock_llm_provider):
        """Test creation with weather API key."""
        tools = ToolRegistry.create_all_tools(
            mock_llm_provider,
            weather_api_key="test_key",
        )

        assert len(tools) == 8

    def test_create_orchestrator(self, mock_llm_provider):
        """Test orchestrator creation."""
        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        assert isinstance(orchestrator, ToolOrchestrator)
        assert len(orchestrator.tools) == 8


class TestEndToEndWorkflow:
    """End-to-end integration tests."""

    @pytest.mark.asyncio
    async def test_complete_summarization_workflow(self, mock_llm_provider):
        """Test complete text summarization workflow."""
        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        # Execute summarization tool directly
        result = await orchestrator.execute_tool(
            "summarize_text",
            text="This is a long document that needs to be summarized. " * 10,
        )

        assert result["success"] is True
        assert "summary" in result["data"]
        assert "prompt" in result["data"]
        assert "metadata" in result["data"]

    @pytest.mark.asyncio
    async def test_complete_api_workflow(self, mock_llm_provider):
        """Test complete API fetching workflow."""
        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        # Test weather
        weather_result = await orchestrator.execute_tool(
            "fetch_weather",
            city="Tokyo",
            units="metric",
        )

        assert weather_result["success"] is True
        assert "weather" in weather_result["data"]
        assert "api_call" in weather_result["data"]

        # Test exchange rate
        rate_result = await orchestrator.execute_tool(
            "fetch_exchange_rate",
            base_currency="GBP",
            target_currency="USD",
        )

        assert rate_result["success"] is True
        assert "exchange_rate" in rate_result["data"]
        assert "api_call" in rate_result["data"]

    @pytest.mark.asyncio
    async def test_llm_driven_multi_tool_scenario(self, mock_llm_provider):
        """Test LLM choosing between multiple tools."""
        orchestrator = ToolRegistry.create_orchestrator(mock_llm_provider)

        # Scenario 1: Language detection
        mock_llm_provider.complete.return_value = """{
            "tool_name": "detect_language",
            "parameters": {"text": "Ciao mondo"},
            "reasoning": "Detecting Italian language"
        }"""

        result1 = await orchestrator.invoke_from_prompt(
            "What language is 'Ciao mondo'?"
        )

        assert result1["success"] is True
        assert result1["tool_call"]["tool_name"] == "detect_language"

        # Scenario 2: Weather query
        mock_llm_provider.complete.return_value = """{
            "tool_name": "fetch_weather",
            "parameters": {"city": "Paris", "units": "metric"},
            "reasoning": "Getting weather for Paris"
        }"""

        result2 = await orchestrator.invoke_from_prompt(
            "How's the weather in Paris?"
        )

        assert result2["success"] is True
        assert result2["tool_call"]["tool_name"] == "fetch_weather"
