"""
Tool orchestrator for LLM-driven tool invocation.
This demonstrates how an LLM can invoke tools dynamically based on user prompts.
"""

from typing import Any, Dict, List, Optional
import json
from ai_tool_invoke.interfaces import ITool, ILLMProvider


class ToolOrchestrator:
    """
    Orchestrates tool invocation based on LLM decisions.
    Single Responsibility: Manages tool registration and LLM-driven execution.
    """

    def __init__(self, llm_provider: ILLMProvider):
        self.llm_provider = llm_provider
        self.tools: Dict[str, ITool] = {}

    def register_tool(self, tool: ITool) -> None:
        """Register a tool for invocation."""
        self.tools[tool.name] = tool

    def register_tools(self, tools: List[ITool]) -> None:
        """Register multiple tools."""
        for tool in tools:
            self.register_tool(tool)

    def get_tools_schema(self) -> List[Dict[str, Any]]:
        """Get JSON schema for all registered tools."""
        return [tool.get_schema() for tool in self.tools.values()]

    async def execute_tool(self, tool_name: str, **kwargs) -> Dict[str, Any]:
        """
        Execute a specific tool by name.

        Returns:
            Dict with tool result
        """
        if tool_name not in self.tools:
            return {
                "success": False,
                "error": f"Tool '{tool_name}' not found",
                "available_tools": list(self.tools.keys()),
            }

        tool = self.tools[tool_name]

        try:
            result = await tool.execute(**kwargs)
            return {
                "success": result.success,
                "tool": tool_name,
                "data": result.data,
                "error": result.error,
                "metadata": result.metadata,
            }
        except Exception as e:
            return {
                "success": False,
                "tool": tool_name,
                "error": f"Tool execution failed: {str(e)}",
            }

    async def invoke_from_prompt(
        self,
        user_prompt: str,
        auto_execute: bool = True,
    ) -> Dict[str, Any]:
        """
        Determine which tool to invoke based on user prompt using LLM.

        Args:
            user_prompt: Natural language request from user
            auto_execute: If True, automatically execute the tool

        Returns:
            Dict with tool call decision and optionally execution result
        """
        # Create system prompt that describes available tools
        tools_description = self._create_tools_description()
        system_prompt = f"""You are a tool invocation assistant. Your task is to analyze user requests and determine which tool to invoke with what parameters.

Available tools:
{tools_description}

When responding, provide a JSON object with:
1. "tool_name": The name of the tool to invoke
2. "parameters": An object with the required parameters
3. "reasoning": Brief explanation of why you chose this tool

Respond ONLY with valid JSON, no other text.
"""

        # Get LLM decision
        try:
            llm_response = await self.llm_provider.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

            # Parse LLM response
            tool_call = self._parse_tool_call(llm_response)

            if not tool_call.get("success"):
                return tool_call

            result = {
                "success": True,
                "tool_call": {
                    "tool_name": tool_call["tool_name"],
                    "parameters": tool_call["parameters"],
                    "reasoning": tool_call.get("reasoning", ""),
                },
                "llm_response": llm_response,
            }

            # Optionally execute the tool
            if auto_execute:
                execution_result = await self.execute_tool(
                    tool_call["tool_name"],
                    **tool_call["parameters"],
                )
                result["execution"] = execution_result

            return result

        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to invoke tool from prompt: {str(e)}",
            }

    def _create_tools_description(self) -> str:
        """Create a formatted description of available tools."""
        descriptions = []
        for tool in self.tools.values():
            schema = tool.get_schema()
            params = schema.get("parameters", {}).get("properties", {})
            required = schema.get("parameters", {}).get("required", [])

            param_desc = []
            for param_name, param_info in params.items():
                req_marker = " (required)" if param_name in required else ""
                param_desc.append(
                    f"  - {param_name}{req_marker}: {param_info.get('description', '')}"
                )

            tool_desc = f"""
Tool: {tool.name}
Description: {tool.description}
Parameters:
{chr(10).join(param_desc)}
"""
            descriptions.append(tool_desc)

        return "\n".join(descriptions)

    def _parse_tool_call(self, llm_response: str) -> Dict[str, Any]:
        """Parse LLM response to extract tool call information."""
        try:
            # Try to extract JSON from response
            # Handle cases where LLM adds extra text
            response_text = llm_response.strip()

            # Find JSON object in response
            start = response_text.find("{")
            end = response_text.rfind("}") + 1

            if start == -1 or end == 0:
                return {
                    "success": False,
                    "error": "No JSON object found in LLM response",
                }

            json_str = response_text[start:end]
            parsed = json.loads(json_str)

            # Validate required fields
            if "tool_name" not in parsed:
                return {
                    "success": False,
                    "error": "Missing 'tool_name' in response",
                }

            if "parameters" not in parsed:
                parsed["parameters"] = {}

            return {
                "success": True,
                "tool_name": parsed["tool_name"],
                "parameters": parsed["parameters"],
                "reasoning": parsed.get("reasoning", ""),
            }

        except json.JSONDecodeError as e:
            return {
                "success": False,
                "error": f"Failed to parse JSON: {str(e)}",
                "raw_response": llm_response,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to parse tool call: {str(e)}",
            }


class ToolRegistry:
    """
    Factory for creating and registering all tools.
    Single Responsibility: Tool creation and dependency injection.
    """

    @staticmethod
    def create_all_tools(
        llm_provider: ILLMProvider,
        weather_api_key: Optional[str] = None,
    ) -> List[ITool]:
        """
        Create all tools with their dependencies.

        Args:
            llm_provider: LLM provider for summarization and hallucination checking
            weather_api_key: Optional API key for weather service

        Returns:
            List of all configured tools
        """
        from ai_tool_invoke.services import (
            PDFTextExtractor,
            TextSummarizer,
            SimpleTextChunker,
            LanguageDetector,
            WeatherAPIClient,
            ExchangeRateAPIClient,
        )
        from ai_tool_invoke.evaluation_services import (
            ResponseEvaluator,
            HallucinationChecker,
        )
        from ai_tool_invoke.tools import (
            ExtractPDFTextTool,
            SummarizeTextTool,
            SummarizePDFTool,
            DetectLanguageTool,
            FetchWeatherTool,
            FetchExchangeRateTool,
        )
        from ai_tool_invoke.evaluation_tools import (
            EvaluateLLMResponsesTool,
            HallucinationCheckerTool,
        )

        # Create services
        pdf_extractor = PDFTextExtractor()
        text_summarizer = TextSummarizer(llm_provider)
        text_chunker = SimpleTextChunker()
        language_detector = LanguageDetector()
        weather_client = WeatherAPIClient(api_key=weather_api_key)
        exchange_rate_client = ExchangeRateAPIClient()
        response_evaluator = ResponseEvaluator()
        hallucination_checker = HallucinationChecker(llm_provider)

        # Create tools
        tools = [
            ExtractPDFTextTool(pdf_extractor),
            SummarizeTextTool(text_summarizer),
            SummarizePDFTool(pdf_extractor, text_summarizer, text_chunker),
            DetectLanguageTool(language_detector),
            FetchWeatherTool(weather_client),
            FetchExchangeRateTool(exchange_rate_client),
            EvaluateLLMResponsesTool(response_evaluator),
            HallucinationCheckerTool(hallucination_checker),
        ]

        return tools

    @staticmethod
    def create_orchestrator(
        llm_provider: ILLMProvider,
        weather_api_key: Optional[str] = None,
    ) -> ToolOrchestrator:
        """
        Create a fully configured orchestrator with all tools.

        Args:
            llm_provider: LLM provider for summarization and tool invocation
            weather_api_key: Optional API key for weather service

        Returns:
            Configured ToolOrchestrator
        """
        orchestrator = ToolOrchestrator(llm_provider)
        tools = ToolRegistry.create_all_tools(llm_provider, weather_api_key)
        orchestrator.register_tools(tools)
        return orchestrator
