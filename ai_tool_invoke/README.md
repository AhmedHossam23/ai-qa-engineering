# AI Tool Invocation System

A comprehensive tool invocation system built with **SOLID principles**, featuring LLM-driven tool selection and execution. This project demonstrates clean architecture, dependency injection, and test-driven development for AI QA Engineering.

## Features

### Summarization Tools
- **PDF Text Extraction**: Extract text from local PDFs or URLs
- **Text Summarization**: LLM-powered summarization with custom prompts
- **PDF Summarization**: Complete workflow with chunking and merging
- **Language Detection**: Automatic language identification

### API Tools
- **Weather API**: Real-time weather data for any city
- **Exchange Rate API**: Current currency exchange rates

### Evaluation Tools ⭐NEW
- **Response Evaluator**: Calculate cosine similarity, lexical similarity, and answer conciseness
- **Hallucination Checker**: Detect LLM hallucinations using another LLM for verification

### LLM-Driven Tool Invocation
- Automatic tool selection based on natural language prompts
- Structured JSON output for tool calls
- Complete orchestration system

## Architecture

The project follows **SOLID principles**:

- **Single Responsibility**: Each class has one clear purpose
- **Open/Closed**: Extendable through interfaces without modifying existing code
- **Liskov Substitution**: All implementations can replace their interfaces
- **Interface Segregation**: Small, focused interfaces (ITool, ITextExtractor, etc.)
- **Dependency Inversion**: Depends on abstractions, not concretions

### Project Structure

```
ai_tool_invoke/
├── __init__.py
├── interfaces.py          # Base interfaces and contracts
├── services.py            # Service implementations
├── tools.py               # Tool wrappers for LLM invocation
├── orchestrator.py        # Tool orchestration and LLM integration
├── examples/
│   ├── basic_usage.py     # Basic usage examples
│   └── pdf_summarization.py  # PDF-specific examples
└── tests/
    ├── conftest.py        # Test fixtures
    ├── test_services.py   # Service unit tests
    ├── test_tools.py      # Tool unit tests
    └── test_integration.py # Integration tests
```

## Installation

1. Install dependencies:
```bash
# Using uv (recommended)
cd /path/to/siemens
uv sync

# Or using pip
pip install -e .
```

2. Set up environment variables:
```bash
# Create .env file
echo "OPENAI_API_KEY=your-openai-api-key" > .env
echo "OPENWEATHER_API_KEY=your-weather-api-key" >> .env  # Optional
```

## Usage

### Basic Tool Execution

```python
import asyncio
from ai_tool_invoke.services import OpenAILLMProvider
from ai_tool_invoke.orchestrator import ToolRegistry

async def main():
    # Initialize
    llm = OpenAILLMProvider(api_key="your-key")
    orchestrator = ToolRegistry.create_orchestrator(llm)

    # Execute a tool
    result = await orchestrator.execute_tool(
        "detect_language",
        text="Bonjour le monde"
    )

    print(result["data"]["language"])  # Output: fr

asyncio.run(main())
```

### LLM-Driven Tool Invocation

```python
async def main():
    llm = OpenAILLMProvider(api_key="your-key")
    orchestrator = ToolRegistry.create_orchestrator(llm)

    # Let LLM choose the tool
    result = await orchestrator.invoke_from_prompt(
        "What's the weather like in London?"
    )

    print(f"Tool: {result['tool_call']['tool_name']}")
    print(f"Result: {result['execution']['data']}")

asyncio.run(main())
```

### PDF Summarization

```python
async def main():
    llm = OpenAILLMProvider(api_key="your-key")
    orchestrator = ToolRegistry.create_orchestrator(llm)

    # Summarize PDF
    result = await orchestrator.execute_tool(
        "summarize_pdf",
        source="document.pdf",
        chunk_size=2000
    )

    print(result["data"]["final_summary"])

asyncio.run(main())
```

## Running Tests

The project includes comprehensive tests covering:
- Unit tests for all services
- Unit tests for all tools
- Integration tests for orchestration
- End-to-end workflow tests

Run tests with pytest:

```bash
# Run all tests
pytest ai_tool_invoke/tests/ -v

# Run with coverage
pytest ai_tool_invoke/tests/ --cov=ai_tool_invoke --cov-report=html

# Run specific test file
pytest ai_tool_invoke/tests/test_services.py -v

# Run specific test
pytest ai_tool_invoke/tests/test_tools.py::TestSummarizeTextTool::test_execute_success -v
```

### Test Coverage

The test suite covers:
- ✅ Service layer functionality
- ✅ Tool wrapper logic
- ✅ Error handling and edge cases
- ✅ LLM-driven tool selection
- ✅ API client behavior
- ✅ End-to-end workflows

## Available Tools

### 1. extract_pdf_text
Extracts text from PDF files or URLs.

**Parameters:**
- `source` (required): Local file path or HTTP URL

**Returns:**
```json
{
  "success": true,
  "data": {
    "extracted_text": "...",
    "num_pages": 5
  }
}
```

### 2. summarize_text
Summarizes text using LLM.

**Parameters:**
- `text` (required): Text to summarize
- `system_prompt` (optional): Custom system prompt
- `max_length` (optional): Maximum summary length in words

**Returns:**
```json
{
  "success": true,
  "data": {
    "summary": "...",
    "prompt": {
      "system": "...",
      "user": "..."
    },
    "metadata": {
      "original_length": 1000,
      "summary_length": 150
    }
  }
}
```

### 3. summarize_pdf
Extracts and summarizes PDF documents.

**Parameters:**
- `source` (required): PDF path or URL
- `chunk_size` (optional): Size for text chunking (default: 2000)
- `stream` (optional): Enable streaming results (default: false)

**Returns:**
```json
{
  "success": true,
  "data": {
    "final_summary": "...",
    "chunk_summaries": ["...", "..."],
    "num_chunks": 3
  }
}
```

### 4. detect_language
Detects the language of text.

**Parameters:**
- `text` (required): Text to analyze

**Returns:**
```json
{
  "success": true,
  "data": {
    "language": "en"
  }
}
```

### 5. fetch_weather
Retrieves current weather data.

**Parameters:**
- `city` (required): City name
- `units` (optional): "metric" or "imperial" (default: "metric")

**Returns:**
```json
{
  "success": true,
  "data": {
    "weather": {
      "city": "London",
      "temperature": 15.5,
      "conditions": "partly cloudy",
      "wind_speed": 5.2
    },
    "api_call": {
      "endpoint": "...",
      "status_code": 200
    }
  }
}
```

### 6. fetch_exchange_rate
Retrieves currency exchange rates.

**Parameters:**
- `base_currency` (required): Base currency code (e.g., "USD")
- `target_currency` (required): Target currency code (e.g., "EUR")

**Returns:**
```json
{
  "success": true,
  "data": {
    "exchange_rate": {
      "base": "USD",
      "target": "EUR",
      "rate": 0.92
    },
    "api_call": {
      "endpoint": "...",
      "status_code": 200
    }
  }
}
```

### 7. evaluate_llm_responses ⭐NEW
Evaluates LLM response quality against ground truth.

**Parameters:**
- `ground_truth` (required): The expected/correct response
- `response` (required): The actual LLM response to evaluate

**Returns:**
```json
{
  "success": true,
  "data": {
    "metrics": {
      "cosine_similarity": 0.95,
      "lexical_similarity": 0.87,
      "answer_conciseness": 0.92
    },
    "interpretation": {
      "cosine_similarity": "Very high semantic similarity",
      "lexical_similarity": "High word overlap",
      "conciseness": "Excellent length match"
    }
  }
}
```

### 8. hallucination_checker ⭐NEW
Checks if LLM response contains hallucinated information.

**Parameters:**
- `ground_truth` (required): The source of truth
- `response` (required): The LLM response to check

**Returns:**
```json
{
  "success": true,
  "data": {
    "has_hallucination": false,
    "confidence": 0.95,
    "hallucinated_content": [],
    "explanation": "No hallucinations detected"
  }
}
```

## SOLID Principles in Action

### Single Responsibility Principle
Each class has one clear purpose:
- `PDFTextExtractor`: Only extracts text from PDFs
- `TextSummarizer`: Only summarizes text
- `WeatherAPIClient`: Only fetches weather data

### Open/Closed Principle
The system is open for extension but closed for modification:
- Add new LLM providers by implementing `ILLMProvider`
- Add new tools by implementing `ITool`
- No need to modify existing code

### Liskov Substitution Principle
All implementations are interchangeable:
- Any `ILLMProvider` can be used for summarization
- Any `IAPIClient` can be used for data fetching

### Interface Segregation Principle
Small, focused interfaces:
- `ITool`: Tool execution contract
- `ITextExtractor`: Text extraction only
- `ITextSummarizer`: Summarization only
- `ILanguageDetector`: Detection only

### Dependency Inversion Principle
Depend on abstractions:
- Tools depend on `ITextExtractor`, not `PDFTextExtractor`
- Summarizer depends on `ILLMProvider`, not `OpenAILLMProvider`
- Easy to mock for testing

## Examples

Run the provided examples:

```bash
# Basic usage examples
python ai_tool_invoke/examples/basic_usage.py

# PDF summarization examples
python ai_tool_invoke/examples/pdf_summarization.py
```

## Error Handling

All tools return structured results with error information:

```python
result = await orchestrator.execute_tool("extract_pdf_text", source="missing.pdf")

if not result["success"]:
    print(f"Error: {result['error']}")
    # Output: Error: File not found: missing.pdf
```

## Testing Strategy

The project uses a comprehensive testing strategy:

1. **Unit Tests**: Test individual components in isolation
2. **Integration Tests**: Test component interactions
3. **Fixtures**: Reusable test setup with dependency injection
4. **Mocking**: Mock external services (LLM, APIs) for reliable tests

## Contributing

To extend the system:

1. **Add a new tool**:
   - Create service implementing appropriate interface
   - Create tool class implementing `ITool`
   - Add tests
   - Register in `ToolRegistry`

2. **Add a new LLM provider**:
   - Implement `ILLMProvider` interface
   - Add configuration
   - Test with existing tools

3. **Add a new API client**:
   - Implement `IAPIClient` interface
   - Create corresponding tool
   - Add tests

## License

This project is part of an AI QA Engineer assignment for Siemens.
