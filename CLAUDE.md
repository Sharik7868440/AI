# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Environment is managed with `uv`. On Windows/PowerShell, activate the venv with `.venv\Scripts\Activate.ps1` (not the bash `source` form shown in the README).

- Install / sync deps in editable mode: `uv pip install -e .`
- Run the MCP server: `uv run main.py`
- Run all tests: `uv run pytest`
- Run a single test file: `uv run pytest tests/test_document.py`
- Run a single test: `uv run pytest tests/test_document.py::TestBinaryDocumentToMarkdown::test_binary_document_to_markdown_with_pdf`

Requires Python >= 3.10 (per `pyproject.toml`).

## Architecture

This is an MCP (Model Context Protocol) server that exposes document/utility tools to AI assistants via `FastMCP`.

- `main.py` — server entry point. Builds a single `FastMCP("docs")` instance, registers tool functions on it, and calls `mcp.run()`. This is the only place tools become reachable to clients — defining a function in `tools/` does **not** expose it.
- `tools/` — plain Python module of pure functions; each function is a candidate MCP tool. No registration logic lives here. `tools/__init__.py` is empty.
- `tests/` — pytest tests that import functions directly from `tools/` (no MCP layer involved). Binary fixtures live in `tests/fixtures/` and are loaded with `open(..., "rb")`.

Note: `tools/document.py::binary_document_to_markdown` exists but is **not** currently wired into `main.py`. When adding a tool, registration in `main.py` is a required step that's easy to forget.

## Defining MCP tools (from README)

Tools are registered on the FastMCP instance by calling `mcp.tool()` as a decorator factory applied to the function:

```python
mcp.tool()(my_function)
```

Use `pydantic.Field` on each parameter to provide descriptions that the MCP client surfaces to the model:

```python
from pydantic import Field

def my_tool(
    param1: str = Field(description="Detailed description of this parameter"),
    param2: int = Field(description="Explain what this parameter does"),
) -> ReturnType:
    """Comprehensive docstring here"""
    ...
```

Tool docstrings should:
- Begin with a one-line summary
- Provide a detailed explanation of functionality
- Explain when to use (and when **not** to use) the tool
- Include usage examples with expected input/output

`tools/math.py::add` is the canonical reference example — match its docstring shape (summary, detail paragraph, "When to use" bullets, `>>>` examples) when adding new tools.

## Adding a new tool — checklist

1. Implement the function in a module under `tools/` with `Field(description=...)` on every parameter and a docstring matching the structure above.
2. Import it in `main.py` and register it: `mcp.tool()(new_function)`.
3. Add a test under `tests/` that imports the function directly (bypassing MCP).
