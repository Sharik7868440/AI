# AI Projects
 
A collection of AI and Python projects.
 
| Project | What it does | Where |
|---|---|---|
| [US Stock Analyser](us_stock_analyser/) | Scores any US stock and tells you whether it's in a buy zone today or which price to wait for, with an event calendar for the next 2 weeks | [`us_stock_analyser/`](us_stock_analyser/) |
| [Document Tools](#document-tools) | Tools for converting and processing document formats, exposed through an MCP server for AI assistants | Repository root |
 
---
 
## US Stock Analyser
 
A Streamlit app that analyses US stocks using free, live Yahoo Finance data (no API key needed).
 
- **A verdict for today:** "Buy zone today", or the exact price to wait for, with a stop-loss, a target and the reward-to-risk ratio.
- **Four scores (0 to 100):** technical, fundamental, news and events, weighted to your time horizon (swing, balanced or long-term).
- **Measured event impact:** how each stock actually moved on its past earnings days and on past Fed, inflation and jobs-report days.
- **Loss control:** position sizing based on how much you're willing to lose per trade, sell-by dates before earnings, and stricter rules in a falling market.
- **New listings:** works on recent IPOs, showing which signals aren't available yet and when they will be.
- **Upcoming events page:** everything scheduled in the next 2 weeks that can move stocks, including Fed and central-bank decisions, economic data, political deadlines, big-company earnings and market holidays.
- **Compare mode:** rank up to 8 stocks side by side.
 
### Quick start
 
Requires Python 3.10 or newer.
 
```bash
cd us_stock_analyser
pip install -r requirements.txt
streamlit run app.py
```
 
On Windows, if `pip` or `streamlit` aren't recognised, use `py -m pip install -r requirements.txt` and `py -m streamlit run app.py`.
 
See the [US Stock Analyser README](us_stock_analyser/README.md) for how the scores, verdicts and event calendar work.
 
> Educational tool, not financial advice. Scores are rule-based heuristics on public data that can be delayed, incomplete or wrong.
 
---
 
## Document Tools
 
A Python package implementing a variety of document-related tools for converting and processing document formats. These tools are exposed through an MCP server interface for seamless integration with AI assistants.
 
### Setup
 
```bash
# Create a virtual env and activate it
uv venv
source .venv/bin/activate
 
# Install the package in development mode
uv pip install -e .
```
 
### Running
 
```bash
# Start the MCP server
uv run main.py
```
 
### Testing
 
```bash
# Run all tests
uv run pytest
```
 
### Development
 
#### Tool Definitions
 
Tools are defined as Python functions and registered with the MCP server:
 
```python
mcp.tool()(my_function)
```
 
Tool descriptions should:
 
- Begin with a one-line summary
- Provide detailed explanation of functionality
- Explain when to use (and not use) the tool
- Include usage examples with expected input/output
 
Use `Field` from pydantic for parameter descriptions:
 
```python
from pydantic import Field
 
def my_tool(
    param1: str = Field(description="Detailed description of this parameter"),
    param2: int = Field(description="Explain what this parameter does")
) -> ReturnType:
    """Comprehensive docstring here"""
    # Implementation
```
 
