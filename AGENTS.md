# Repository Guidelines

## Project Structure

Cairn Analyst is a self-contained Streamlit demo for chat-based analysis on synthetic retail data.

- `streamlit_app.py` is the entry point. It wires the sidebar, chat input, and conversation state together.
- `utils/ui.py` renders messages, follow-up actions, and analysis canvases. `utils/agent.py` routes prompts, builds replies, and validates restock orders.
- `utils/data.py` generates demo data. `utils/pricing.py` models price scenarios, `utils/files.py` profiles uploads, and `utils/charts.py` and `utils/format.py` handle presentation.
- `tests/test_app.py` contains headless app and helper tests. `static/` holds SVG branding, and `.streamlit/config.toml` defines the light and dark themes.

## Local Development

Run these commands from the repository root in an activated Python virtual environment.

- `python -m pip install -r requirements.txt` installs the runtime dependencies, including the pinned Streamlit preview wheel.
- `python -m streamlit run streamlit_app.py` launches the app locally. Set `AGENT_APP_PACE=0` to skip simulated response delays.
- `python -m pip install pytest` installs the test runner. Run `python -m pytest tests` for the full suite.

## Database Configuration

- Supply database connection settings at runtime through external configuration, such as environment variables, an externally provided configuration file, or a secrets manager. This includes the database address, port, name, and credentials or a connection string.
- Keep actual database connection settings and credentials out of source code and version control. Use placeholders in committed configuration examples.

## Coding Style

Use four-space indentation, `snake_case` for modules and functions, `PascalCase` for classes, and type hints for helper parameters and return values. Put routing and analysis in the appropriate `utils/` module and keep Streamlit rendering in the entry point or UI helpers. Use synthetic data for examples and tests.

## Testing

Name tests for the expected behavior, such as `test_recent_chats_reopen_and_reorder`. Use Streamlit `AppTest` for widget interactions and reruns. Test routing, upload profiling, and order validation directly through their helpers. The suite sets `AGENT_APP_PACE=0` automatically.

## Commits and Pull Requests

History contains one commit, `init version`. Use short, descriptive commit subjects. In pull requests, summarize the behavior change, list verification commands and outcomes, link the issue when available, and include screenshots for visible changes.

## Code Discovery

Use the codebase-memory MCP graph to locate symbols and trace calls. Use text search for literals and configuration files.
