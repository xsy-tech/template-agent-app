# Repository Guidelines

## Project Structure

Cairn Analyst is a self-contained Streamlit demo for chat-based analysis on synthetic retail data.

- `streamlit_app.py` is the entry point. It wires the sidebar, chat input, and conversation state together.
- `utils/ui.py` renders messages, follow-up actions, and analysis canvases. `utils/agent.py` routes prompts, builds replies, and validates restock orders.
- `utils/data.py` generates demo data. `utils/pricing.py` models price scenarios, `utils/files.py` profiles uploads, and `utils/charts.py` and `utils/format.py` handle presentation.
- `tests/test_app.py` contains headless app and helper tests. `static/` holds SVG branding, and `.streamlit/config.toml` defines the light and dark themes.

## Local Development

本地开发和容器中的服务统一监听 `0.0.0.0`，禁止将 `127.0.0.1` 用作监听地址。浏览器使用 `localhost`、宿主机 IP 或部署域名访问。

Run these commands from the repository root in an activated Python virtual environment.

- `python -m pip install -r requirements.txt` installs the runtime dependencies for Python 3.12.
- `(cd config/development && python -m streamlit run ../../streamlit_app.py)` launches the app with the development profile. Set `AGENT_APP_PACE=0` to skip simulated response delays.
- `python -m pip install pytest` installs the test runner. Run `python -m pytest tests` for the full suite.

## Deployment and Environment Configuration

- Keep production container builds in the root `Dockerfile`. The image must start the app with the production profile, run as a non-root user, and report health through `/_stcore/health`. Keep `.dockerignore` aligned with the runtime files copied into the image.
- Keep environment-specific defaults in `config/development/.streamlit/config.toml` and `config/production/.streamlit/config.toml`. Run Streamlit from the corresponding profile directory and keep shared theme settings in the app-level `.streamlit/config.toml`. Use development-only hot reload and detailed browser errors in the development profile.
- Commit only non-sensitive defaults or placeholders. Inject credentials, database connection settings, and other environment-specific secrets at runtime. Keep local environment files and Streamlit secrets out of Git and the Docker build context.
- Document local startup, image build and run commands, and the health check in `README.md`. Verify the documented local startup and the production container's health when changing deployment configuration.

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
