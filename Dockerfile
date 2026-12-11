ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app

COPY streamlit_app.py ./
COPY utils/ ./utils/
COPY static/ ./static/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY config/production/.streamlit/config.toml ./config/production/.streamlit/config.toml

WORKDIR /app/config/production
USER app
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]

CMD ["python", "-m", "streamlit", "run", "/app/streamlit_app.py"]
