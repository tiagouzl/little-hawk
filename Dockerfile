FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

# pip install precisa do fonte (setuptools lê os pacotes em pyproject); .dockerignore
# já exclui *.npz, *_meta.json, venv/ e .git
COPY . .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[api]"
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
