PY ?= python3

check:
	$(PY) -m compileall -q api cli engine runtime transplants utils tests little_hawk_cli.py

lint:
	@if command -v ruff >/dev/null 2>&1; then ruff check .; else echo "ruff não encontrado; instale com 'pip install ruff' para lint"; exit 1; fi

# Código legado compacto (semi-colons): fora do formatador, mas dentro do lint
# (`ruff check .`); verificados limpos em 2026-12
FMT_EXCLUDE = --extend-exclude transplants/,examples/,runtime/,engine/,cli/main.py

fmt:
	@if command -v ruff >/dev/null 2>&1; then ruff format $(FMT_EXCLUDE) .; else echo "ruff não encontrado; instale com 'pip install ruff' para formatar"; exit 1; fi

fmt-check:
	@if command -v ruff >/dev/null 2>&1; then ruff format --check $(FMT_EXCLUDE) .; else echo "ruff não encontrado; instale com 'pip install ruff' para formatar"; exit 1; fi

test:
	$(PY) -m pytest tests/ -v

run-api:
	uvicorn api.server:app --host 0.0.0.0 --port 8000

.PHONY: check lint fmt fmt-check test run-api
