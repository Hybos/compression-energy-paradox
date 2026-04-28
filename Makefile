.PHONY: install dry run analyze clean help

PY := python3

help:
	@echo "Targets:"
	@echo "  install   Instala dependencias (usa venv recomendado)."
	@echo "  dry       Ejecuta un dry-run que estima coste sin llamar APIs."
	@echo "  run       Ejecuta el experimento completo (270 llamadas)."
	@echo "  resume    Retoma una ejecucion interrumpida (idempotente)."
	@echo "  analyze   Genera tabla y figuras desde results/raw_runs.jsonl."
	@echo "  clean     Borra results/ y figures/."

install:
	$(PY) -m pip install -r requirements.txt

dry:
	$(PY) src/run_experiment.py --dry

run:
	$(PY) src/run_experiment.py

resume:
	$(PY) src/run_experiment.py --resume

analyze:
	$(PY) src/analyze.py

clean:
	rm -rf results figures
