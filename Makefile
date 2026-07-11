.PHONY: demo api test clean

demo:
	python scripts/run_demo.py

api:
	uvicorn api.app.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest -q

clean:
	rm -rf artifacts/* data/synthetic/*.csv data/processed/*.csv .pytest_cache
