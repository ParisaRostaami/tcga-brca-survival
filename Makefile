.PHONY: data results test

data:
	python -m brca_survival.download --out data/raw

results:
	python -m brca_survival.cohort
	python -m brca_survival.km
	python -m brca_survival.cox
	python -m brca_survival.ml

test:
	pytest -q
