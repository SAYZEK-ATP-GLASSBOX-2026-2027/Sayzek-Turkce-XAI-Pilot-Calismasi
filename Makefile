# Konu 31 demo — Make targets.
# Human runs `make train` in a separate terminal; agents do not run it.

PYTHON ?= python3
VENV   ?= .venv
PY     := $(VENV)/bin/python
PIP    := $(VENV)/bin/pip
CONFIG ?= configs/demo.yaml

.PHONY: setup data fetch smoke train test explain explain-val compare-expl stability stability-reference faithfulness faithfulness-suff tokenizers demo clean help

help:
	@echo "Targets: setup | data | fetch | smoke | train | test | explain | explain-val | compare-expl | stability | stability-reference | faithfulness | faithfulness-suff | tokenizers | demo | clean"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:
	$(PY) scripts/make_synthetic.py --config $(CONFIG)
	$(PY) scripts/fetch_finetune_data.py --config $(CONFIG)

fetch:
	$(PY) scripts/fetch_finetune_data.py --config $(CONFIG)
	$(PY) scripts/fetch_models.py --config $(CONFIG)

smoke:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/train.py --config $(CONFIG) --model berturk --max-steps 20 --smoke
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/train.py --config $(CONFIG) --model electra --max-steps 20 --smoke

train:
	$(PY) scripts/train.py --config $(CONFIG) --model berturk
	$(PY) scripts/train.py --config $(CONFIG) --model electra

test:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) -m pytest -q

explain:
	$(PY) scripts/explain_synthetic.py --config $(CONFIG)

explain-val:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/explain_validation.py --config $(CONFIG)

compare-expl:
	$(PY) scripts/compare_explanations.py --config $(CONFIG)

stability:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/explain_stability.py --config $(CONFIG)
	$(PY) scripts/compare_stability.py --config $(CONFIG)

faithfulness:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/faithfulness.py --config $(CONFIG)

faithfulness-suff:
	$(PY) scripts/faithfulness_suff_delta.py

stability-reference:
	$(PY) scripts/update_stability_reference.py

tokenizers:
	$(PY) scripts/compare_tokenizers.py --config $(CONFIG)

demo:
	$(VENV)/bin/streamlit run app/streamlit_app.py -- --config $(CONFIG)

clean:
	rm -rf outputs/* $(VENV) .pytest_cache __pycache__
