PY      := ./.venv/bin/python
STREAMLIT := ./.venv/bin/streamlit
CONFIG  ?= configs/default.yaml
PORT    ?= 8501
SUBSET  ?= fingertips_10
PRESET  ?= quick

.DEFAULT_GOAL := help
.PHONY: help setup setup-locked face-regions download metadata extract grid baseline signer-folds attack linear-attack analysis ablations ablations-std overfit grid-all plot results status \
        dashboard round test lint smoke all docs clean-cache clean-results disk

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}'

setup:  ## Create the venv (Python 3.11) and install dependencies
	uv venv --python 3.11 .venv
	VIRTUAL_ENV=.venv uv pip install -r requirements.txt
	$(MAKE) face-regions

setup-locked:  ## Same, but from requirements.lock.txt (exact verified versions)
	uv venv --python 3.11 .venv
	VIRTUAL_ENV=.venv uv pip install -r requirements.lock.txt
	$(MAKE) face-regions

face-regions:  ## Regenerate configs/face_regions.yaml from the installed mediapipe
	$(PY) scripts/derive_face_regions.py

download:  ## Download LSA64 (CC BY-NC-SA 4.0 -- read docs/LSA64_LICENSE_NOTES.md)
	$(PY) scripts/download_lsa64.py --dest data/raw

metadata:  ## Build the metadata CSV (path, sign_id, signer_id, repetition)
	$(PY) scripts/build_metadata.py --config $(CONFIG)

extract:  ## Run MediaPipe Holistic over every video (resumable, parallel)
	$(PY) scripts/extract_keypoints.py --config $(CONFIG)

grid:  ## Run the main grid (BiGRU: every subset x split x 3 seeds)
	$(PY) scripts/run_grid.py --config $(CONFIG)

signer-folds:  ## Re-run signer-ID with 5 sign folds (statistical power)
	$(PY) scripts/run_grid.py --config configs/signer_folds.yaml

attack:  ## Attacker-strength study: how much identity can the BEST model extract?
	$(PY) scripts/run_grid.py --config configs/attack.yaml

linear-attack:  ## Linear attacker on average pose: identity with no motion and no deep model
	$(PY) scripts/linear_attacker.py

ablations:  ## Preprocessing ablations (normalization / velocity) vs matched control
	$(PY) scripts/run_grid.py --config configs/ablation_control.yaml
	$(PY) scripts/run_grid.py --config configs/ablation_nonorm.yaml
	$(PY) scripts/run_grid.py --config configs/ablation_novel.yaml
	$(PY) scripts/make_ablations.py

ablations-std:  ## Normalization ablation with standardized inputs in both arms (the fair one)
	$(PY) scripts/run_grid.py --config configs/ablation_std_control.yaml
	$(PY) scripts/run_grid.py --config configs/ablation_std_nonorm.yaml
	$(PY) scripts/make_ablations.py

overfit:  ## Train/test curves: is the all_543 dip capacity or missing information?
	$(PY) scripts/overfitting_check.py --config $(CONFIG)

analysis:  ## Worst-case attacker, confidence intervals, paired significance tests
	$(PY) scripts/make_analysis.py --config $(CONFIG)

baseline:  ## Run the dos Santos ResNet-18 reference baseline (reduced grid)
	$(PY) scripts/run_grid.py --config configs/baseline_resnet.yaml

grid-all:  ## Main grid + reference baseline (long; writes results incrementally)
	$(MAKE) grid CONFIG=configs/default.yaml
	$(MAKE) baseline

plot:  ## Build the trade-off figures from results.csv
	$(PY) scripts/make_plot.py --config $(CONFIG)

results:  ## Write RESULTS.md from results.csv
	$(PY) scripts/make_results_md.py --config $(CONFIG)

status:  ## Show extraction / grid progress (safe while a run is in flight)
	$(PY) scripts/status.py --config $(CONFIG)

dashboard:  ## Launch the local Streamlit dashboard in your browser
	$(STREAMLIT) run app/dashboard.py --server.port $(PORT)

round:  ## Run one round: make round SUBSET=hands_only PRESET=quick|full
	$(PY) scripts/run_round.py --subset $(SUBSET) --preset $(PRESET)

lint:  ## Check formatting and obvious errors (ruff)
	@./.venv/bin/python -m ruff check . || echo "  (pip install ruff to enable)"

test:  ## Run the test suite
	$(PY) -m pytest -q

smoke:  ## End-to-end pipeline check on 2 signers x 5 signs
	$(PY) scripts/build_metadata.py --config configs/smoke.yaml
	$(PY) scripts/extract_keypoints.py --config configs/smoke.yaml
	$(PY) scripts/run_grid.py --config configs/smoke.yaml
	$(PY) scripts/make_plot.py --config configs/smoke.yaml

all:  ## metadata -> extract -> grid -> baseline -> plot -> RESULTS.md
	$(MAKE) metadata CONFIG=$(CONFIG)
	$(MAKE) extract  CONFIG=$(CONFIG)
	$(MAKE) grid     CONFIG=$(CONFIG)
	$(MAKE) baseline
	$(MAKE) plot     CONFIG=$(CONFIG)
	$(MAKE) results  CONFIG=$(CONFIG)

docs:  ## List the written documentation
	@ls -1 docs/*.md README.md RESULTS.md 2>/dev/null

clean-cache:  ## Delete the preprocessed clip cache (keeps raw keypoints)
	rm -f data/clip_cache_*.npz

clean-results:  ## Delete generated results, keeping raw keypoints and videos
	rm -rf results/figures results/analysis results/confusion results/verification
	rm -f results/results*.csv results/aggregated*.csv results/tradeoff*.csv

disk:  ## Show what this project is using on disk
	@du -sh data/raw data/keypoints results .venv 2>/dev/null || true
	@du -ch data/clip_cache_*.npz 2>/dev/null | tail -1 || true
	@df -h . | tail -1
