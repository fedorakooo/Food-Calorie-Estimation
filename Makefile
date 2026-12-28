.DEFAULT_GOAL := help

RUN := poetry run python
CLI := poetry run -- food-calorie
SOURCES := src tests scripts
export PORT ?= 7860
export ARTIFACT ?= artifacts/models/portion-model.json
export IMAGE
export GRADIO_ANALYTICS_ENABLED := False

.PHONY: help setup doctor dev lint format format-check typecheck architecture conventions
.PHONY: test test-unit test-integration test-model test-isolation test-inference test-ml-contracts smoke check-fast check
.PHONY: audit-splits prepare-data extract-features train-portion train-detector evaluate-portion evaluate-photo inference

help:
	@printf '%s\n' \
	  'setup                Install locked development and demo dependencies' \
	  'doctor               Check development tools and repository configuration' \
	  'dev                  Start the local demo [PORT=7860] [ARTIFACT=path]' \
	  'check-fast           Lint, format check, architecture, conventions and unit tests' \
	  'check                All checks including types and offline integration tests' \
	  'lint format-check typecheck architecture conventions' \
	  'format               Apply Ruff fixes and Black formatting' \
	  'test test-unit test-integration test-model test-isolation test-inference test-ml-contracts smoke' \
	  'inference            Predict offline with IMAGE=path [ARTIFACT=path]' \
	  'audit-splits         Inspect prepared data without training' \
	  'Explicit ML jobs (require data and may write artifacts):' \
	  'prepare-data extract-features train-portion train-detector evaluate-portion evaluate-photo'

setup:
	@command -v poetry >/dev/null || { echo "ENV002 Install Poetry 2 and add it to PATH."; exit 1; }
	$(RUN) scripts/check_environment.py --mode setup
	poetry check --lock
	poetry install --with demo --no-interaction
	$(RUN) scripts/check_environment.py --mode check

doctor:
	poetry check --lock
	$(RUN) scripts/check_environment.py --mode check

dev inference test test-unit test-integration test-model test-isolation test-inference test-ml-contracts smoke: export HF_HUB_OFFLINE := 1
test test-unit test-integration test-model test-isolation test-inference test-ml-contracts smoke: export OMP_NUM_THREADS := 1
test test-unit test-integration test-model test-isolation test-inference test-ml-contracts smoke: export OPENBLAS_NUM_THREADS := 1

dev:
	$(RUN) scripts/check_environment.py --mode demo --port "$$PORT" --artifact "$$ARTIFACT"
	$(RUN) -m food_calorie_estimation.demo.app --port "$$PORT" --artifact "$$ARTIFACT"

lint:
	$(RUN) -m ruff check --no-fix $(SOURCES)

format:
	$(RUN) -m ruff check --fix $(SOURCES)
	$(RUN) -m black $(SOURCES)

format-check:
	$(RUN) -m black --check $(SOURCES)

typecheck:
	$(RUN) -m mypy --cache-dir=.mypy_cache/app src
	$(RUN) -m mypy --strict --cache-dir=.mypy_cache/scripts scripts

architecture:
	$(RUN) scripts/check_architecture.py src

conventions:
	$(RUN) scripts/check_conventions.py $(SOURCES)

test-unit:
	$(RUN) -m pytest -q tests/unit tests/architecture

test-integration:
	$(RUN) -m pytest -q tests/integration

audit-splits:
	@$(CLI) audit-splits

test-isolation:
	$(RUN) -m pytest -q tests/unit/test_isolation.py tests/unit/test_fpb.py tests/integration/test_*isolation.py

test-inference:
	$(RUN) -m pytest -q tests/integration/test_photo_protocol.py

test-ml-contracts: test-isolation test-inference
	$(RUN) -m pytest -q tests/unit/test_fingerprints.py tests/unit/test_feature_store.py tests/unit/test_energy_density.py \
	  tests/integration/test_feature_cache.py tests/integration/test_detector_cache.py \
	  tests/integration/test_density_compatibility.py tests/integration/test_food101.py

test-model:
	$(RUN) -m pytest -q tests/integration/test_detector.py tests/integration/test_portion*.py

smoke: doctor
	$(RUN) -m pytest -q tests/integration/test_cli.py tests/integration/test_demo.py

test:
	$(RUN) -m pytest -q

check-fast: lint format-check conventions architecture test-unit

check: doctor lint format-check conventions architecture typecheck test

prepare-data:
	$(CLI) prepare-data --config configs/data.yaml

extract-features:
	$(CLI) $@ $(if $(filter 1,$(REBUILD)),--rebuild-cache)

evaluate-photo evaluate-portion:
	$(CLI) $@

train-portion:
	$(RUN) scripts/check_environment.py --mode training --model portion
	$(CLI) fit-portion

train-detector:
	$(RUN) scripts/check_environment.py --mode training --model detector
	$(CLI) fit-detector $(if $(filter 1,$(REBUILD)),--rebuild-cache)

inference:
	@$(RUN) scripts/check_environment.py --mode inference --image "$$IMAGE" --artifact "$$ARTIFACT"
	@$(CLI) predict-portion --artifact "$$ARTIFACT" -- "$$IMAGE"
