IMAGE ?= voiceguard:1.0.0
CALLS ?= 20000

.PHONY: run docker-build test local bench clean

## One command: build the container, run tests + end-to-end audit, copy reports to ./reports
run: docker-build
	mkdir -p reports
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

docker-build:
	docker build -t $(IMAGE) .

## Without Docker (Python 3.13): pinned install, tests, end-to-end run
local:
	python -m pip install --only-binary=:all: -r requirements.lock
	PYTHONPATH=src python -m pytest tests
	PYTHONPATH=src python -m voiceguard run --calls $(CALLS) --out reports

test:
	PYTHONPATH=src python -m pytest tests

## 100k calls = one full day of production traffic
bench:
	PYTHONPATH=src python -m voiceguard run --calls 100000 --out reports/bench-100k

clean:
	rm -rf reports .pytest_cache .hypothesis
