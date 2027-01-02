.PHONY: test ml-test test-all build demo install

install:
	cd edge && pip install -r requirements.txt
	cd webxr && npm install

test:
	cd edge && python3 -m unittest discover -s tests -v

ml-test:
	python3 -m unittest discover -s ml/tests -t . -v

test-all: test ml-test

build:
	cd webxr && npm run build

demo:
	@./start_demo.sh
