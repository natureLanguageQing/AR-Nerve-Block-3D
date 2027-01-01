.PHONY: test build demo install

install:
	cd edge && pip install -r requirements.txt
	cd webxr && npm install

test:
	cd edge && python3 -m unittest discover -s tests -v

build:
	cd webxr && npm run build

demo:
	@./start_demo.sh
