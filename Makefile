.PHONY: install test run test-client docker

install:
	pip install -r requirements.txt

test:
	python client_test.py

run:
	python server.py

test-client:
	python client_test.py

clean:
	rm -rf .chroma __pycache__

docker:
	docker build -t mcp-rag-bridge .
