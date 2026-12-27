.PHONY: setup setup-f16 build model model-f16 update clean

setup:
	./scripts/setup.sh --variant q8

setup-f16:
	./scripts/setup.sh --variant f16

build:
	./scripts/setup.sh --skip-model

model:
	./scripts/setup.sh --skip-build --variant q8

model-f16:
	./scripts/setup.sh --skip-build --variant f16

update:
	./scripts/setup.sh --update --variant q8

clean:
	rm -rf vendor models bin/fluidaudiocli __pycache__
