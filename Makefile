PYTHON = python3
VENV = .venv
ACTIVATE = . $(VENV)/bin/activate
CONFIG ?= configs/config_file.yml

.PHONY: setup data train generate clean split purge clean-env freeze

all: generate clean split train

setup:
	$(PYTHON) -m venv $(VENV)
	$(ACTIVATE) && pip install --upgrade pip
	$(ACTIVATE) && pip install -r requirements.txt

data:
	$(ACTIVATE) && python scripts/download_data.py

train:
	$(ACTIVATE) && python src/MuTGN/main.py

generate:
	$(ACTIVATE) && python src/Data/data_generation.py 

clean:
	$(ACTIVATE) && python src/Data/data_cleaning.py 

split:
	$(ACTIVATE) && python src/Data/data_splitting.py 	

purge:
	rm -rf models/* reports/*

clean-env:
	rm -rf $(VENV)

freeze:
	$(ACTIVATE) && pip freeze > requirements.txt
