# Project Template

DS/ML research template using venv + pip and YAML configs.

## Project structure

```text
project/
│
├── Makefile                        # Automation commands: setup env, download data, train, test, clean, etc.
├── requirements.txt                # Python dependencies (for pip + venv)
├── README.md                       # Main project documentation
├── LICENCE                         # Project licence
├── .gitignore                      # Git ignore rules (data, models, venv, caches, etc.)
│
├── configs/                        # YAML configuration files for experiments (hyperparameters, paths, etc.)
│   └── .gitkeep                    # Placeholder so git tracks this directory even if empty
│
├── data/                           # Project data (NOT tracked in git; only structure is tracked)
│   ├── raw/                        # Original, immutable data dumps (e.g. downloaded from Google Drive)
│   │   └── .gitkeep
│   └── processed/                  # Cleaned / feature-engineered data ready for modeling
│       └── .gitkeep
│
├── scripts/                        # Utility scripts
│   └── download_data.py            # Script to fetch/sync data (e.g. from Google Drive) into data/raw
│
├── src/                            # Source code for the project
│   └── project_name/               # Python package for this project (rename per project)
│       ├── __init__.py             # Makes this a Python package
│       # + add modules here (data loading, models, training, etc.)
│
├── notebooks/                      # Jupyter notebooks for exploration and prototyping
│   └── .gitkeep
│
├── models/                         # Trained model artifacts (ignored by git, structure only)
│   └── .gitkeep
│
├── outputs/                        # Generated outputs: predictions, plots, reports, etc. (ignored by git)
    └── .gitkeep
```
