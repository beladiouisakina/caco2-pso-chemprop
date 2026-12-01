# Caco2 PSO tuning of Chemprop-RDKit (COMP1818 coursework)

Code, logs and data for the report on Particle Swarm Optimisation (PSO)
tuning of Chemprop-RDKit on the Caco2_Wang dataset (TDC).

## Contents
- train_authors.py: trains one Chemprop-RDKit model with the authors' settings and returns MAE
- PSO_tune.py: PSO search over depth, hidden size and FFN layers (objective: validation MAE)
- compare_models.py: Final comparison of baseline and tuned
- model_comparison_plot.py: visual representation of the two results
- check_overlap.py: compares train, validation and test molecules for each seed
- data_leakage_check.py: check if any molecule appears twice in train, val, test files
- pso_log_Caco2_Wang_20261120_170430.csv and pso_best_Caco2_Wang_20261120_170430.json: search log and best settings used in the report
- pso_convergence.png and model_comparison.png: report figures
- authors_run/data/mine/caco2_wang: TDC splits (seeds 1 to 5, one shared test set) and RDKit features
- environment.yml and requirements.txt: package versions used

## Setup
1. conda create -n admet-clean python=3.10
2. conda activate admet-clean
3. git clone https://github.com/swansonk14/admet_ai.git admet_ai_v1
4. cd admet_ai_v1
5. git checkout 9c8430862b2afd997ff1d314b30bda4418fa9b33
6. pip install -e ".[tdc]"
7. pip install "numpy==1.26.4" "pandas==2.1.4" "setuptools<81"

## Reproduce
1. python train_authors.py
2. python PSO_tune.py
3. python compare_models.py


## Notes
- The authors' code (Swanson et al., 2024, v1.4.0, commit 9c84308) is not included here.
- Data: Therapeutics Data Commons (Huang et al., 2021).