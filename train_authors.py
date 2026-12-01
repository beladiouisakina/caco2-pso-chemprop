import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).parent / 'authors_run' / 'data' / 'mine'
METRIC_ARGS = ['--metric', 'mae', '--extra_metrics', 'r2']      # match the authors (see B1)


def train_trial(data_name, seed, hp=None, score_on='val'):
    """Train one Chemprop-RDKit model the authors' way and return the MAE.
    hp: dict of hyperparameters ({} or None = Chemprop's defaults, as in the paper).
    score_on: 'val' (use while tuning) or 'test' (final results only)."""
    assert score_on in ('val', 'test'), "score_on must be 'val' or 'test'"
    hp = hp or {}
    d = DATA_ROOT / data_name
    sd = d / str(seed)
    if score_on == 'val':
        eval_csv, eval_npz = sd / 'val.csv', sd / 'val.npz'
    else:
        eval_csv, eval_npz = d / 'test.csv', d / 'test.npz'

    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, '-c',
               'from chemprop.train import chemprop_train; chemprop_train()',
               '--data_path', str(sd / 'train.csv'),
               '--separate_val_path', str(sd / 'val.csv'),
               '--separate_test_path', str(eval_csv),
               '--dataset_type', 'regression',
               '--smiles_column', 'Drug',
               '--target_columns', 'Y',
               *METRIC_ARGS,
               '--save_dir', tmp,
               '--save_preds', '--quiet', '--num_workers', '0',
               '--features_path', str(sd / 'train.npz'),
               '--separate_val_features_path', str(sd / 'val.npz'),
               '--separate_test_features_path', str(eval_npz),
               '--no_features_scaling']
        for k, v in hp.items():
            cmd += [f'--{k}', str(v)]
        print(f'[train_trial] {data_name} seed {seed} | scoring on {score_on} | hp {hp}', flush=True)
        subprocess.run(cmd, check=True)
        preds = pd.read_csv(Path(tmp) / 'test_preds.csv')['Y'].values

    truth = pd.read_csv(eval_csv)['Y'].values
    assert len(preds) == len(truth), 'prediction and truth lengths differ'
    return float(np.mean(np.abs(preds - truth)))