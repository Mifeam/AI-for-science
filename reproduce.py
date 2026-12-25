"""Verify archived predictions or refit the nonlinear model from scratch."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from model import NonlinearModel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'benchmark'
RESULTS = ROOT / 'results'
TESTS = ('test_id', 'test_ood')


def load():
    hashes = json.loads((DATA / 'provenance.json').read_text())['sha256']
    arrays = {}
    for name, digest in hashes.items():
        path = DATA / 'stressstrain' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected benchmark contents: {name}')
        arrays[path.stem] = np.loadtxt(path, delimiter=',', skiprows=1)
    split = np.loadtxt(ROOT / 'split.txt', dtype=int)
    if np.bincount(split).tolist() != [1298, 323, 323, 217]:
        raise ValueError('Unexpected split counts')
    rows = arrays.pop('train')
    return rows[split == 0], rows[split == 3], arrays


def fit(seed, train, calibration, tests):
    config = json.loads((ROOT / 'config.json').read_text())
    model = NonlinearModel(config, 'cpu', seed).fit(train[:, :2], train[:, 2:])
    mu, scale = model.predict(calibration[:, :2])
    residual = abs(calibration[:, 2:] - mu) / scale
    rank = int(np.ceil(0.9 * (len(residual) + 1)))
    q = np.sort(residual.ravel())[rank - 1]
    predictions = {}
    for name, rows in tests.items():
        mu, scale = model.predict(rows[:, :2])
        predictions[name + '_mean'] = mu
        predictions[name + '_lower'] = mu - q * scale
        predictions[name + '_upper'] = mu + q * scale
    return predictions


def score(y, predictions, name, sd):
    lo, mean, hi = (predictions[name + '_' + k].ravel() for k in ('lower', 'mean', 'upper'))
    if any(x.shape != y.shape or not np.isfinite(x).all() for x in (lo, mean, hi)):
        raise ValueError('Invalid prediction shape or non-finite values')
    if not np.all((lo <= mean) & (mean <= hi)):
        raise ValueError('Invalid interval bounds')
    return np.sqrt(np.mean((y - mean)**2)) / sd, np.mean((lo <= y) & (y <= hi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='Train instead of reading saved predictions')
    parser.add_argument('--seed', type=int, choices=range(3), help='Default: all three seeds')
    args = parser.parse_args()
    train, cal, tests = load()
    sd = train[:, 2].std()
    for record in json.loads((RESULTS / 'metrics.json').read_text()):
        seed = record['seed']
        if args.seed is not None and seed != args.seed:
            continue
        if args.refit:
            predictions = fit(seed, train, cal, tests)
        else:
            with np.load(RESULTS / f'seed{seed}.npz', allow_pickle=False) as archive:
                predictions = dict(archive)
        for name in TESTS:
            rmse, coverage = score(tests[name][:, 2], predictions, name, sd)
            print(f'{seed} {name:9} NRMSE {rmse:.5f}   coverage {coverage:.2%}', flush=True)
            expected = record[name]
            if not args.refit:
                np.testing.assert_allclose([rmse, coverage, len(tests[name])],
                                           [expected['nrmse'], expected['coverage'], expected['n']],
                                           rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    main()
