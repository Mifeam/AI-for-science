"""Regenerate the README figure using the recorded seed-zero predictions."""
import matplotlib.pyplot as plt
import numpy as np
from reproduce import load, ROOT, RESULTS

_, _, tests = load()
with np.load(RESULTS / 'seed0.npz') as data:
    mean, low, high = [data['test_ood_' + k].ravel() for k in ('mean','lower','upper')]
strain, _, stress = tests['test_ood'].T
order = strain.argsort()
x = strain[order]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout='constrained')
for i, ax in enumerate(axes):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(length=0, pad=6, colors='#354355')
    ax.grid(axis='y', color='#e4eaee')
    ax.set_axisbelow(True)
    ax.set_xlabel('Scaled strain', labelpad=8)
    ax.set_xlim(0, .8)
    center = mean if i else 0
    ax.fill_between(x, (low-center)[order], (high-center)[order], color='#b1dfdc', label='90% interval')
    ax.scatter(strain, stress-center, s=6, color='#a34015', alpha=.55, linewidth=0, label='Observed')
    ax.plot(x, (mean-center)[order], color='#004b5c', lw=1.8, label='Model')
    ax.set_title(['Scaled stress at 200°C', 'Residual (observed − predicted)'][i],
                 loc='left', weight='bold', pad=12, color='#152e46')
axes[0].legend(loc='lower right', frameon=False)
fig.savefig(ROOT / 'transfer.png', dpi=160)
