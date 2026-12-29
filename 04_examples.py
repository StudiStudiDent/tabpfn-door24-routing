"""What does ONE number look like? Rank the rows of a text dataset by the out-of-fold probe feature and show the
lowest / highest scored texts next to their true label. Free (no API tokens).

  python 04_examples.py --dataset sentiment --fold 0
Writes figures/examples_<dataset>.md (and prints it).
"""
import argparse
from pathlib import Path

import numpy as np

import compress
import data

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='sentiment')
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--n', type=int, default=5)
a = ap.parse_args()

fold = data.load_fold(a.dataset, a.fold)
did_name, _ = data.ALL_DATASETS[a.dataset]
sp = data.mb.load_split(data.mb.MulTaBenchDatasetID[did_name], a.fold, with_image_files=False)
col = fold.rich[0][0]
text = sp.x_train[col].iloc[fold.train_index].astype(str).reset_index(drop=True)

Etr, Ete = compress.concat_rich(fold)
n_classes = len(fold.classes) if fold.classes is not None else 0
Ftr, _ = compress.probe_oof(Etr, fold.y_train, Ete, fold.task, n_classes, compress.LinearProbe())
# one scalar per row: the probe feature (binary/regression) or the probability of the last class (multiclass)
score = Ftr[:, -1]
order = np.argsort(score)
out = [f'# {a.dataset}, fold {a.fold}: train rows ranked by the single out-of-fold probe number', '']
for title, idx in [('LOWEST probe number', order[:a.n]), ('MIDDLE', order[len(order)//2 - a.n//2: len(order)//2 + a.n//2 + 1]),
                   ('HIGHEST probe number', order[-a.n:])]:
    out.append(f'## {title}')
    for i in idx:
        out.append(f'- score {score[i]:.3f} | label {fold.y_train[i]:.3g} | {text[i][:160]!r}')
    out.append('')
Path('figures').mkdir(exist_ok=True)
Path(f'figures/examples_{a.dataset}.md').write_text('\n'.join(out))
print('\n'.join(out))
