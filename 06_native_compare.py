"""Native text (TabPFN reads the raw strings) vs our embedding arms, on the same folds (0, 1). No tokens used."""
import pandas as pd

n = pd.read_csv('results/runs_native.csv')
a = pd.read_csv('results/runs_api.csv')
folds = sorted(n.fold.unique())
ref = a[a.fold.isin(folds)].groupby(['dataset', 'arm']).primary.mean().unstack()[['drop', 'pca30col', 'probe', 'probe+pca4']]
nat = n.groupby(['dataset', 'arm']).primary.mean().unstack()
out = ref.loc[nat.index].join(nat).round(3)
out['best_embedding'] = out[['pca30col', 'probe', 'probe+pca4']].max(axis=1)
out['native_v4 - best_embedding'] = (out['native_v4_default'] - out['best_embedding']).round(3)
out.to_csv('results/native_vs_embeddings.csv')
print(out.to_string())
