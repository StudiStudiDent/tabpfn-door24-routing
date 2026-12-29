"""Load one MulTaBench fold as: tabular columns + rich-column embeddings (frozen, cached by MulTaBench).

Rich columns = the columns MulTaBench has cached embeddings for (text: e5-small, image: dino-small).
Rows are capped (documented in the README) so the API token budget stays small; the cap is a fixed
random subsample per (dataset, fold), identical for every arm.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
import multabench as mb  # noqa: E402

# 12 core datasets, text and image, binary / multiclass / regression, <= 6 classes. See README for why.
DATASETS = {
    # text
    'fake_job':     ('BIN_TEXT_FAKE_JOB_POSTING', 'text'),
    'kickstarter':  ('BIN_TEXT_KICKSTARTER_FUNDING', 'text'),
    'sentiment':    ('MUL_TEXT_PRODUCT_SENTIMENT', 'text'),
    'michelin':     ('MUL_TEXT_MICHELIN_RESTAURANTS', 'text'),
    'book_price':   ('REG_TEXT_BOOK_PRICE', 'text'),
    'mercari':      ('REG_TEXT_MERCARI_MARKETPLACE', 'text'),
    # image
    'mammography':  ('BIN_IMAGE_MAMMOGRAPHY_CMMD', 'image'),
    'instagram':    ('MUL_IMAGE_JUSTIN_INSTAGRAM', 'image'),
    'cbis_ddsm':    ('MUL_IMAGE_CBIS_DDSM', 'image'),
    'glaucoma':     ('MUL_IMAGE_GLAUCOMA_SMDG', 'image'),
    'amazon_books': ('REG_IMAGE_AMAZON_BEST_SELLER', 'image'),
    'mkphoto':      ('REG_IMAGE_MKPHOTO_BOTS', 'image'),
}
# 18 more loadable core datasets for the cheap-arm breadth run (spotify_genres left out: 114 classes would make a
# "one number per class" probe 113 columns wide). The 12 above are the deep set with the full budget curve.
DATASETS_BREADTH = {
    'jigsaw':          ('BIN_TEXT_JIGSAW_TOXICITY', 'text'),
    'data_sci_salary': ('MUL_TEXT_DATA_SCIENTIST_SALARY', 'text'),
    'us_accidents':    ('MUL_TEXT_US_ACCIDENTS', 'text'),
    'wine':            ('MUL_TEXT_WINE_REVIEW', 'text'),
    'women_clothing':  ('MUL_TEXT_WOMEN_CLOTHING_REVIEW', 'text'),
    'babies_prices':   ('REG_TEXT_BABIES_PRICES', 'text'),
    'book_readability': ('REG_TEXT_BOOK_READABILITY', 'text'),
    'montgomery':      ('REG_TEXT_MONTGOMERY_SALARIES', 'text'),
    'scimago':         ('REG_TEXT_SCIMAGOJR_IMPACT', 'text'),
    'rotten_tomatoes': ('REG_TEXT_ROTTEN_TOMATOES', 'text'),
    'vancouver':       ('REG_TEXT_VANCOUVER_SALARIES', 'text'),
    'video_games':     ('REG_TEXT_VIDEO_GAMES_SALES', 'text'),
    'zomato':          ('REG_TEXT_ZOMATO_RESTAURANTS', 'text'),
    'celeb':           ('BIN_IMAGE_CELEB_ATTRACTIVENESS', 'image'),
    'hateful_meme':    ('BIN_IMAGE_HATEFUL_MEME', 'image'),
    'chexpert':        ('MUL_IMAGE_CHEXPERT', 'image'),
    'zooscan':         ('MUL_IMAGE_ZOOSCAN_ZOOPLANKTON', 'image'),
    'mango_mass':      ('REG_IMAGE_MANGO_MASS', 'image'),
}
ALL_DATASETS = {**DATASETS, **DATASETS_BREADTH}
ENCODER = {'text': 'e5-small', 'image': 'dino-small'}


@dataclass
class Fold:
    name: str
    fold: int
    task: str                      # 'binary' | 'multiclass' | 'regression'
    X_tab_train: pd.DataFrame
    X_tab_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    rich: list = field(default_factory=list)      # [(column, E_train, E_test)]
    classes: np.ndarray = None
    test_index: np.ndarray = None  # positions in the original test split (for examples)
    train_index: np.ndarray = None


def _prep_tab(Xtr, Xte):
    """Object columns -> category (same categories in train and test); everything else numeric."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for c in Xtr.columns:
        if str(Xtr[c].dtype).startswith('datetime'):         # same treatment in every arm: days since 1970
            for X in (Xtr, Xte):
                X[c] = (pd.to_datetime(X[c]) - pd.Timestamp('1970-01-01')).dt.total_seconds() / 86400.0
        elif Xtr[c].dtype == object or str(Xtr[c].dtype).startswith(('string', 'category')):
            cats = pd.Categorical(Xtr[c].astype('string')).categories
            Xtr[c] = pd.Categorical(Xtr[c].astype('string'), categories=cats)
            Xte[c] = pd.Categorical(Xte[c].astype('string'), categories=cats)
    return Xtr, Xte


def load_fold(key, fold, cap_train=2000, cap_test=1000, seed=0):
    did_name, modality = ALL_DATASETS[key]
    did = mb.MulTaBenchDatasetID[did_name]
    sp = mb.load_split(did, fold, with_image_files=False)
    em = mb.load_embeddings(did, fold, encoder=ENCODER[modality])
    task = {'BINARY': 'binary', 'MULTICLASS': 'multiclass', 'REGRESSION': 'regression'}[sp.task_type.name]
    rich_cols = list(em.train.keys())
    tab_cols = [c for c in sp.x_train.columns if c not in rich_cols]

    rng = np.random.default_rng(1000 * seed + fold)
    n_tr, n_te = len(sp.x_train), len(sp.x_test)
    tr_idx = np.sort(rng.choice(n_tr, min(cap_train, n_tr), replace=False))
    te_idx = np.sort(rng.choice(n_te, min(cap_test, n_te), replace=False))

    ytr, yte = sp.y_train.iloc[tr_idx].to_numpy(), sp.y_test.iloc[te_idx].to_numpy()
    classes = None
    keep = np.ones(len(yte), bool)
    if task != 'regression':
        classes = np.array(sorted(pd.unique(ytr)))
        keep = np.isin(yte, classes)                    # drop test rows of classes never seen in train
        lab = {c: i for i, c in enumerate(classes)}
        ytr = np.array([lab[v] for v in ytr])
        yte = np.array([lab[v] for v in yte[keep]])
    else:
        ytr, yte = ytr.astype(float), yte.astype(float)
    te_idx = te_idx[keep]

    Xtr_tab, Xte_tab = _prep_tab(sp.x_train.iloc[tr_idx][tab_cols].reset_index(drop=True),
                                 sp.x_test.iloc[te_idx][tab_cols].reset_index(drop=True))
    rich = [(c, em.train[c][tr_idx].astype(np.float32), em.test[c][te_idx].astype(np.float32)) for c in rich_cols]
    return Fold(key, fold, task, Xtr_tab, Xte_tab, ytr, yte, rich, classes, te_idx, tr_idx)


if __name__ == '__main__':
    for k in DATASETS:
        f = load_fold(k, 0)
        print(f'{k:13s} {f.task:10s} train {len(f.y_train):5d} test {len(f.y_test):5d} '
              f'tab {f.X_tab_train.shape[1]:2d} rich {[(c, e.shape[1]) for c, e, _ in f.rich]}')
