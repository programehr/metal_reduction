from typing import OrderedDict
import pandas as pd
import numpy as np
from numpy import array as npa

from metals import metal_names

# do regression with nearest neighbors

df = pd.read_excel('data/joined.xlsx')

d = OrderedDict()
for i, row in df.iterrows():
    key = row[['manure', 'ph', 'species', 'stage', 'n_worms']]
    key = tuple(key)
    if not key in d:
        d[key] = []
    d[key].append(i)


train_df = pd.DataFrame(columns=df.columns)
test_df = pd.DataFrame(columns=df.columns)

for key, val in d.items():
    if len(val) < 2:
        continue
    ix = val[0]
    test_df = pd.concat([test_df, df.iloc[[ix]]], ignore_index=True)
    ixs = val[1:]
    for ix in ixs:
        train_df = pd.concat([train_df, df.iloc[[ix]]], ignore_index=True)


met = metal_names[0]

for species in [1, 2]:
    for met in metal_names:
        targets = []
        preds = []

        for key, val in d.items():
            if len(val) < 2:
                continue
            if key[2] != species:
                continue
            test_ix = val[0]
            train_ixs = val[1:]
            target = df.iloc[test_ix][f'{met} dif']
            pred = df.iloc[train_ixs][f'{met} dif'].mean()
            targets.append(target)
            preds.append(pred)
        preds = npa(preds)
        targets = npa(targets)
        ybar = targets.mean()
        r2 = 1 - ((targets-preds)**2).sum() / ((targets - ybar)**2).sum()
        print(species, met, r2)



