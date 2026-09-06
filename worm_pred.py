import numpy as np
import pandas as pd

from experiments import get_features_inverse
from utils import none_to_nan
from metals import metal_names
from modeling import run_model_df_repeat
from regressors import get_models_gen

df = pd.read_excel('data/joined.xlsx')
hyp_models = list(get_models_gen())
# Open the file for writing (overwrites if it exists)
with open('reverse-results.txt', 'w') as f:
    for species in [1, 2]:
        for metal_name in metal_names:
            incolnames, outcolname = get_features_inverse(metal_name, metal_names, use_log=True)
            for i, (hyp, model, name) in enumerate(hyp_models):
                all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                                  target_log=False)
                none_to_nan(all_metrics)
                mean_metrics = all_metrics.mean(0)
                # if mean_metrics[1] > 0.7:
                t = mean_metrics[[7, 6, 1, 0]]
                t[0] = np.sqrt(t[0])
                t[1] = np.sqrt(t[1])
                t = ', '.join(["%.4f" % x for x in t])
                # Write each part to the file, keeping the same separators
                print(f'{species}, {metal_name}, {name}', end=', ', file=f)
                print(str(hyp).replace(',', ';'), end=', ', file=f)
                print(t, file=f)  # this adds the final newline
