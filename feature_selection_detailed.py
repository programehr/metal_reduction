from time import sleep

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from experiments import get_features
from modeling import run_model_df_repeat
from utils import subsets, none_to_nan
from metals import metal_names

# use backward search for feature selection

include_other_finals = True  # whether to include final values of other metals as input features
# include_other_finals = False
include_birth = True
# include_birth = False
include_other_inits = True
# include_other_inits = False
input_log = True
# input_log = False
target_log = True
# target_log = False
include_final_cond = False  # whether to include final acidity and cond as input features


model = MLPRegressor(activation='tanh', hidden_layer_sizes=(25,), learning_rate='adaptive', learning_rate_init=0.01,
                     max_iter=2000,
                    validation_fraction=0.0)
metal_name= 'Zn'
incolnames, outcolname = get_features(metal_name, metal_names, input_log=input_log, output_log=target_log,
                                      include_birth=include_birth, include_other_finals=include_other_finals,
                                      include_final_cond=include_final_cond, include_other_inits=include_other_inits)

df = pd.read_excel('data/joined.xlsx')


########
# select species
species = 2

queue = [incolnames]
visited = [incolnames]
count = 0
good = []
while len(queue):
    subset = queue.pop(0)
    all_metrics = run_model_df_repeat(df, model, subset, outcolname, repeat=None, species=species,
                                      target_log=target_log)
    count += 1
    none_to_nan(all_metrics)
    mean_metrics = all_metrics.mean(0)
    if mean_metrics[1] > 0.7:
        # print(f'good result with {subset}')
        for el in subset:
            new_subset = [x for x in subset if x!=el]
            if new_subset not in visited:
                queue.append(new_subset)
                visited.append(new_subset)
                # print(f'adding {new_subset} to queue')
        good.append((subset, mean_metrics[1]))
    else:
        # print(f'bad result with {subset}')
        pass
    if count % 500 == 0:
        print(count, len(good))
        sleep(5)
        break
