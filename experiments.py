import numpy as np
from numpy import array as npa
import pandas as pd
from time import sleep

from modeling import filter_rs_df, run_model_kf, run_model_df, run_model_df_repeat
from regressors import *
from utils import MRE, subsets

from metals import metal_names
rand_states = [42, 20, 17, 60, 99]


def none_to_nan(arr):
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] is None:
                arr[i, j] = np.nan

def get_features(metal_name, metal_names, input_log=True, output_log=True,
                 include_birth=False, include_other_finals=False, include_final_cond=False,
                 include_other_inits=True):
    if input_log:
        log_infix = ' log '
    else:
        log_infix = ' '
    # incolnames = []
    incolnames = ['n_worms',
                  'stage',
                  'manure',
                  'ph',
                  'acidity0',
                  'cond0',
                  # 'acidity',
                  # 'cond',
                  ]
    if include_birth:
        incolnames += ['vhatch_cum', 'cocoon_cum', 'vcocoon_cum', 'hatch_cum']
    incolnames += [f'{metal_name}{log_infix}m0']
    if include_other_inits:
        incolnames += [f'{met}{log_infix}m0' for met in metal_names if met != metal_name]
    if include_other_finals:
        incolnames += [f'{met}{log_infix}m_t' for met in metal_names if met != metal_name]
    if include_final_cond:
        incolnames += ['acidity', 'cond']

    outcolname = f'{metal_name} m_t'  # fixme
    # NB: log must not be used for target even if target_log is True
    # because the pipeline takes care of that

    if outcolname in incolnames:
        incolnames.remove(outcolname)

    return incolnames, outcolname


if __name__ == '__main__':
    df1 = pd.read_excel('data/augmented.xlsx')
    df1.rename(columns={'repete': 'repeat'}, inplace=True)
    df1 = df1[df1['week']==7]
    df2 = pd.read_excel('data/metals_results_details.xlsx')
    join_cols = ['species', 'ph', 'manure', 'repeat', 'n_worms']
    df = df1.set_index(join_cols).join(df2.set_index(join_cols), how='inner')
    df.reset_index(inplace=True)  # todo check later

    # add log features
    for met in metal_names:
        df[f'{met} log m0'] = np.log(df[f'{met} m0'])
        df[f'{met} log m_t'] = np.log(df[f'{met} m_t'])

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

    species = 2
    if input_log:
        log_infix = ' log '
    else:
        log_infix = ' '
    for metal_name in metal_names:
        incolnames, outcolname = get_features(metal_name, metal_names, input_log=input_log, output_log=target_log,
                                              include_birth=include_birth, include_other_finals=include_other_finals,
                                              include_final_cond=include_final_cond, include_other_inits=include_other_inits)


        for i, (hyp, model) in enumerate(get_models_gen()):
            # all_metrics = run_model_kf(df, model, incolnames, outcolname, repeat=None, species=species)
            # if all_metrics.mean(0)[1] > .7:
            #     print(metal_name, i, all_metrics.mean(0))

            all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                              target_log=target_log)
            none_to_nan(all_metrics)
            mean_metrics = all_metrics.mean(0)
            if mean_metrics[1] > 0.7:
                print(metal_name, i, mean_metrics)


    # feature selection
    model = MLPRegressor(activation='tanh', hidden_layer_sizes=(20,), learning_rate='adaptive', learning_rate_init=0.01,
                         max_iter=2000,
                        validation_fraction=0.0)
    for i, subset in enumerate(subsets(incolnames)):
        if i % 100 == 0:
            print(i)
            sleep(5)
        subset = list(subset)
        all_metrics = run_model_df_repeat(df, model, subset, outcolname, repeat=None, species=species,
                                          target_log=target_log)
        none_to_nan(all_metrics)
        mean_metrics = all_metrics.mean(0)
        if mean_metrics[1] > 0.7:
            print(i, mean_metrics)




