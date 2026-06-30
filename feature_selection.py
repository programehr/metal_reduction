import os
import re

import numpy as np
from numpy import array as npa
import pandas as pd
from time import sleep
import matplotlib.pyplot as plt

import winsound

from modeling import filter_rs_df, run_model_kf, run_model_df, run_model_df_repeat
from regressors import *
from utils import MRE, subsets

from metals import metal_names

from experiments import get_features

rand_states = [42, 20, 17, 60, 99]


def none_to_nan(arr):
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] is None:
                arr[i, j] = np.nan

if __name__ == '__main__':
    df = pd.read_excel('data/joined.xlsx')
    model1 = MLPRegressor(loss='squared_error',
                 activation='tanh',  # todo note: activation was changed!
                 alpha=0.0001, batch_size='auto',
                 learning_rate='adaptive', learning_rate_init=0.01, power_t=0.5,
                 max_iter=2000, shuffle=True,
                 tol=0.0001, verbose=False,
                 momentum=0.9, nesterovs_momentum=True, early_stopping=False, validation_fraction=0.0,
                 beta_1=0.9, beta_2=0.999,
                 epsilon=1e-08, n_iter_no_change=10, max_fun=15000,
                random_state=42,
                 hidden_layer_sizes=(20,), solver='adam')

    model2 =  SVR(kernel='rbf', gamma='scale',
                    shrinking=False, cache_size=200, verbose=False, max_iter=-1,
                    C=10, epsilon=.1)

    models = [model1, model2]

    species = 1
    for metal_name in metal_names:
        for model in models:
            # # include_birth
            # incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
            #                                       include_birth=True, include_other_finals=False,
            #                                       include_final_cond=False,
            #                                       include_other_inits=False)
            # all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
            #                                   target_log=True)
            # none_to_nan(all_metrics)
            # mean_metrics = all_metrics.mean(0)
            # t = mean_metrics[[7, 6, 1, 0]]
            # t[0] = np.sqrt(t[0])
            # t[1] = np.sqrt(t[1])
            # t = '\t'.join(["%.4f" % x for x in t])
            # print('   birth: ', metal_name, t, str(type(model)).split('.')[-1][:-2])

            # exclude_birth
            incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
                                                  include_birth=False, include_other_finals=False,
                                                  include_final_cond=False,
                                                  include_other_inits=False)
            all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                              target_log=True)
            none_to_nan(all_metrics)
            mean_metrics = all_metrics.mean(0)
            t = mean_metrics[[7, 6, 1, 0]]
            t[0] = np.sqrt(t[0])
            t[1] = np.sqrt(t[1])
            t = '\t'.join(["%.4f" % x for x in t])
            print('no birth: ', metal_name, t, str(type(model)).split('.')[-1][:-2])

            # final condition
            # incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
            #                                       include_birth=False, include_other_finals=False,
            #                                       include_final_cond=True,
            #                                       include_other_inits=False)
            # all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
            #                                   target_log=True)
            # none_to_nan(all_metrics)
            # mean_metrics = all_metrics.mean(0)
            # t = mean_metrics[[7, 6, 1, 0]]
            # t[0] = np.sqrt(t[0])
            # t[1] = np.sqrt(t[1])
            # t = '\t'.join(["%.4f" % x for x in t])
            # print('final: ', metal_name, t, str(type(model)).split('.')[-1][:-2])

            # # others init
            # for other_metal in [m for m in metal_names if m!=metal_name]:
            #     incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
            #                                           include_birth=False, include_other_finals=False,
            #                                           include_final_cond=False,
            #                                           include_other_inits=False)
            #     incolnames += [other_metal + ' log m0']
            #
            #     all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
            #                                       target_log=True)
            #     none_to_nan(all_metrics)
            #     mean_metrics = all_metrics.mean(0)
            #     t = mean_metrics[[7, 6, 1, 0]]
            #     t[0] = np.sqrt(t[0])
            #     t[1] = np.sqrt(t[1])
            #     t = '\t'.join(["%.4f" % x for x in t])
            #     print('+init ' + other_metal +': ',  metal_name, t, str(type(model)).split('.')[-1][:-2])

            # other finals
            for other_metal in [m for m in metal_names if m != metal_name]:
                incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
                                                      include_birth=False, include_other_finals=False,
                                                      include_final_cond=False,
                                                      include_other_inits=False)
                incolnames += [other_metal + ' log m_t']

                all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                                  target_log=True)
                none_to_nan(all_metrics)
                mean_metrics = all_metrics.mean(0)
                t = mean_metrics[[7, 6, 1, 0]]
                t[0] = np.sqrt(t[0])
                t[1] = np.sqrt(t[1])
                t = '\t'.join(["%.4f" % x for x in t])
                print('+final ' + other_metal + ': ', metal_name, t, str(type(model)).split('.')[-1][:-2])

            incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
                                                  include_birth=False, include_other_finals=True,
                                                  include_final_cond=False,
                                                  include_other_inits=False)

            all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                              target_log=True)
            none_to_nan(all_metrics)
            mean_metrics = all_metrics.mean(0)
            t = mean_metrics[[7, 6, 1, 0]]
            t[0] = np.sqrt(t[0])
            t[1] = np.sqrt(t[1])
            t = '\t'.join(["%.4f" % x for x in t])
            print('+final all' + ': ', metal_name, t, str(type(model)).split('.')[-1][:-2])

    ####
    # reproduction comparison
    categories = ['Zn-MLP', 'Zn-SVR', 'Cd-SVR', 'Cr-MLP', 'Cr-SVR', 'Ni-SVR']
    var1 = [0.6916, 0.7170, 0.6418, 0.6806, 0.7426, 0.6633]
    var2 = [0.7407, 0.7256, 0.7388, 0.7933, 0.7798, 0.7309]
    labels = ['w/ reproduction', 'w/o reproduction']
    title = 'Effect of reproduction factors'
    # final cond comparison
    categories = ['Zn-MLP', 'Zn-SVR', 'Cd-SVR', 'Cr-MLP', 'Cr-SVR', 'Ni-MLP', 'Ni-SVR']
    var1 = [0.7407, 0.7256, 0.7388, 0.7933, 0.7798, 0.6024, 0.7309]
    var2 = [0.6069, 0.5078, 0.4913, 0.5727, 0.5000, 0.7726, 0.7456]
    labels = ['w/o final conditions', 'w/ final conditions']
    title = 'Effect of final conditions'



    # make the plot
    # Set up the bar positions
    x = np.arange(len(categories))  # Label locations
    width = 0.35  # Width of bars
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, var1, width, label=labels[0], color='skyblue')
    bars2 = ax.bar(x + width/2, var2, width, label=labels[1], color='lightcoral')
    # Customize the plot
    ax.set_xlabel('Element-Model')
    ax.set_ylabel('test r2')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    # Add value labels on bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3),  # 3 points vertical offset
                       textcoords="offset points",
                       ha='center', va='bottom')
    add_labels(bars1)
    add_labels(bars2)
    plt.tight_layout()
    plt.show()
####









