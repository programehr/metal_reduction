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


def none_to_nan(arr):
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] is None:
                arr[i, j] = np.nan

if __name__ == '__main__':
    # test different feature sets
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
                 hidden_layer_sizes=(25,), solver='adam')

    model2 =  SVR(kernel='rbf', gamma='scale',
                    shrinking=False, cache_size=200, verbose=False, max_iter=-1,
                    C=10, epsilon=.1)

    models = [model1, model2]

    species = 2  # select species
    other_inits = {}
    other_finals = {}
    for metal_name in metal_names:
        for model in models:
            # include_birth
            incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
                                                  include_birth=True, include_other_finals=False,
                                                  include_final_cond=False,
                                                  include_other_inits=False)
            all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                              target_log=True)
            none_to_nan(all_metrics)
            mean_metrics = all_metrics.mean(0)
            t = mean_metrics[[7, 6, 1, 0]]
            t[0] = np.sqrt(t[0])
            t[1] = np.sqrt(t[1])
            # t = '\t'.join(["%.4f" % x for x in t])
            t = "%.4f" % t[2]
            print('   birth: ', metal_name, t, str(type(model)).split('.')[-1][:-2])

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
            # t = '\t'.join(["%.4f" % x for x in t])
            t = "%.4f" % t[2]
            print('no birth: ', metal_name, t, str(type(model)).split('.')[-1][:-2])

            # final condition
            incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
                                                  include_birth=False, include_other_finals=False,
                                                  include_final_cond=True,
                                                  include_other_inits=False)
            all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                              target_log=True)
            none_to_nan(all_metrics)
            mean_metrics = all_metrics.mean(0)
            t = mean_metrics[[7, 6, 1, 0]]
            t[0] = np.sqrt(t[0])
            t[1] = np.sqrt(t[1])
            # t = '\t'.join(["%.4f" % x for x in t])
            t = "%.4f" % t[2]
            print('final: ', metal_name, t, str(type(model)).split('.')[-1][:-2])

            # others init
            for other_metal in [m for m in metal_names if m!=metal_name]:
                incolnames, outcolname = get_features(metal_name, metal_names, input_log=True, output_log=True,
                                                      include_birth=False, include_other_finals=False,
                                                      include_final_cond=False,
                                                      include_other_inits=False)
                incolnames += [other_metal + ' log m0']

                all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                                  target_log=True)
                none_to_nan(all_metrics)
                mean_metrics = all_metrics.mean(0)
                t = mean_metrics[[7, 6, 1, 0]]
                t[0] = np.sqrt(t[0])
                t[1] = np.sqrt(t[1])
                # t = '\t'.join(["%.4f" % x for x in t])
                other_inits[(metal_name, other_metal, str(type(model)).split('.')[-1][:-2])] = t[2]
                t = "%.4f" % t[2]
                print('+init ' + other_metal +': ',  metal_name, t, str(type(model)).split('.')[-1][:-2])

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
                # t = '\t'.join(["%.4f" % x for x in t])
                other_finals[(metal_name, other_metal, str(type(model)).split('.')[-1][:-2])] = t[2]
                t = "%.4f" % t[2]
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
            # t = '\t'.join(["%.4f" % x for x in t])
            t = "%.4f" % t[2]
            print('+final all' + ': ', metal_name, t, str(type(model)).split('.')[-1][:-2])

    ####
    # plot the results
    plot_data = {}
    # reproduction comparison
    # categories = ['Zn-MLP', 'Zn-SVR', 'Cd-SVR', 'Cr-MLP', 'Cr-SVR', 'Ni-SVR']
    # var1 = [0.6916, 0.7170, 0.6418, 0.6806, 0.7426, 0.6633]
    # var2 = [0.7407, 0.7256, 0.7388, 0.7933, 0.7798, 0.7309]
    # new data
    categories = ['Zn-MLP', 'Zn-SVR', 'Pb-MLP', 'Pb-SVR', 'Cd-MLP', 'Cd-SVR', 'Cr-MLP', 'Cr-SVR']
    var1 = [0.7751, 0.7368, 0.7219, 0.6966, 0.6604, 0.7092, 0.7661, 0.7298]
    var2 = [0.7912, 0.7301, 0.7999, 0.7327, 0.7614, 0.7491, 0.8513, 0.7639]

    labels = ['w/ reproduction', 'w/o reproduction']
    title = 'Effect of Reproduction Factors'
    plot_data['reproduction'] = (var1, var2, labels, title)

    # final cond comparison
    # categories = ['Zn-MLP', 'Zn-SVR', 'Cd-SVR', 'Cr-MLP', 'Cr-SVR', 'Ni-MLP', 'Ni-SVR']
    # var1 = [0.6069, 0.5078, 0.4913, 0.5727, 0.5000, 0.7726, 0.7456]
    # var2 = [0.7407, 0.7256, 0.7388, 0.7933, 0.7798, 0.6024, 0.7309]
    # new data
    categories = ['Zn-MLP', 'Zn-SVR', 'Pb-MLP', 'Pb-SVR', 'Cd-MLP', 'Cd-SVR', 'Cr-MLP', 'Cr-SVR']
    var1 = [0.4589, 0.5697, 0.3404, 0.5190, 0.2947, 0.5151, 0.3057, 0.6069]
    var2 = [0.7912, 0.7301, 0.7999, 0.7327, 0.7614, 0.7491, 0.8513, 0.7639]
    labels = ['w/ final conditions', 'w/o final conditions']
    title = 'Effect of Final Conditions'
    plot_data['final'] = (var1, var2, labels, title)



    # make the plot
    # Set up the bar positions
    # select the key
    key = 'reproduction' # or 'final'
    var1, var2, labels, title = plot_data[key]
    var1_ = [int(100 * x) / 100 for x in var1]
    var2_ = [int(100 * x) / 100 for x in var2]
    x = np.arange(len(categories))  # Label locations
    width = 0.35  # Width of bars
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, var1_, width, label=labels[0], color='skyblue')
    bars2 = ax.bar(x + width/2, var2_, width, label=labels[1], color='lightcoral')
    # Customize the plot
    ax.set_xlabel('Element-Model')
    ax.set_ylabel('$R^2$', rotation=0, loc='top', labelpad=-20)
    # ax.set_title(title)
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
    # print table
    # d = other_inits
    d = other_finals
    model_names = ['MLPRegressor', 'SVR']
    print(' ' * 6 + ',', end='')
    for m2 in metal_names:
        print(m2, end=',')
    print('\n', end='')
    for m1, mn in product(metal_names, model_names):
        print(f'{m1}-{mn[:3]},', end='')
        for m2 in metal_names:
            k = (m1, m2, mn)
            if k in d:
                v = d[k]
                print("%.4f" % v, end=', ')
            else:
                print('-' * 6, end=', ')
        print('\n', end='')








