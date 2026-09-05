import os
import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
from numpy import array as npa
import pandas as pd
from time import sleep

import winsound

from modeling import filter_rs_df, run_model_kf, run_model_df, run_model_df_repeat
from regressors import *
from utils import MRE, subsets

from metals import metal_names


def none_to_nan(arr):
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] is None:
                arr[i, j] = np.nan


def get_features_inverse(metal_name, metal_names, outcolname='n_worms', use_log=True,
                 include_birth=False, include_other_finals=False, include_final_cond=False,
                 include_other_inits=True):
    # get features for the "inverse" problem (use n_worms or other attributes as target)
    if use_log:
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
    # NB: in this problem, both log must be used for both init and final values
    incolnames += [f'{metal_name}{log_infix}m0'] + [f'{metal_name}{log_infix}m_t']
    if include_other_inits:
        incolnames += [f'{met}{log_infix}m0' for met in metal_names if met != metal_name]
    if include_other_finals:
        incolnames += [f'{met}{log_infix}m_t' for met in metal_names if met != metal_name]
    if include_final_cond:
        incolnames += ['acidity', 'cond']

    if outcolname in incolnames:
        incolnames.remove(outcolname)

    return incolnames, outcolname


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


def eval_models(df, models, path=None,
                input_log=True, target_log=True,
                include_birth=False, include_other_finals=False,
                include_final_cond=False, include_other_inits=False,
                ):
    # some caveats:
    # arguments such as input_log may change the results but are not stored in file
    # sometimes the set of model hyperparams may effectively be equal between two experiments
    # while the dictionary keys are different.
    # this is because of the default values of run_model args

    res = {}
    if path is not None and os.path.exists(path):
        with open(path, 'rb') as f:
            res = pickle.load(f)

    for species in [1, 2]:
        for metal_name in metal_names:
            incolnames, outcolname = get_features(metal_name, metal_names, input_log=input_log, output_log=target_log,
                                                  include_birth=include_birth,
                                                  include_other_finals=include_other_finals,
                                                  include_final_cond=include_final_cond,
                                                  include_other_inits=include_other_inits)

            # res[metal_name] = {}
            for i, (hyp, model, name) in enumerate(models):
                key = (species, metal_name, name) + tuple(hyp.items())
                if key in res:
                    continue
                all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                                  target_log=target_log)
                none_to_nan(all_metrics)
                mean_metrics = all_metrics.mean(0)

                t = mean_metrics[[7, 6, 1, 0]]
                t[0] = np.sqrt(t[0])
                t[1] = np.sqrt(t[1])
                # res[metal_name][tuple(hyp.values())] = t
                res[key] = t
                if mean_metrics[1] > 0.7:
                    tt = '\t'.join(["%.4f" % x for x in t])
                    print(species, metal_name, i, tt, hyp, model)
    if path is not None:
        with open(path, 'wb+') as f:
            pickle.dump(res, f)
    return res

def get_plot(res, species, metal, name, f1, v1, f2):
    # select hyper[f2], result where hyper[f1]==v1
    x = []
    y = []
    for k, v in res.items():
        sp, met, clname = k[:3]
        key = dict(k[3:])
        if (species, metal, name) == (sp, met, clname) and key[f1] == v1:
            x.append(key[f2])
            y.append(v)
    x = np.array(x)
    y = np.array(y)
    return x, y


def prune_subsets(subs):
    subs_out = []
    ix_out = []
    for i, sub in enumerate(subs):
        include = True
        for j, sub2 in enumerate(subs):
            if i != j and set(sub2).issubset(set(sub)):
                include = False
                break
        if include:
            subs_out.append(sub)
            ix_out.append(i)
    return subs_out, ix_out


if __name__ == '__main__':
    df = pd.read_excel('data/joined.xlsx')

    # include_other_finals = True  # whether to include final values of other metals as input features
    include_other_finals = False
    # include_birth = True
    include_birth = False
    # include_other_inits = True
    include_other_inits = False
    input_log = True
    # input_log = False
    target_log = True
    # target_log = False
    include_final_cond = False  # whether to include final acidity and cond as input features
    # include_final_cond = True

    hyp_models = list(get_models_gen())

    res = eval_models(df, hyp_models,
                      input_log=input_log, target_log=target_log, include_birth=include_birth,
                      include_other_finals=include_other_finals, include_final_cond=include_final_cond,
                      include_other_inits=include_other_inits)
    for k, v in res.items():
        if v[2] > .7:
            print(k[0], end=', ')
            print(k[1], end=', ')
            print(k[2], end=', ')
            print(str(k[3:]).replace(',', ';'), end=', ')
            print(v[0], end=', ')
            print(v[1], end=', ')
            print(v[2], end=', ')
            print(v[3])

    # plot results
    save_path = 'figures'
    # SVR
    plt.figure()
    metal_name = 'Pb'
    # name = 'svr_poly'
    name = 'svr_rbf'

    plt.xscale('log')
    plt.xlabel(r"$\epsilon$ (log scale)", fontsize=12)
    plt.ylabel("$R^2$", rotation=0, loc='top', labelpad=-20)

    x, y = get_plot(res, 2, metal_name, name, 'C', 1e-3, 'epsilon')
    plt.plot(x, y[:, 2], '-o', label=r"$C = 10^{-3}$")
    x, y = get_plot(res, 2, metal_name, name, 'C', 1, 'epsilon')
    plt.plot(x, y[:, 2], '-o', label="C = 1")
    x, y = get_plot(res, 2, metal_name, name, 'C', 1000, 'epsilon')
    plt.plot(x, y[:, 2], '-o', label=r"$C = 10^{3}$")
    plt.legend()
    plt.gcf().set_size_inches([5.02, 3.64])
    plt.savefig(os.path.join(save_path, f'{metal_name}-{name}-sp2-new.png'),
                bbox_inches='tight', pad_inches=0.25)
    # SVR, 4 plots together
    fig, axes = plt.subplots(2, 2)
    for i, metal_name in enumerate(['Zn', 'Pb', 'Cr', 'Cd']):
        row = i // 2
        col = i % 2
        ax = axes[row, col]

        # Use the specific axes object
        plt.sca(ax)  # Set current axes
        # name = 'svr_poly'
        name = 'svr_rbf'

        ax.set_xscale('log')
        ax.set_xlabel(r"$\epsilon$ (log scale)", fontsize=12)
        ax.set_ylabel("$R^2$", rotation=0, loc='top', labelpad=-20)

        x, y = get_plot(res, 2, metal_name, name, 'C', 1e-3, 'epsilon')
        ax.plot(x, y[:, 2], '-o', label=r"$C = 10^{-3}$")
        x, y = get_plot(res, 2, metal_name, name, 'C', 1, 'epsilon')
        ax.plot(x, y[:, 2], '-o', label="C = 1")
        x, y = get_plot(res, 2, metal_name, name, 'C', 1000, 'epsilon')
        ax.plot(x, y[:, 2], '-o', label=r"$C = 10^{3}$")
        ax.legend()

        # Add metal name as label at the bottom of each subplot
        ax.text(0.5, -0.19, metal_name, transform=ax.transAxes,
                ha='center', va='top', fontsize=14, fontweight='bold')
    plt.subplots_adjust(hspace=0.3)  # hspace controls vertical space between rows
    plt.savefig(os.path.join(save_path, 'All-svr_rbf_sp2-new.pdf'), bbox_inches='tight', pad_inches=0.25)

    # MLP
    # plt.xscale('log')
    plt.xlabel(r"hidden size")
    plt.ylabel("$R^2$", rotation=0, loc='top', labelpad=-20)
    for metal_name in ['Zn', 'Pb', 'Cd', 'Cr']:
        x, y = get_plot(res, 2, metal_name, 'mlp',
                        'solver', 'adam', 'hidden_layer_sizes')
        plt.xticks(x[:, 0])
        plt.plot(x, y[:, 2], '-o', label=metal_name)
    plt.legend()
    plt.gcf().set_size_inches([5.48, 3.95])
    plt.savefig(os.path.join(save_path, f'MLP-sp2-new.eps'),
                bbox_inches='tight', pad_inches=0.25)

    # plt.legend()
    # tree: good results with max_depth of 10 and None

    plt.figure()
    plt.xlabel(r"max leaves", fontsize=12)
    plt.ylabel("$R^2$", rotation=0, loc='top', labelpad=-20)
    for metal_name in ['Zn', 'Pb', 'Cd', 'Cr']:

        x, y = get_plot(res, 2, metal_name, 'tree',
                        'min_samples_split', 4, 'max_leaf_nodes')
        x1 = [20 if t is None else t for t in x]
        x2 = [r'$\infty$' if t is None else str(t) for t in x]
        plt.xticks(x1, x2)
        plt.plot(x1, y[:, 2], '-o', label=metal_name)
        # plt.plot(x1, y[:, 3], '-o')
    plt.legend()
    plt.gcf().set_size_inches([5.48, 3.95])
    plt.savefig(os.path.join(save_path, f'tree-sp2-new.eps'),
                bbox_inches='tight', pad_inches=0.25)

    # feature selection
    for i, subset in enumerate(subsets(incolnames)):
        if i % 100 == 0:
            print(i)
            sleep(5)
        subset = list(subset)
        model = MLPRegressor(activation='tanh', hidden_layer_sizes=(20,), learning_rate='adaptive',
                             learning_rate_init=0.01,
                             max_iter=2000,
                             validation_fraction=0.0)
        all_metrics = run_model_df_repeat(df, model, subset, outcolname, repeat=None, species=species,
                                          target_log=target_log)
        none_to_nan(all_metrics)
        mean_metrics = all_metrics.mean(0)
        if mean_metrics[1] > 0.7:
            print(i, mean_metrics)

    winsound.Beep(1000, 1000)  # fixme remove

    # read results
    d = {}
    for dir in os.listdir('features/2'):
        metal_name = dir.split('.')[0]
        incolnames, outcolname = get_features(metal_name, metal_names, input_log=input_log, output_log=target_log,
                                              include_birth=include_birth, include_other_finals=include_other_finals,
                                              include_final_cond=include_final_cond,
                                              include_other_inits=include_other_inits)
        subs = subsets(incolnames)
        subs = list(subs)
        with open(f'features/2/{metal_name}.txt') as f:
            lines = f.readlines()
        selected_subs = []
        scores = []
        for line in lines:
            # the following regexp does not read np.float, but we only use first three numbers
            t = re.findall(r'-?\d+\.?\d*', line)[:3]  # subset number and test r2
            ix = int(t[0])
            ss = subs[ix]
            score = float(t[2])
            selected_subs.append(ss)
            scores.append(score)

        pruned_ix = prune_subsets(selected_subs)[1]
        selected_subs = [selected_subs[i] for i in pruned_ix]
        scores  = [scores[i] for i in pruned_ix]

        d[metal_name] = dict(zip(selected_subs, scores))

        with open(f'pruned/2/{metal_name}.txt', 'w+') as f:
            for sub, score in d[metal_name].items():
                f.write(f'{score} {sub}\n')


    #########
    for metal_name in metal_names:
        incolnames, outcolname = get_features(metal_name, metal_names, input_log=input_log, output_log=target_log,
                                              include_birth=include_birth, include_other_finals=include_other_finals,
                                              include_final_cond=include_final_cond, include_other_inits=include_other_inits)

        model = RandomForestRegressor(n_estimators=5)
        # all_metrics = run_model_kf(df, model, incolnames, outcolname, repeat=None, species=species)
        # if all_metrics.mean(0)[1] > .7:
        #     print(metal_name, i, all_metrics.mean(0))

        all_metrics = run_model_df_repeat(df, model, incolnames, outcolname, repeat=None, species=species,
                                          target_log=target_log)
        none_to_nan(all_metrics)
        mean_metrics = all_metrics.mean(0)
        if mean_metrics[1] > 0.7:
            t = mean_metrics[[7, 6, 1, 0]]
            t[0] = np.sqrt(t[0])
            t[1] = np.sqrt(t[1])
            t = '\t'.join(["%.4f" % x for x in t])
            print(metal_name, t)
