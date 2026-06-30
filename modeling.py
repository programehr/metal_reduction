import numbers
from itertools import product

import numpy as np
from numpy import array as npa
from sklearn import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.tree import DecisionTreeRegressor

from utils import rem_nans, rem_nans_df, MRE, log_transform, exp_transform, MSE
import pandas as pd

from regressors import get_models_gen

RAND_STATES = (42, 20, 17, 60, 99)
# RAND_STATES = [13183, 8346, 30958, 1588, 20969, 21717, 22827, 31253, 21210, 22571]

def filter_rs(arr, repeat=None, species=None, ex_repeat=None, ex_species=None):
    assert repeat is None or ex_repeat is None
    assert species is None or ex_species is None
    out = arr.copy()
    if repeat:
        if isinstance(repeat, numbers.Number):
            repeat = [repeat]
        out = out[np.isin(out[:, 2], repeat)]
    if ex_repeat:
        if isinstance(ex_repeat, numbers.Number):
            ex_repeat = [ex_repeat]
        out = out[~np.isin(out[:, 2], ex_repeat)]
    if species:
        if isinstance(species, numbers.Number):
            species = [species]
        out = out[np.isin(out[:, 0], species)]
    if ex_species:
        if isinstance(ex_species, numbers.Number):
            ex_species = [ex_species]
        out = out[~np.isin(out[:, 0], ex_species)]
    return out


def get_train_test(dfa, repeat, species, in_col_names, out_col_names, n2x, test_size=.2):
    filtered = filter_rs(dfa, repeat=repeat, species=species)
    in_cols = [n2x[c] for c in in_col_names]
    out_cols = [n2x[c] for c in out_col_names]

    filtered = rem_nans(filtered, in_cols + out_cols)

    X = filtered[:, in_cols]
    y = filtered[:, out_cols]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    return X_train, X_test, y_train, y_test

def run_model(arr, model, cols, input_cols, output_cols, n2x, repeat, species):
    in_col_names = [cols[x] for x in input_cols]
    out_col_names = [cols[x] for x in output_cols]
    X_train, X_test, y_train, y_test = get_train_test(arr, repeat, species, in_col_names, out_col_names, n2x)

    scaler = StandardScaler()
    input_pipeline = make_pipeline(scaler, model)
    full_model = TransformedTargetRegressor(
        regressor=input_pipeline,
        transformer=StandardScaler()
    )
    full_model.fit(X_train, y_train)

    train_score = full_model.score(X_train, y_train)
    test_score = full_model.score(X_test, y_test)

    ds = filter_rs(arr, ex_repeat=repeat, species=species)
    ds = rem_nans(ds, input_cols + output_cols)
    x = ds[:, input_cols]
    y = ds[:, output_cols]
    rest_score = full_model.score(x, y)
    return train_score, test_score, rest_score


def filter_rs_df(df, repeat=None, species=None, ex_repeat=None, ex_species=None,
                 repeat_col=None, species_col='species'):
    """
    Filter DataFrame by repeat and species values using column names.

    Parameters:
    - df: Input DataFrame
    - repeat: Include specific repeat values (None to ignore)
    - species: Include specific species values (None to ignore)
    - ex_repeat: Exclude specific repeat values (None to ignore)
    - ex_species: Exclude specific species values (None to ignore)
    - repeat_col: Name of the repeat column (default None (try to find automatically))
    - species_col: Name of the species column (default 'species')

    Returns:
    - Filtered DataFrame
    """
    assert repeat is None or ex_repeat is None
    assert species is None or ex_species is None

    if not repeat_col:
        repeat_col = [col for col in df.columns if col.lower() in ['repeat', 'repete']][0]

    out = df.copy()

    if repeat is not None:
        if isinstance(repeat, numbers.Number):
            repeat = [repeat]
        out = out[out[repeat_col].isin(repeat)]

    if ex_repeat is not None:
        if isinstance(ex_repeat, numbers.Number):
            ex_repeat = [ex_repeat]
        out = out[~out[repeat_col].isin(ex_repeat)]

    if species is not None:
        if isinstance(species, numbers.Number):
            species = [species]
        out = out[out[species_col].isin(species)]

    if ex_species is not None:
        if isinstance(ex_species, numbers.Number):
            ex_species = [ex_species]
        out = out[~out[species_col].isin(ex_species)]

    return out


def get_train_test_df(df, repeat, species, in_col_names, out_col_name, test_size=.2, random_state=42):
    filtered = filter_rs_df(df, repeat=repeat, species=species)

    filtered = rem_nans_df(filtered, in_col_names + [out_col_name])

    X = filtered[in_col_names]
    y = filtered[out_col_name]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test

def run_model_df(df, model, in_col_names, out_col_name, repeat, species, target_log=False, random_state=42):
    X_train, X_test, y_train, y_test = get_train_test_df(df, repeat, species, in_col_names, out_col_name,
                                                         random_state=random_state)

    model_copy = clone(model)
    scaler = StandardScaler()
    input_pipeline = make_pipeline(scaler, model_copy)
    if target_log:
        target_pipe = make_pipeline(
                    FunctionTransformer(log_transform, inverse_func=exp_transform),
                            StandardScaler())
    else:
        target_pipe = StandardScaler()
    full_model = TransformedTargetRegressor(
        regressor=input_pipeline,
        transformer=target_pipe
    )
    full_model.fit(X_train, y_train)

    train_score = full_model.score(X_train, y_train)
    test_score = full_model.score(X_test, y_test)
    train_mre = MRE(full_model, X_train, y_train)
    test_mre = MRE(full_model, X_test, y_test)
    train_mse = MSE(full_model, X_train, y_train)
    test_mse = MSE(full_model, X_test, y_test)

    ds = filter_rs_df(df, ex_repeat=repeat, species=species)
    ds = rem_nans_df(ds, in_col_names + [out_col_name])
    if ds.shape[0] > 0 and repeat is not None:
        x = ds[in_col_names]
        y = ds[out_col_name]
        rest_score = full_model.score(x, y)
        rest_mre = MRE(full_model, x, y)
        rest_mse = MSE(full_model, x, y)
    else:
        # either `repeat` contains all values (or is None) or there are many nans.
        rest_score, rest_mre, rest_mse = None, None, None
    return (train_score, test_score, rest_score, train_mre, test_mre, rest_mre,
            train_mse, test_mse, rest_mse)


def run_model_df_repeat(df, model, incolnames, outcolname, repeat, species, target_log=False,
                        rand_states=None):
    if rand_states is None:
        rand_states = RAND_STATES
    model_copy = clone(model)
    all_metrics = []
    for j, rand_state in enumerate(rand_states):
        metrics = run_model_df(df, model_copy, incolnames, outcolname, repeat=repeat, species=species,
                                    target_log=target_log,
                                   random_state=rand_state)
        all_metrics.append(metrics)
    all_metrics = npa(all_metrics)
    return all_metrics


def run_model_kf(main_df, model, in_col_names, out_col_name, repeat, species, target_log=False, random_state=42):
    # similar to `run_model_df` but use k fold
    df = filter_rs_df(main_df, repeat=repeat, species=species)
    df = rem_nans_df(df, in_col_names + [out_col_name])

    rest_ds = filter_rs_df(main_df, ex_repeat=repeat, species=species)
    rest_ds = rem_nans_df(rest_ds, in_col_names + [out_col_name])

    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    kfspl = kf.split(df)
    all_metrics = []
    for train_index, test_index in kfspl:
        train_x = df.iloc[train_index][in_col_names]
        train_y = df.iloc[train_index][out_col_name]
        test_x = df.iloc[test_index][in_col_names]
        test_y = df.iloc[test_index][out_col_name]

        scaler = StandardScaler()
        model_copy = clone(model)
        input_pipeline = make_pipeline(scaler, model_copy)
        if target_log:
            target_pipe = make_pipeline(
                FunctionTransformer(log_transform, inverse_func=exp_transform),
                StandardScaler())
        else:
            target_pipe = StandardScaler()
        full_model = TransformedTargetRegressor(
            regressor=input_pipeline,
            transformer=target_pipe
        )
        full_model.fit(train_x, train_y)

        train_score = full_model.score(train_x, train_y)
        test_score = full_model.score(test_x, test_y)
        train_mre = MRE(full_model, train_x, train_y)
        test_mre = MRE(full_model, test_x, test_y)
        train_mse = MSE(full_model, train_x, train_y)
        test_mse = MSE(full_model, test_x, test_y)

        if rest_ds.shape[0] > 0 and repeat is not None:
            x = rest_ds[in_col_names]
            y = rest_ds[out_col_name]
            rest_score = full_model.score(x, y)
            rest_mre = MRE(full_model, x, y)
        else:
            # either `repeat` contains all values (or is None) or there are many nans.
            rest_score, rest_mre, rest_mse = np.nan, np.nan, np.nan
        metrics = [train_score, test_score, rest_score, train_mre, test_mre, rest_mre,
                   train_mse, test_mse, rest_mse]

        all_metrics.append(metrics)
    all_metrics = npa(all_metrics)
    return all_metrics


def run_model_kf_repeat(df, model, incolnames, outcolname, repeat, species, target_log=False,
                        rand_states=None):
    if rand_states is None:
        rand_states = RAND_STATES
    model_copy = clone(model)
    all_metrics = []
    for j, rand_state in enumerate(rand_states):
        metrics = run_model_kf(df, model_copy, incolnames, outcolname, repeat=repeat, species=species,
                                    target_log=target_log,
                                   random_state=rand_state)
        all_metrics.append(metrics)
    all_metrics = npa(all_metrics)
    return all_metrics


if __name__ == '__main__':
    p = r"data/augmented.xlsx"
    df = pd.read_excel(p, header=0)
    cols = df.columns.to_list()

    df = rem_nans_df(df)  # todo use other methods of handling nans

    features = [
        (['week', 'manure', 'ph'], 'hatch_cum'),
        (['week', 'manure', 'ph'], 'cocoon'),
    ]
    sps = [1, 2]

    for i, (m, feats, sp) in enumerate(product(get_models_gen(), features, sps)):
        if i != 104:
            continue
        hparams, mdl = m
        in_names, out_name = feats
        rpt = 1

        result = run_model_df(df, mdl, in_names, out_name, rpt, sp)
        print(i + 1, hparams, mdl, feats, sp, 'result: ', result)
