from itertools import combinations

import pandas as pd
import numpy as np
import pyreadstat
from pandas.core.computation.ops import isnumeric


def find_dataframe_differences(df1, df2):
    """
    Comprehensive function to find differences between two DataFrames
    """
    differences = {}

    # Check if shapes are different
    if df1.shape != df2.shape:
        differences['shape_difference'] = {
            'df1_shape': df1.shape,
            'df2_shape': df2.shape
        }

    # Get common columns and indices
    common_cols = df1.columns.intersection(df2.columns)
    common_idx = df1.index.intersection(df2.index)

    # Compare values in common areas
    if len(common_cols) > 0 and len(common_idx) > 0:
        df1_common = df1.loc[common_idx, common_cols]
        df2_common = df2.loc[common_idx, common_cols]

        # Create boolean mask for differences
        diff_mask = df1_common != df2_common
        diff_mask = diff_mask | (df1_common.isna() != df2_common.isna())

        if diff_mask.any().any():
            differences['value_differences'] = df1_common[diff_mask].stack().to_dict()

    # Find columns that exist in one but not the other
    differences['unique_to_df1'] = list(df1.columns.difference(df2.columns))
    differences['unique_to_df2'] = list(df2.columns.difference(df1.columns))

    # Find indices that exist in one but not the other
    differences['index_unique_to_df1'] = list(df1.index.difference(df2.index))
    differences['index_unique_to_df2'] = list(df2.index.difference(df1.index))

    return differences

def detailed_dataframe_comparison(df1, df2):
    """
    More detailed comparison showing actual differences
    """
    # Reset indices if they're not meaningful for comparison
    df1_reset = df1.reset_index(drop=True)
    df2_reset = df2.reset_index(drop=True)

    # Align DataFrames to same shape
    df1_aligned, df2_aligned = df1_reset.align(df2_reset, fill_value=np.nan)

    # Find where values are different
    comparison_df = df1_aligned.compare(df2_aligned) if df1_aligned.shape == df2_aligned.shape else None

    if comparison_df is not None:
        return comparison_df
    else:
        # If shapes don't match, return differences in a different format
        return find_dataframe_differences(df1, df2)


def arrays_equal(arr1, arr2, nans_equal=True):
    """
    Compare two NumPy arrays with configurable NaN equality behavior.

    Parameters:
    - arr1: First array to compare
    - arr2: Second array to compare
    - nans_equal: If True, NaN values are considered equal; if False, NaNs are not equal

    Returns:
    - Boolean indicating whether arrays are equal
    """
    # Check if shapes are different
    if arr1.shape != arr2.shape:
        return False

    if nans_equal:
        # Treat NaN values as equal
        # Create masks for NaN values in both arrays
        nan_mask1 = np.isnan(arr1)
        nan_mask2 = np.isnan(arr2)

        # Check if NaN positions are the same
        if not np.array_equal(nan_mask1, nan_mask2):
            return False

        # Compare non-NaN values
        non_nan_mask = ~nan_mask1  # Same as ~nan_mask2 since positions match
        return np.array_equal(arr1[non_nan_mask], arr2[non_nan_mask])
    else:
        # Treat NaN values as not equal
        return np.array_equal(arr1, arr2)


def compare_sorted_df(df0, t0, sort_cols):
    df = df0.copy()
    t = t0.copy()
    t.sort_values(by=sort_cols, inplace=True)
    df.sort_values(by=sort_cols, inplace=True)
    t.reset_index(inplace=True)
    df.reset_index(inplace=True)
    # todo what if an 'index' column already exists
    t.drop(columns='index', inplace=True)
    df.drop(columns='index', inplace=True)
    num_cols = [col for col in df.columns if isnumeric(df[col])]
    a1 = t[num_cols].to_numpy()
    a2 = df[num_cols].to_numpy()
    return abs(a1-a2).sum()


def save_to_excel(sav_path, excel_path):
    """
    Reads a .sav file and writes its contents to an Excel file.

    Parameters:
    - sav_path (str): Path to the input .sav file.
    - excel_path (str): Path where the output .xlsx file will be saved.
    """
    # Read the .sav file
    df, meta = pyreadstat.read_sav(sav_path)

    # Write to Excel
    df.to_excel(excel_path, index=False)


def compare_excel_files(file1_path, file2_path):
    """
    compares columns of the same names of two Excel files.
    NOTE: columns of different names are not checked.
    """
    df1 = pd.read_excel(file1_path)
    df2 = pd.read_excel(file2_path)

    # Check if all columns with the same name in both dataframes are equal
    common_cols = df1.columns.intersection(df2.columns)
    for col in common_cols:
        if not df1[col].equals(df2[col]):
            return False
    return True

# todo consider inf in addition to nans
def rem_nans_by_col(arr, col_ix):
    n, m = arr.shape
    ix = np.isnan(arr[:, col_ix])
    return arr[~ix, :]


def rem_nans(arr, cols=None):
    if cols is None:
        cols = range(arr.shape[1])
    for c in cols:
        arr = rem_nans_by_col(arr, c)
    return arr


def rem_nans_by_col_df(arr, col_name):
    isna = arr[col_name].isna()
    return arr.loc[~isna]


def rem_nans_df(arr, col_names=None):
    if col_names is None:
        col_names = arr.columns
    for c in col_names:
        arr = rem_nans_by_col_df(arr, c)
    return arr


def MRE(model, x, y):
    # mean relative error
    # todo add epsilon
    return np.mean(np.abs(model.predict(x) - y) / y)


def MSE(model, x, y):
    return np.mean((y - model.predict(x)) ** 2)


def subsets(x):
    for i in range(1, len(x)+1):
        comb = combinations(x, i)
        for x0 in comb:
            yield x0

def log_transform(y):
    return np.log(y)

def exp_transform(z):
    return np.exp(z)


def get_timeseries(df, metal_names=None):
    """
    Converts a set of records to a set of timeseries

    We have several experiments, and each has two stages. Each (experiment, stage) pair
    constitutes one record in the input dataframe.
    This function merges both stages of each experiment into one record.
    Each output record has three set of values: initial, stage 1, and stage 2
    E.g. initial concentration of Pb, etc.
    The initial value is equal between two stages in the input df.
    The stage 1 and stage 2 values are taken from the corresponding stage.

    Parameters
    ----------
    df : dataframe
    metal_names : iterable
        list of metal names

    Returns
    -------
    dataframe
    """
    if metal_names is None:
        t = [col for col in df.columns if col.endswith('m0')
                                            and not col.endswith('log m0')]
        metal_names = [col[:-3] for col in t]
    groups = df.groupby(['species', 'n_worms', 'substrate', 'repeat'])
    new_df = pd.DataFrame()
    for group, frame in groups:
        rec1 = frame[frame['stage']==1]
        rec2 = frame[frame['stage'] == 2]
        if rec1.shape[0] != 1 or rec2.shape[0] != 1:
            continue
        rec1.reset_index(drop=True, inplace=True)
        rec2.reset_index(drop=True, inplace=True)
        new_rec = rec1.copy()
        for metal in metal_names:
            # should be equal to rec2[...]
            new_rec.at[0, f'{metal} m0'] = rec1.at[0, f'{metal} m0']
            if f'{metal} log m0' in rec1.columns:
                new_rec.at[0, f'{metal} log m0'] = rec1.at[0, f'{metal} log m0']

            # read stage 1
            new_rec.at[0, f'{metal} m1'] = rec1.at[0, f'{metal} m_t']
            if f'{metal} log m_t' in rec1.columns:
                new_rec.at[0, f'{metal} log m1'] = rec1.at[0, f'{metal} log m_t']

            # read stage 2
            new_rec.at[0, f'{metal} m2'] = rec2.at[0, f'{metal} m_t']
            if f'{metal} log m_t' in rec2.columns:
                new_rec.at[0, f'{metal} log m2'] = rec2.at[0, f'{metal} log m_t']

        # should be equal to rec2[...]
        new_rec.at[0, f'acidity0'] = rec1.at[0, f'acidity0']
        new_rec.at[0, f'cond0'] = rec1.at[0, f'cond0']
        # read stage 1
        new_rec.at[0, f'acidity1'] = rec1.at[0, f'acidity']
        new_rec.at[0, f'cond1'] = rec1.at[0, f'cond']
        # read stage 2
        new_rec.at[0, f'acidity2'] = rec2.at[0, f'acidity']
        new_rec.at[0, f'cond2'] = rec2.at[0, f'cond']

        new_df = pd.concat([new_df, new_rec], ignore_index=True)

    del new_df['stage']
    return new_df


def none_to_nan(arr):
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] is None:
                arr[i, j] = np.nan
