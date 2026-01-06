import numpy as np
from numpy import array as npa
import pyreadstat
import pandas as pd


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

# 1. Ss = Sewage sludge
# 2. Ss.Cm = Sewage sludge + Cow manure
# 3. Ss.1/3Cm = Sewage sludge + 1/3 Cow manure
# 4. Ss.pH = Sewage sludge + pH
# 5. Ss.Cm.pH = Sewage sludge + Cow manure + pH
# 6. 1/3Ss.Cm.pH = 1/3 Sewage sludge + Cow manure + pH
# 7. C = Control

# 0 Species
# 1 Substrate
# 2 Repete
# 3 Week
# 4 Cocoon
# 5 V.Cocoon
# 6 CVR
# 7 hatchlings
# 8 H.C
# 9 Mortality
# 10 HVR
# 11 filter_$

# 12 manure
# 13 ph

# 14 cocoon_cum
# 15 vcocoon_cum
# 16 hatch_cum
# 17 mortal_cum

# 18 cum_cvr,
# 19 cum_hc,
# 20 cum_hvr,

# CVR = V.Cocoon / Cocoon
# H.C = hatchlings / V.Cocoon
# HVR = 1- Mortality / hatchlings

_ctm = [0, .5, .33, 0, .5, 0.67, 1]
_ph = [False, False, False, True, True, True, False]
def code_to_manure(code):
    return _ctm[code - 1]


def code_to_ph(code):
    return _ph[code - 1]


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


def add_cum_col(arr, key_cols, base_col, val_col):
    """
    Add a column of accumulative values.

    Parameters
    ----------
    arr : np.array
        `n` x `m`
    key_cols : iterable
        list of column indices to be used for grouping rows.
    base_col : int
        index of the column that serves as an index
    val_col : int
        index of column to compute accumulated values based on
    Returns
    -------
    np.array
        (`n`+1) x `m`
    """
    n, m = arr.shape
    new_col = np.zeros((n, 1))
    # sort arr based on base_col ascendingly
    # keep reverse indices in rev_args to revert order at the end
    args = arr[:, base_col].argsort()
    rev_args = np.zeros_like(args)
    for i, j in enumerate(args):
        rev_args[j] = i
    arr = arr[args, :]
    # keep row indices belonging to each key
    d = {}
    for i in range(n):
        key = tuple(arr[i, key_cols])
        if key not in d:
            d[key] = []
        d[key].append(i)

    for i, (key, indices) in enumerate(d.items()):
        indices = npa(indices)
        # compute cumulative sum for the chunk
        t = compute_cum_chunk(arr[indices, :], val_col)
        new_col[indices] = t

    arr = np.hstack((arr, new_col))
    # revert the effect of sorting
    arr = arr[rev_args, :]
    return arr


def compute_cum_chunk(arr, val_col):
    """
    Compute a column of accumulated values from `val_col`.

    Parameters
    ----------
    arr : np.array
        2d array of shape `n` x `m`
        it must be sorted based on your desired key
    val_col : int
        index of column with values in consideration

    Returns
    -------
    np.array of shape `n` x 1
    """
    n, m = arr.shape
    new_col = np.zeros((n, 1))
    new_col[0] = arr[0, val_col]
    for i, x in enumerate(arr):
        if i==0:
            continue
        new_col[i] = new_col[i-1] + arr[i, val_col]
    return new_col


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

# # convert np to dataframe
# df2 = pd.DataFrame(dfa2)
# # Save dataframe to Excel
# df2.to_excel('augmented.xlsx', index=False, header=False)

if __name__ == '__main__':
    p = r"data/file2.sav"
    df, meta = pyreadstat.read_sav(p)
    df.columns = [c.lower() for c in df.columns]
    cols = df.columns.to_list()
    cols += ['manure', 'ph',
             'vhatch',
             'vhatch_cum',
            'cocoon_cum',
            'vcocoon_cum',
            'hatch_cum',
            'mortal_cum',
             'cum_cvr',
             'cum_hc',
             'cum_hvr',
             ]
    n2x = {k: i for i, k in enumerate(cols)}  # map column names to indices
    dfa = df.to_numpy()
    # add manure column
    t = [code_to_manure(int(x)) for x in dfa[:, 1]]
    t = np.array(t)
    t = t[:, None]
    dfa = np.concat((dfa, t), 1)
    # add ph column
    ph = [code_to_ph(int(x)) for x in dfa[:, 1]]
    ph = np.array(ph)
    ph = ph[:, None]
    dfa = np.concat((dfa, ph), 1)

    vhatch = dfa[:, n2x['hatchlings']] - dfa[:, n2x['mortality']]
    vhatch = vhatch[:, None]
    dfa = np.concat((dfa, vhatch), 1)

    # add cumulative columns
    key_cols_names = ['species', 'substrate', 'repete']
    cols_for_cum_names = ['vhatch', 'cocoon', 'v.cocoon', 'hatchlings', 'mortality']
    key_cols = [n2x[x] for x in key_cols_names]
    cols_for_cum = [n2x[x] for x in cols_for_cum_names]

    for col in cols_for_cum:
        dfa = add_cum_col(dfa, key_cols, base_col=3, val_col=col)

    # add ratio columns for cumulative columns
    t1 = dfa[:, n2x['vcocoon_cum']] / dfa[:, n2x['cocoon_cum']]
    t2 = dfa[:, n2x['hatch_cum']] / dfa[:, n2x['vcocoon_cum']]
    t3 = 1 - dfa[:, n2x['mortal_cum']] / dfa[:, n2x['hatch_cum']]
    t1 = t1[:, None]
    t2 = t2[:, None]
    t3 = t3[:, None]

    dfa = np.hstack((dfa, t1, t2, t3))

    df2 = pd.DataFrame(dfa)
    df2.to_excel('data/augmented.xlsx', index=False, header=cols)






