import numpy as np
from numpy import array as npa
import pyreadstat
import pandas as pd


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


def add_missing_cols(in_df):
    # the file for 15 worms 'file15.sav' did not contain some columns
    df = in_df.copy()
    df['CVR'] = df['V.Cocoon'] / df['Cocoon']
    df['H.C'] = df['hatchlings'] / df['V.Cocoon']
    df['HVR'] = 1 - df['Mortality'] / df['hatchlings']
    return df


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


# # convert np to dataframe
# df2 = pd.DataFrame(dfa2)
# # Save dataframe to Excel
# df2.to_excel('augmented.xlsx', index=False, header=False)

if __name__ == '__main__':
    p1 = r"data/file2.sav"
    df1, meta1 = pyreadstat.read_sav(p1)
    df1['n_worms'] = 30
    df1.drop(columns='filter_$', inplace=True)

    p2 = r"data/file15.sav"
    df2, meta2 = pyreadstat.read_sav(p2)
    df2['n_worms'] = 15

    df2 = add_missing_cols(df2)

    df = pd.concat([df1, df2], ignore_index=True)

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
    key_cols_names = ['species', 'substrate', 'repete', 'n_worms']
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






