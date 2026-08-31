import numpy as np
import pandas as pd

from modeling import filter_rs_df

# find the feature pairs with highest correlation value

df = pd.read_excel('data/joined.xlsx')
df1 = filter_rs_df(df, species=1)
df2 = filter_rs_df(df, species=2)

df11 = df1.copy()  # or df2
df11.drop(columns=['treatment', 'species'], inplace=True)
cols = df11.columns
corr = df11.corr()
abs_corr = abs(corr)
corra = abs_corr.to_numpy()
abs_corra = abs(corra)

# Get lower-triangular indices (excluding diagonal)
lti = np.tril_indices_from(abs_corra, k=-1)
ltvals = abs_corra[lti]

# Sort values from highest to lowest and get sorted indices
sorted_order = np.argsort(ltvals)[::-1]
sorted_values = ltvals[sorted_order]
not_nan = np.logical_not(np.isnan(sorted_values))
sorted_order = sorted_order[not_nan]
sorted_values = sorted_values[not_nan]

# Map back to matrix indices
sorted_indices = tuple(idx[sorted_order] for idx in lti)
sorted_indices = list(zip(*sorted_indices))
print("Sorted values:", sorted_values)
print("Sorted indices:", list(zip(*sorted_indices)))

for i in range(20):
    j, k = sorted_indices[i]
    print(f'{cols[j]}, {cols[k]}, {corra[j, k]}')

def find_highest_corr(col_name):
    col_ix = cols.index(col_name)
    this_corr = corra[col_ix, :]
    args = np.argsort(this_corr)
    args = args[::-1]
    scols = [cols[arg] for arg in args[1:]]
    return scols


















