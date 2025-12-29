import numpy as np

# Get lower-triangular indices (excluding diagonal)
lti = np.tril_indices_from(corra, k=-1)
ltvals = corra[lti]

# Sort values from highest to lowest and get sorted indices
sorted_order = np.argsort(ltvals)[::-1]
sorted_values = ltvals[sorted_order]

# Map back to matrix indices
sorted_indices = tuple(idx[sorted_order] for idx in lti)
sorted_indices = list(zip(*sorted_indices))
print("Sorted values:", sorted_values)
print("Sorted indices:", list(zip(*sorted_indices)))

for i in range(10):
    j, k = sorted_indices[i]
    print(f'{cols[j]}, {cols[k]}')

def find_highest_corr(col_name):
    col_ix = cols.index(col_name)
    this_corr = corra[col_ix, :]
    args = np.argsort(this_corr)
    args = args[::-1]
    scols = [cols[arg] for arg in args[1:]]
    return scols


















