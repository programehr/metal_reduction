import pandas as pd
from matplotlib import pyplot as plt

from metals import metal_names
from modeling import filter_rs_df

colors = plt.get_cmap("tab20").colors

df = pd.read_excel('data/joined.xlsx')
df1 = filter_rs_df(df, species=1)
df2 = filter_rs_df(df, species=2)

# correlation plot
# Source - https://stackoverflow.com/a/29432741
# Posted by jrjc, modified by community. See post 'Timeline' for change history
# Retrieved 2026-02-11, License - CC BY-SA 4.0

cols = ['manure', 'ph', 'n_worms', 'stage', 'acidity0', 'cond0', 'acidity', 'cond', 'As m0', 'As m_t', 'Zn m0', 'Zn m_t',
       'Pb m0', 'Pb m_t', 'Cd m0', 'Cd m_t',
       'Cr m0', 'Cr m_t', 'Ni m0', 'Ni m_t',]
element_names = [m for m in metal_names if m!='C']
cols = ['manure', 'ph', 'n_worms', 'stage', 'acidity0', 'cond0', 'acidity', 'cond']+\
    [f'{met} m0' for met in element_names] +\
    [f'{met} m_t' for met in element_names]

nice_names = []
for col in cols:
    if col.endswith('m0'):
        nice_names.append(col[:-3] + ' init')
    elif col.endswith('m_t'):
        nice_names.append(col[:-4] + ' final')
    elif col == 'acidity0':
        nice_names.append('initial pH')
    elif col == 'acidity':
        nice_names.append('final pH')
    elif col == 'cond0':
        nice_names.append('initial EC')
    elif col == 'cond':
        nice_names.append('final EC')
    elif col == 'ph':
        nice_names.append('pH modified')
    else:
        nice_names.append(col)
##
f = plt.figure(figsize=(19, 15))
ax = plt.matshow(abs(df2[cols].corr()), fignum=f.number) # set to df1 or df2
ax = plt.gca()
box = ax.get_position()
ax.set_position([box.x0, box.y0 - 0.08, box.width, box.height])
# plt.xticks(range(len(cols)), nice_names, fontsize=14, rotation=90, ha='right')
# plt.yticks(range(len(cols)), nice_names, fontsize=14)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(nice_names, fontsize=13, rotation=90, ha='center')
ax.set_yticks(range(len(cols)))
ax.set_yticklabels(nice_names, fontsize=13)

cb = plt.colorbar()
cb.ax.tick_params(labelsize=14)
ax.minorticks_off()
# box = ax.get_position()
ax.set_position([.38, 0, .35, .77])


# The following code is used to divide the records into groups for better analysis
def row_to_key(row):
    ph = row['ph']
    manure = row['manure']
    nw = row['n_worms']
    stage = row['stage']
    key = (ph, manure, nw, stage)
    return key

keys = {}
ix = 0
for idx, row in df1.iterrows():
    key = row_to_key(row)
    if not key in keys:
        keys[key] = ix
        ix += 1

colors_list = (
    list(plt.get_cmap("tab20").colors) +
    list(plt.get_cmap("tab20b").colors) +
    list(plt.get_cmap("tab20c").colors)
)

colors = df1.apply(lambda r: colors_list[keys[row_to_key(r)]], axis=1)

########
def ply(df, met):
    # used to visualize the effect of n_worms
    d = {}
    for i, row in df.iterrows():
        key = row[['manure', 'ph', 'species', 'stage', 'repeat']]
        key = tuple(key)
        if not key in d:
            d[key] = [None, None]
        stage = row['n_worms']
        d[key][stage//15-1] = row[f'{met} dif']
    dv = d.values()
    dv = list(dv)
    dv = npa(dv)
    return dv

# plt.scatter(dv[:, 0], dv[:, 1])
########
