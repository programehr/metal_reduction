import pandas as pd
from ordered_set import OrderedSet

p = r"data/Heavy metal results.xlsx"
df = pd.read_excel(p, sheet_name='excels', engine='openpyxl')

metal_names = ['As', 'Zn', 'Pb', 'Cd', 'C', 'Cr', 'Ni']
species_names = ['EF', 'AC']

def related_pre(treatment, pre_treatments):
    # find the pre-treatment related to the given treatment
    res = []
    for pre in pre_treatments:
        if treatment.startswith(pre):
            res.append(pre)
    res.sort(key=lambda x:len(x))
    return res[-1]  # return longest prefix

def treatment_to_manure_ph(treatment):
    if treatment.startswith('manure'):
        manure_ratio = 1
    elif 't_manure' in treatment:
        manure_ratio = 0.33
    elif 'ww' in treatment and 'manure' in treatment:
        manure_ratio = 0.5
    else:
        manure_ratio = 0

    ph = int('ph' in treatment)
    return manure_ratio, ph


substrates = OrderedSet()  # list of all substrate names
treatments = OrderedSet()  # list of all treatment names
pre_treatments = {}  # a dictionary that maps pre-treatment names to their record index
types = OrderedSet()  # names of worm species
numbers = OrderedSet()
substrate_indices = {}  # dictionary that maps each substrate to corresponding records
for i in range(df.shape[0]):
    row = df.loc[i]
    species = row['species']
    n_worms = row['n_worms']
    treatment = row['treatment']
    if species != 'pre':
        n_worms = int(n_worms)
        treatments.add(treatment)
        types.add(species)
        species = species_names.index(species) + 1
        numbers.add(n_worms)
        substrate = (treatment, species, n_worms)
        substrates.add(substrate)
        if substrate not in substrate_indices:
            substrate_indices[substrate] = []
        substrate_indices[substrate].append(i)

    else:
        pre_treatments[treatment] = i

out_recs = []
for i in range(df.shape[0]):
    row = df.loc[i]
    species  = row['species']
    n_worms  = row['n_worms']
    treatment = row['treatment']
    if species != 'pre':
        n_worms = int(n_worms)
        manure, ph = treatment_to_manure_ph(treatment)
        species = species_names.index(species) + 1
        substrate = (treatment, species, n_worms)
        stage = int(row['stage'])
        pre = related_pre(treatment, pre_treatments.keys())
        pre_index = pre_treatments[pre]
        E = substrate[2]
        t = stage * 45

        acidity0 = df.loc[pre_index]['acidity']
        cond0  = df.loc[pre_index]['cond']
        acidity = row['acidity']
        cond = row['cond']

        rec = []
        for metal_name in metal_names:
            m_t = row[metal_name]
            m0 = df.loc[pre_index][metal_name]
            avg = (m0 + m_t)/2
            dif = m0 - m_t
            gamma = dif/(avg * E * t)
            rec += (m0, m_t, dif, avg, gamma)
        out_recs.append(substrate + (stage, manure, ph)+ (acidity0, cond0, acidity, cond) + tuple(rec))

col_names = ['treatment', 'species', 'n_worms', 'stage'] + ['manure', 'ph'] + ['acidity0', 'cond0', 'acidity', 'cond']
col_names_per_metal = ['m0', 'm_t', 'dif', 'avg', 'gamma']
for metal_name in metal_names:
    for c in col_names_per_metal:
        name = metal_name + ' ' + c
        col_names.append(name)

out_df = pd.DataFrame(out_recs, columns=col_names)
out_df.to_excel('data/metals_results_details.xlsx', index=False, engine='openpyxl')

# each substrate has two stages
substrate_stage_indices = {}  # this mapping uses substrate+stage as the key
for substrate in substrates:
    for stage in range(1, 3):
        indices = substrate_indices[substrate]
        stege_indices = []
        for index in indices:
            row = df.loc[index]
            if row['stage'] == stage:
                stege_indices.append(index)
        key = substrate + (stage,)
        substrate_stage_indices[key] = stege_indices

out_recs = []
for substrate_stage, indices in substrate_stage_indices.items():
    recs = df.loc[indices]
    substrate = substrate_stage[:3]
    stage = substrate_stage[3]
    treatment = substrate[0]

    manure, ph = treatment_to_manure_ph(treatment)

    pre = related_pre(treatment, pre_treatments.keys())
    pre_index = pre_treatments[pre]
    E = substrate[2]
    t = stage * 45

    acidity0 = df.loc[pre_index]['acidity']
    cond0  = df.loc[pre_index]['cond']
    acidity = recs['acidity'].mean()
    cond = recs['cond'].mean()

    rec = []
    for metal_name in metal_names:
        m_t = recs[metal_name].mean()
        m0 = df.loc[pre_index][metal_name].mean()  # avg among repeats
        avg = (m0 + m_t)/2
        dif = m0 - m_t
        gamma = dif/(avg * E * t)
        rec += (m0, m_t, dif, avg, gamma)
    out_recs.append(substrate_stage + (manure, ph)+ (acidity0, cond0, acidity, cond) +  tuple(rec))

col_names = ['treatment', 'species', 'n_worms', 'stage'] + ['manure', 'ph'] + ['acidity0', 'cond0', 'acidity', 'cond']
col_names_per_metal = ['m0', 'm_t', 'dif', 'avg', 'gamma']
for metal_name in metal_names:
    for c in col_names_per_metal:
        name = metal_name + ' ' + c
        col_names.append(name)

out_df = pd.DataFrame(out_recs, columns=col_names)
out_df.to_excel('data/metals_results.xlsx', index=False, engine='openpyxl')







