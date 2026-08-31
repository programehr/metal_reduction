from itertools import product

from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

# linreg = LinearRegression()
#
# mlp = \
#     MLPRegressor(loss='squared_error', hidden_layer_sizes=(100,),
#                  activation='relu', solver='adam',
#                  alpha=0.0001, batch_size='auto',
#                  learning_rate='constant', learning_rate_init=0.001, power_t=0.5,
#                  max_iter=1000, shuffle=True,
#                  tol=0.0001, verbose=False,
#                  momentum=0.9, nesterovs_momentum=True, early_stopping=False, validation_fraction=0.0,
#                  beta_1=0.9, beta_2=0.999,
#                  epsilon=1e-08, n_iter_no_change=10, max_fun=15000)
#
# svr = SVR(kernel='rbf', gamma='scale',
#           tol=0.001, C=1, epsilon=.1,
#           shrinking=False, cache_size=200, verbose=False, max_iter=-1)
#
# svr_lin = SVR(kernel='linear', gamma='scale',
#               tol=0.001, C=1, epsilon=.1,
#               shrinking=False, cache_size=200, verbose=False, max_iter=-1)
#
# svr_poly = SVR(kernel='poly', degree=3, gamma='scale',
#                coef0=0.0, tol=0.001, C=1, epsilon=.01,
#                shrinking=False, cache_size=200, verbose=False, max_iter=-1)
#
# svr_sig = SVR(kernel='sigmoid', gamma='scale',
#               coef0=0.0, tol=0.001, C=1, epsilon=.1,
#               shrinking=False, cache_size=200, verbose=False, max_iter=-1)
#
# tree = DecisionTreeRegressor(criterion='squared_error',
#                              max_depth=2, min_samples_split=2, min_samples_leaf=1,
#                              min_weight_fraction_leaf=0.0, max_features=None,
#                              random_state=None, max_leaf_nodes=None,
#                              min_impurity_decrease=0.0, ccp_alpha=0.0, monotonic_cst=None)
#
# model = tree
#
# in_col_names = ['week', 'manure', 'ph']
# # in_col_names = ['ph', 'week']
# out_col_names = ['hatch_cum']
# in_cols = [n2x[c] for c in in_col_names]
# out_cols = [n2x[c] for c in out_col_names]
# repeat = 1
# species = 1
#
# result = run_model(model, in_cols, out_cols, repeat, species)
# print(result)

def concat_generators(*generators):
    for gen in generators:
        yield from gen


def get_mlp(kwargs):
    return MLPRegressor(loss='squared_error',
                 activation='tanh',  # todo note: activation was changed!
                 alpha=0.0001, batch_size='auto',
                 learning_rate='adaptive', learning_rate_init=0.01, power_t=0.5,
                 max_iter=2000, shuffle=True,
                 tol=0.0001, verbose=False,
                 momentum=0.9, nesterovs_momentum=True, early_stopping=False, validation_fraction=0.0,
                 beta_1=0.9, beta_2=0.999,
                 epsilon=1e-08, n_iter_no_change=10, max_fun=15000,
                random_state=42,
                 **kwargs)


def get_svr_lin(kwargs):
    return SVR(kernel='linear', gamma='scale',
                  tol=0.001, shrinking=False, cache_size=200,
                  verbose=False, max_iter=-1,
                  **kwargs)


def get_svr_rbf(kwargs):
    # C, epsilon
    return SVR(kernel='rbf', gamma='scale',
              shrinking=False, cache_size=200, verbose=False, max_iter=-1,
              **kwargs)


def get_svr_poly(kwargs):
    # C, epsilon
    return SVR(kernel='poly', degree=3, gamma='scale',
              coef0=0.0, tol=0.001,
              shrinking=False, cache_size=200, verbose=False, max_iter=-1,
               **kwargs)

def get_svr_sig(kwargs):
    # C, epsilon, coef0
    return SVR(kernel='sigmoid', gamma='scale',
              tol=0.001,
              shrinking=False, cache_size=200, verbose=False, max_iter=-1,
               **kwargs)

def get_tree(kwargs):
    # max_depth, min_samples_split, min_samples_leaf
    return DecisionTreeRegressor(criterion='squared_error',
                                 min_weight_fraction_leaf=0.0, max_features=None,
                                 random_state=42,
                                 min_impurity_decrease=0.0, ccp_alpha=0.0, monotonic_cst=None,
                                 **kwargs)


def get_models(getter, hparams, name=None):
    for vals in product(*hparams.values()):
        kwargs = {k: v for k, v in zip(hparams.keys(), vals)}
        model = getter(kwargs)
        yield kwargs, model, name


def get_lrs(kwargs, name=None):
    yield kwargs, LinearRegression(), name


def get_models_gen():
    svr_hparams = {
        'C': [10 ** x for x in range(-3, 4)],
        'epsilon': [10 ** x for x in range(-3, 4)],
                    }
    svr_lins = get_models(get_svr_lin, svr_hparams, 'svr_lin')
    svr_rbfs = get_models(get_svr_rbf, svr_hparams, 'svr_rbf')
    svr_polies = get_models(get_svr_poly, svr_hparams, 'svr_poly')

    svr_sig_hparams = {
                        'C' : [.1, 1, 10],
                        'epsilon' : [.1, 1],
                        'coef0': [0]
                        }

    svr_sigs = get_models(get_svr_sig, svr_sig_hparams, 'svr_sig')

    mlp_hparams = {
        'hidden_layer_sizes': [(5,), (10,), (25,), (50,), (75,), (100,)],
        'solver': ['adam', 'sgd']
    }
    mlps = get_models(get_mlp, mlp_hparams, 'mlp')

    tree_hparams = {
                    'max_depth': [None],
                     'min_samples_split': [2, 4],
                     'min_samples_leaf':[1],
                        'max_leaf_nodes' : [4, 6, 8, 10, 12, 14, 16, 18]
                    }
    trees = get_models(get_tree, tree_hparams, 'tree')

    lr_hparams = {}
    lrs = get_lrs(lr_hparams, 'lr')
    # lrs = get_models(get_lrs, lr_hparams, 'lr')

    models_gen = concat_generators(svr_lins,
                               svr_rbfs,
                               svr_polies,
                               svr_sigs,
                               mlps,
                               trees,
                               lrs,
                               )
    return models_gen




