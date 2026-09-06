Code and data for the paper "Machine Learning-Based Prediction of Heavy Metal Bioaccumulation in Two Earthworm Species"
<!-- todo edit paper title -->

The data is located in the [data](data) folder.
The most important and comprehensive file is [joined.xlsx](data/joined.xlsx)

The [preproc.py](preproc.py) and [metals.py](metals.py) modules mostly contain preprocessing code used to modify existing features or create new ones.
They have already been run and have modified the data, so you most likely will not need to run them again.

The [experiments.py](experiments.py) module runs the main experiments and plots the results.

[feature_selection.py](feature_selection.py) runs additional experiments with different types of features.

[plot.py](plot.py) is used to plot feature correlation maps.

<!-- todo add citation info -->

