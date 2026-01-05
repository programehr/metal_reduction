import pandas as pd
import numpy as np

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
