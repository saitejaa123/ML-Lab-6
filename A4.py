import numpy as np

def bin_feature(values, num_bins=4, strategy="uniform"):
    """
    Convert continuous values into categorical bins.
    
    Parameters:
        values: 1D numpy array of continuous values
        num_bins: number of bins (default 4)
        strategy: 'uniform' for equal width, 'quantile' for equal frequency
    """
    if strategy == "uniform":  # Equal width
        bins = np.linspace(values.min(), values.max(), num_bins+1)
    elif strategy == "quantile":  # Equal frequency
        bins = np.percentile(values, np.linspace(0, 100, num_bins+1))
    else:
        raise ValueError("Unknown strategy. Use 'uniform' or 'quantile'.")
    
    binned = np.digitize(values, bins) - 1
    binned[binned == num_bins] = num_bins-1  # handle right edge
    return binned

# ---------- Example ----------
features = np.load("dl_features.npy")
sample_col = features[:, 0]

# Equal width binning (default)
binned_uniform = bin_feature(sample_col)
print("Equal-width bins (first 20):", binned_uniform[:20])

# Equal frequency binning
binned_quantile = bin_feature(sample_col, num_bins=4, strategy="quantile")
print("Equal-frequency bins (first 20):", binned_quantile[:20])
