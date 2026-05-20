import numpy as np
import scipy.io as sio
import h5py
from sklearn.decomposition import PCA

def load_dataset(filepath):
    """
    Loads a .mat hyperspectral file. Supports older and newer (v7.3) MATLAB formats.
    """
    try:
        mat = sio.loadmat(filepath)
        keys = [k for k in mat.keys() if not k.startswith('__')]
        data = mat[keys[0]]
    except:
        mat = h5py.File(filepath, 'r')
        keys = list(mat.keys())
        data = np.array(mat[keys[0]])
        # HDF5 often transposes data compared to scipy.io
        if len(data.shape) == 3:
            data = np.transpose(data, (2, 1, 0)) # Check typical orientation
    return data

def apply_pca(data, num_components=30):
    """
    Reduces the number of spectral bands using PCA.
    """
    h, w, c = data.shape
    reshaped_data = data.reshape(-1, c)
    pca = PCA(n_components=num_components, whiten=True)
    pca_data = pca.fit_transform(reshaped_data)
    pca_data = pca_data.reshape(h, w, num_components)
    return pca_data, pca

def pad_with_zeros(X, margin=2):
    """
    Pads the hyperspectral cube with zeros to allow patch extraction at edges.
    """
    new_X = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2* margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    new_X[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return new_X

def create_patches(X, y, window_size=5, remove_zero_labels=True):
    """
    Creates spatial-spectral patches from the HSI cube.
    """
    margin = int((window_size - 1) / 2)
    zero_padded_X = pad_with_zeros(X, margin=margin)
    
    patches_data = np.zeros((X.shape[0] * X.shape[1], window_size, window_size, X.shape[2]))
    patches_labels = np.zeros((X.shape[0] * X.shape[1]))
    
    patch_idx = 0
    for r in range(margin, zero_padded_X.shape[0] - margin):
        for c in range(margin, zero_padded_X.shape[1] - margin):
            patch = zero_padded_X[r - margin:r + margin + 1, c - margin:c + margin + 1]   
            patches_data[patch_idx, :, :, :] = patch
            patches_labels[patch_idx] = y[r-margin, c-margin]
            patch_idx = patch_idx + 1
            
    if remove_zero_labels:
        patches_data = patches_data[patches_labels > 0, :, :, :]
        patches_labels = patches_labels[patches_labels > 0]
        patches_labels -= 1 # 0-indexed
        
    return patches_data, patches_labels
