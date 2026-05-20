import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_spectral_signature(data, x, y, save_path):
    """
    Plots the spectral signature of a specific pixel and saves it.
    """
    signature = data[x, y, :]
    plt.figure(figsize=(8, 4))
    plt.plot(signature, color='blue', linewidth=2)
    plt.title(f'Spectral Signature at Pixel ({x}, {y})')
    plt.xlabel('Band Number')
    plt.ylabel('Reflectance')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def create_rgb_composite(data, save_path, bands=(29, 19, 9)):
    """
    Creates a false-color RGB composite from 3 bands of the HSI cube.
    Defaults roughly fit AVIRIS.
    """
    r = data[:, :, bands[0]]
    g = data[:, :, bands[1]]
    b = data[:, :, bands[2]]
    
    # Normalize each channel to 0-255
    r = ((r - np.min(r)) / (np.max(r) - np.min(r) + 1e-6) * 255).astype(np.uint8)
    g = ((g - np.min(g)) / (np.max(g) - np.min(g) + 1e-6) * 255).astype(np.uint8)
    b = ((b - np.min(b)) / (np.max(b) - np.min(b) + 1e-6) * 255).astype(np.uint8)
    
    rgb = np.dstack((r, g, b))
    
    plt.figure(figsize=(6, 6))
    plt.imshow(rgb)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def plot_classification_map(map_data, save_path):
    """
    Plots the classification map.
    """
    plt.figure(figsize=(6, 6))
    plt.imshow(map_data, cmap='nipy_spectral')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()
