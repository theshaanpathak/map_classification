import numpy as np
import cv2

def convert_rgb_to_pseudo_hsi(rgb_image, target_bands=100):
    """
    Converts an RGB image to a pseudo-hyperspectral cube.
    This is an artificial simulation for educational purposes.
    It uses linear combinations of RGB channels with slight noise and phase shifts 
    to simulate a continuous spectrum.
    """
    h, w, c = rgb_image.shape
    if c != 3:
        raise ValueError("Input image must be an RGB image with 3 channels.")
    
    # Normalize RGB to [0, 1]
    rgb_normalized = rgb_image.astype(np.float32) / 255.0
    
    hsi_cube = np.zeros((h, w, target_bands), dtype=np.float32)
    
    # Simple simulated spectral response curves for R, G, B
    # Let's assume bands are linearly spaced between 400nm to 700nm
    wavelengths = np.linspace(400, 700, target_bands)
    
    # Mean wavelengths for B, G, R
    mean_w = [450, 550, 650]
    
    for i, w_len in enumerate(wavelengths):
        # Calculate weight of each RGB channel based on gaussian distance to mean wavelength
        b_weight = np.exp(-0.5 * ((w_len - mean_w[0]) / 30)**2)
        g_weight = np.exp(-0.5 * ((w_len - mean_w[1]) / 40)**2)
        r_weight = np.exp(-0.5 * ((w_len - mean_w[2]) / 40)**2)
        
        # Normalize weights
        total = b_weight + g_weight + r_weight + 1e-6
        b_w, g_w, r_w = b_weight/total, g_weight/total, r_weight/total
        
        # Linear combination to form the band
        band = (b_w * rgb_normalized[:,:,0] + 
                g_w * rgb_normalized[:,:,1] + 
                r_w * rgb_normalized[:,:,2])
        
        # Add slight spatial-spectral noise to make it realistic
        noise = np.random.normal(0, 0.01, (h, w))
        band = np.clip(band + noise, 0, 1)
        
        hsi_cube[:,:,i] = band
        
    return hsi_cube
