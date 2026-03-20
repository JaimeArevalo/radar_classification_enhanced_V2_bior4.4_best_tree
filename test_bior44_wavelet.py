#!/usr/bin/env python3
"""
Test script to verify bior4.4 wavelet functionality
"""

import numpy as np
import pywt
import matplotlib.pyplot as plt

def test_bior44_wavelet():
    """Test bior4.4 wavelet decomposition and reconstruction"""
    
    print("Testing bior4.4 wavelet functionality...")
    
    # Generate a test signal (similar to radar signal)
    t = np.linspace(0, 1, 1024)
    test_signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t) + 0.1 * np.random.randn(1024)
    
    print(f"Test signal shape: {test_signal.shape}")
    print(f"Signal length: {len(test_signal)}")
    
    # Normalize signal (same as in data_loader)
    test_signal = (test_signal - np.mean(test_signal)) / (np.std(test_signal) + 1e-8)
    
    # Apply bior4.4 wavelet transform (level 3)
    coeffs = pywt.wavedec(test_signal, 'bior4.4', level=3)
    
    print(f"\nWavelet decomposition results:")
    print(f"Number of decomposition levels: {len(coeffs)}")
    
    # Count coefficients at each level
    total_coeffs = 0
    for i, coeff in enumerate(coeffs):
        coeff_count = len(coeff)
        total_coeffs += coeff_count
        print(f"Level {i}: {coeff_count} coefficients")
    
    print(f"Total coefficients: {total_coeffs}")
    
    # Flatten all coefficients (same as in data_loader)
    wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
    print(f"Flattened feature vector shape: {wavelet_feats.shape}")
    
    # Test reconstruction
    reconstructed = pywt.waverec(coeffs, 'bior4.4')
    reconstruction_error = np.mean((test_signal - reconstructed) ** 2)
    print(f"Reconstruction MSE: {reconstruction_error:.2e}")
    
    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Original signal
    axes[0, 0].plot(test_signal)
    axes[0, 0].set_title('Original Signal')
    axes[0, 0].set_xlabel('Sample')
    axes[0, 0].set_ylabel('Amplitude')
    
    # Reconstructed signal
    axes[0, 1].plot(reconstructed)
    axes[0, 1].set_title('Reconstructed Signal')
    axes[0, 1].set_xlabel('Sample')
    axes[0, 1].set_ylabel('Amplitude')
    
    # Wavelet coefficients (first level detail)
    if len(coeffs) > 1:
        axes[1, 0].plot(coeffs[1])
        axes[1, 0].set_title('Level 1 Detail Coefficients')
        axes[1, 0].set_xlabel('Coefficient Index')
        axes[1, 0].set_ylabel('Value')
    
    # Approximation coefficients (last level)
    axes[1, 1].plot(coeffs[-1])
    axes[1, 1].set_title('Approximation Coefficients (Level 3)')
    axes[1, 1].set_xlabel('Coefficient Index')
    axes[1, 1].set_ylabel('Value')
    
    plt.tight_layout()
    plt.savefig('bior44_wavelet_test.png', dpi=300, bbox_inches='tight')
    print(f"Test plot saved as 'bior44_wavelet_test.png'")
    
    return wavelet_feats.shape[0]

def compare_wavelets():
    """Compare bior4.4 with db6 wavelet"""
    
    print("\n" + "="*50)
    print("Comparing bior4.4 with db6 wavelet")
    print("="*50)
    
    # Generate test signal
    t = np.linspace(0, 1, 1024)
    test_signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t) + 0.1 * np.random.randn(1024)
    test_signal = (test_signal - np.mean(test_signal)) / (np.std(test_signal) + 1e-8)
    
    # Test both wavelets
    wavelets = ['bior4.4', 'db6']
    
    for wavelet in wavelets:
        print(f"\nTesting {wavelet}:")
        coeffs = pywt.wavedec(test_signal, wavelet, level=3)
        wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
        print(f"  Feature vector shape: {wavelet_feats.shape}")
        print(f"  Total coefficients: {len(wavelet_feats)}")
        
        # Test reconstruction
        reconstructed = pywt.waverec(coeffs, wavelet)
        reconstruction_error = np.mean((test_signal - reconstructed) ** 2)
        print(f"  Reconstruction MSE: {reconstruction_error:.2e}")

if __name__ == "__main__":
    # Test bior4.4 wavelet
    feature_dim = test_bior44_wavelet()
    
    # Compare with db6
    compare_wavelets()
    
    print(f"\n{'='*50}")
    print("SUMMARY:")
    print(f"bior4.4 wavelet produces {feature_dim} features")
    print("The wavelet change from db6 to bior4.4 is complete!")
    print(f"{'='*50}") 