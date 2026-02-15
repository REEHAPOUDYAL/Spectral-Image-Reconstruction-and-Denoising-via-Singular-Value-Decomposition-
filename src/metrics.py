import numpy as np
from typing import Dict, Optional  
from .decomposition import SVD 

class SpectralMetrics:
    @staticmethod
    def frobenius_norm(A: np.ndarray) -> float:
        return np.linalg.norm(A, 'fro')
    
    @staticmethod
    def relative_error(A: np.ndarray, A_approx: np.ndarray) -> float:
        error = SpectralMetrics.frobenius_norm(A - A_approx)
        norm_A = SpectralMetrics.frobenius_norm(A)
        return error / norm_A if norm_A > 0 else 0.0
    
    @staticmethod
    def psnr(original: np.ndarray, reconstructed: np.ndarray, max_value: float = 255.0) -> float:
        mse = np.mean((original - reconstructed) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * np.log10(max_value) - 10 * np.log10(mse)
    
    @staticmethod
    def condition_number(singular_values: np.ndarray, tol: float = 1e-10) -> float:
        sigma_max = np.max(singular_values)
        sigma_nonzero = singular_values[singular_values > tol]
        if len(sigma_nonzero) == 0:
            return float('inf')
        sigma_min = np.min(sigma_nonzero)
        return sigma_max / sigma_min
    
    @staticmethod
    def spectral_gap(singular_values: np.ndarray, rank: int) -> float:
        if rank >= len(singular_values):
            return 0.0
        return singular_values[rank - 1] - singular_values[rank]
    
    @staticmethod
    def decay_rate(singular_values: np.ndarray) -> float:
        if len(singular_values) < 2:
            return 0.0
        
        sigma_positive = singular_values[singular_values > 1e-15]
        if len(sigma_positive) < 2:
            return 0.0
        
        indices = np.arange(len(sigma_positive))
        log_sigma = np.log(sigma_positive)
        coeffs = np.polyfit(indices, log_sigma, 1)
        decay_rate = -coeffs[0]
        return decay_rate
    
    @staticmethod
    def analyze_matrix_properties(A: np.ndarray, singular_values: np.ndarray) -> Dict:
        tol = 1e-10
        frobenius = SpectralMetrics.frobenius_norm(A)
        spectral_norm = singular_values[0] if len(singular_values) > 0 else 0.0
        rank = np.sum(singular_values > tol)
        cond = SpectralMetrics.condition_number(singular_values, tol)
        decay = SpectralMetrics.decay_rate(singular_values)
        sigma_sq = singular_values ** 2
        energy_first = sigma_sq[0] / np.sum(sigma_sq) if len(sigma_sq) > 0 else 0
        energy_first_10 = np.sum(sigma_sq[:10]) / np.sum(sigma_sq) if len(sigma_sq) > 0 else 0
        
        return {
            'shape': A.shape,
            'rank': int(rank),
            'frobenius_norm': float(frobenius),
            'spectral_norm': float(spectral_norm),
            'condition_number': float(cond),
            'is_well_conditioned': cond < 1e3,
            'is_ill_conditioned': cond > 1e6,
            'decay_rate': float(decay),
            'energy_in_first_mode': float(energy_first),
            'energy_in_first_10_modes': float(energy_first_10),
            'largest_singular_value': float(singular_values[0]) if len(singular_values) > 0 else 0,
            'smallest_nonzero_singular_value': float(singular_values[rank-1]) if rank > 0 else 0
        }
    
    @staticmethod
    def reconstruction_metrics(original: np.ndarray, 
                               reconstructed: np.ndarray,
                               is_image: bool = False) -> Dict:
        abs_error = np.abs(original - reconstructed)
        metrics = {
            'frobenius_error': SpectralMetrics.frobenius_norm(original - reconstructed),
            'relative_error': SpectralMetrics.relative_error(original, reconstructed),
            'max_absolute_error': float(np.max(abs_error)),
            'mean_absolute_error': float(np.mean(abs_error)),
            'median_absolute_error': float(np.median(abs_error)),
        }
        
        if is_image:
            metrics['psnr'] = SpectralMetrics.psnr(original, reconstructed)
            metrics['ssim_approximation'] = SpectralMetrics._ssim_approx(original, reconstructed)
        return metrics
    
    @staticmethod
    def _ssim_approx(img1: np.ndarray, img2: np.ndarray) -> float:
        x = img1.flatten()
        y = img2.flatten()
        x = (x - np.mean(x)) / (np.std(x) + 1e-10)
        y = (y - np.mean(y)) / (np.std(y) + 1e-10)        
        correlation = np.mean(x * y)
        return float(correlation)
    
    @staticmethod
    def compute_subspace_angles(U1: np.ndarray, U2: np.ndarray) -> np.ndarray:
        U1, _ = np.linalg.qr(U1)
        U2, _ = np.linalg.qr(U2)
        _, singular_values, _ = np.linalg.svd(U1.T @ U2, full_matrices=False)        
        cosines = np.clip(singular_values, 0, 1)
        angles = np.arccos(cosines)
        
        return angles
    
    @staticmethod
    def stability_analysis(A: np.ndarray, perturbation_scale: float = 1e-6, 
                           num_trials: int = 10) -> Dict:
        
        svd = SVD()
        svd.fit(A)
        U_orig, S_orig, Vt_orig = svd.get_components()
        singular_value_variations = []
        subspace_angle_variations = []
        
        for _ in range(num_trials):
            noise = np.random.randn(*A.shape) * perturbation_scale * np.linalg.norm(A, 'fro')
            A_perturbed = A + noise
            svd_pert = SVD()
            svd_pert.fit(A_perturbed)
            U_pert, S_pert, _ = svd_pert.get_components()   
            k = min(len(S_orig), len(S_pert))
            sv_diff = np.abs(S_orig[:k] - S_pert[:k])
            singular_value_variations.append(sv_diff)
            angles = SpectralMetrics.compute_subspace_angles(U_orig[:, :k], U_pert[:, :k])
            subspace_angle_variations.append(angles[0] if len(angles) > 0 else 0)
        
        return {
            'perturbation_scale': perturbation_scale,
            'num_trials': num_trials,
            'mean_singular_value_change': np.mean(singular_value_variations, axis=0).tolist(),
            'max_singular_value_change': np.max(singular_value_variations, axis=0).tolist(),
            'mean_subspace_angle': float(np.mean(subspace_angle_variations)),
            'max_subspace_angle': float(np.max(subspace_angle_variations)),
            'is_stable': float(np.max(subspace_angle_variations)) < 0.1
        }