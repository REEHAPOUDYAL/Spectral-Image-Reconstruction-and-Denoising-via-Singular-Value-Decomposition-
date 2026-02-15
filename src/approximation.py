import numpy as np
from typing import Dict, List, Tuple, Optional
from .decomposition import SVD


class LowRankApproximation:
    def __init__(self, svd: Optional[SVD] = None):
        self.svd = svd if svd is not None else SVD()
        self.original_matrix = None
        
    def fit(self, A: np.ndarray) -> 'LowRankApproximation':
        self.original_matrix = A.copy()
        self.svd.fit(A)
        return self
    
    def approximate(self, rank: int) -> np.ndarray:
        return self.svd.reconstruct(rank=rank)
    
    def compute_approximation_error(self, rank: int) -> Dict[str, float]:
        A_k = self.approximate(rank)
        error_matrix = self.original_matrix - A_k
        U, S, Vt = self.svd.get_components()
        frobenius_error = np.linalg.norm(error_matrix, 'fro')
        
        if rank < len(S):
            theoretical_error = np.sqrt(np.sum(S[rank:] ** 2))
        else:
            theoretical_error = 0.0
        
        original_norm = np.linalg.norm(self.original_matrix, 'fro')
        relative_error = frobenius_error / original_norm if original_norm > 0 else 0
        spectral_error = S[rank] if rank < len(S) else 0.0
        
        return {
            'frobenius_error': frobenius_error,
            'theoretical_error': theoretical_error,
            'relative_error': relative_error,
            'spectral_error': spectral_error,
            'error_match': np.abs(frobenius_error - theoretical_error) < 1e-6
        }
    
    def analyze_rank_tradeoff(self, max_rank: Optional[int] = None) -> Dict:
        U, S, Vt = self.svd.get_components()
        
        if max_rank is None:
            max_rank = len(S)
        max_rank = min(max_rank, len(S))
        total_energy = np.sum(S ** 2)
        
        ranks = list(range(1, max_rank + 1))
        cumulative_energy = np.cumsum(S ** 2)[:max_rank]
        energy_captured = cumulative_energy / total_energy
        
        thresholds = [0.90, 0.95, 0.99]
        rank_at_threshold = {}
        for threshold in thresholds:
            idx = np.where(energy_captured >= threshold)[0]
            if len(idx) > 0:
                rank_at_threshold[f'{int(threshold*100)}%'] = idx[0] + 1
            else:
                rank_at_threshold[f'{int(threshold*100)}%'] = max_rank
        
        return {
            'ranks': ranks,
            'energy_captured': energy_captured.tolist(),
            'singular_values': S[:max_rank].tolist(),
            'rank_at_threshold': rank_at_threshold,
            'total_rank': len(S),
            'effective_rank': self._compute_effective_rank(S)
        }
    
    def _compute_effective_rank(self, singular_values: np.ndarray) -> float:
        sigma_sq = singular_values ** 2
        p = sigma_sq / np.sum(sigma_sq)
        p = p[p > 0]
        entropy = -np.sum(p * np.log(p))
        return np.exp(entropy)


class ProjectionAnalyzer:
    def __init__(self, svd: Optional[SVD] = None, tol: float = 1e-10):
        self.svd = svd if svd is not None else SVD()
        self.tol = tol
        self.A = None
        
    def fit(self, A: np.ndarray) -> 'ProjectionAnalyzer':
        self.A = A.copy()
        self.svd.fit(A)
        return self
    
    def get_subspace_bases(self) -> Dict[str, np.ndarray]:
        U, S, Vt = self.svd.get_components()
        rank = np.sum(S > self.tol)
        m, n = self.A.shape
        
        return {
            'column_space': U[:, :rank],
            'row_space': Vt[:rank, :].T,
            'null_space': Vt[rank:, :].T if rank < n else np.zeros((n, 0)),
            'left_null_space': U[:, rank:] if rank < m else np.zeros((m, 0)),
            'rank': rank,
            'nullity': n - rank,
            'left_nullity': m - rank
        }
    
    def verify_orthogonality(self) -> Dict[str, bool]:
        bases = self.get_subspace_bases()
        col_left_null = bases['column_space'].T @ bases['left_null_space']
        col_left_null_orthogonal = np.allclose(col_left_null, 0, atol=self.tol)
        row_null = bases['row_space'].T @ bases['null_space']
        row_null_orthogonal = np.allclose(row_null, 0, atol=self.tol)
        
        return {
            'column_vs_left_null': col_left_null_orthogonal,
            'row_vs_null': row_null_orthogonal,
            'all_orthogonal': col_left_null_orthogonal and row_null_orthogonal
        }
    
    def project_onto_subspace(self, v: np.ndarray, subspace: str) -> np.ndarray:
        bases = self.get_subspace_bases()
        subspace_map = {
            'column': 'column_space',
            'row': 'row_space', 
            'null': 'null_space',
            'left_null': 'left_null_space'
        }
        
        if subspace not in subspace_map:
            raise ValueError(f"Unknown subspace: {subspace}")
        
        Q = bases[subspace_map[subspace]]
        if Q.shape[1] == 0:
            return np.zeros_like(v)
        
        return Q @ (Q.T @ v)
    
    def decompose_vector(self, v: np.ndarray, domain: bool = True) -> Dict[str, np.ndarray]:
        if domain:
            v_row = self.project_onto_subspace(v, 'row')
            v_null = v - v_row
            
            return {
                'row_component': v_row,
                'null_component': v_null,
                'verification': np.allclose(v_row + v_null, v, atol=self.tol)
            }
        else:
            v_col = self.project_onto_subspace(v, 'column')
            v_left_null = v - v_col
            
            return {
                'column_component': v_col,
                'left_null_component': v_left_null,
                'verification': np.allclose(v_col + v_left_null, v, atol=self.tol)
            }
    
    def analyze_transformation(self, x: np.ndarray) -> Dict:
        x_decomp = self.decompose_vector(x, domain=True)
        
        Ax = self.A @ x
        Ax_row_only = self.A @ x_decomp['row_component']
        Ax_null_only = self.A @ x_decomp['null_component']
        Ax_projected = self.project_onto_subspace(Ax, 'column')
        
        return {
            'input': x,
            'input_row_component': x_decomp['row_component'],
            'input_null_component': x_decomp['null_component'],
            'output': Ax,
            'output_from_row_only': Ax_row_only,
            'output_from_null_only': Ax_null_only,
            'null_component_vanishes': np.allclose(Ax_null_only, 0, atol=self.tol),
            'output_in_column_space': np.allclose(Ax, Ax_projected, atol=self.tol),
            'row_determines_output': np.allclose(Ax, Ax_row_only, atol=self.tol)
        }
    
    def compute_projection_matrices(self) -> Dict[str, np.ndarray]:
        bases = self.get_subspace_bases()
        m, n = self.A.shape
        U_r = bases['column_space']
        P_col = U_r @ U_r.T if U_r.shape[1] > 0 else np.zeros((m, m))
        V_r = bases['row_space']
        P_row = V_r @ V_r.T if V_r.shape[1] > 0 else np.zeros((n, n))
        P_null = np.eye(n) - P_row
        P_left_null = np.eye(m) - P_col
        
        return {
            'column_space_proj': P_col,
            'row_space_proj': P_row,
            'null_space_proj': P_null,
            'left_null_space_proj': P_left_null
        }