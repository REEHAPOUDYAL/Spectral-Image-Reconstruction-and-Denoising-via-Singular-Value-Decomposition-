import numpy as np
from typing import Tuple, Optional

class EigenDecomposition:
    def __init__(self, max_iter: int = 1000, tol: float = 1e-12):
        self.max_iter = max_iter
        self.tol = tol
        self.eigenvalues = None
        self.eigenvectors = None

    def _power_iteration(self, A: np.ndarray) -> Tuple[float, np.ndarray]:
        n = A.shape[1]
        v = np.random.randn(n)
        v = v / np.linalg.norm(v)
        
        for _ in range(self.max_iter):
            v_new = A @ v
            norm = np.linalg.norm(v_new)
            if norm < self.tol:
                break
            v_new = v_new / norm
            if np.abs(np.abs(v_new @ v) - 1) < self.tol:
                v = v_new
                break
            v = v_new
            
        eigenvalue = v @ (A @ v)
        return eigenvalue, v

    def fit(self, A: np.ndarray) -> 'EigenDecomposition':
        if A.shape[0] != A.shape[1]:
            raise ValueError("Eigendecomposition requires a square matrix.")
            
        n = A.shape[0]
        self.eigenvalues = []
        self.eigenvectors = []
        A_temp = A.copy().astype(float)
        
        for _ in range(n):
            val, vec = self._power_iteration(A_temp)
            for prev_vec in self.eigenvectors:
                vec -= np.dot(vec, prev_vec) * prev_vec
            vec /= (np.linalg.norm(vec) + 1e-16)
            
            self.eigenvalues.append(val)
            self.eigenvectors.append(vec)            
            A_temp -= val * np.outer(vec, vec)
            
        self.eigenvalues = np.array(self.eigenvalues)
        self.eigenvectors = np.column_stack(self.eigenvectors)
        return self

    def get_components(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.eigenvalues, self.eigenvectors

class SVD:   
    def __init__(self, max_iter: int = 1000, tol: float = 1e-12):
        self.max_iter = max_iter
        self.tol = tol
        self.U = None
        self.S = None
        self.Vt = None
    
    def _modified_gram_schmidt(self, A: np.ndarray) -> np.ndarray:
        m, n = A.shape
        Q = A.copy().astype(float)
        for i in range(n):
            norm = np.linalg.norm(Q[:, i])
            if norm > self.tol:
                Q[:, i] /= norm
                for j in range(i + 1, n):
                    Q[:, j] -= np.dot(Q[:, i], Q[:, j]) * Q[:, i]
            else:
                Q[:, i] = 0
        return Q

    def fit(self, A: np.ndarray) -> 'SVD':
        m, n = A.shape
        AtA = A.T @ A
        
        ed = EigenDecomposition(max_iter=self.max_iter, tol=self.tol)
        ed.fit(AtA)
        eigenvalues, V = ed.get_components()        
        singular_values = np.sqrt(np.maximum(eigenvalues, 0))
        mask = singular_values > self.tol
        S_filtered = singular_values[mask]
        V_filtered = V[:, mask]
        
        U = np.zeros((m, len(S_filtered)))
        for i in range(len(S_filtered)):
            U[:, i] = (A @ V_filtered[:, i]) / S_filtered[i]
        
        self.U = self._modified_gram_schmidt(U)
        self.S = S_filtered
        self.Vt = V_filtered.T        
        return self
    
    def reconstruct(self, rank: Optional[int] = None) -> np.ndarray:
        if rank is None:
            rank = len(self.S)
        rank = min(rank, len(self.S))
        return self.U[:, :rank] @ np.diag(self.S[:rank]) @ self.Vt[:rank, :]
    
    def get_components(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.U, self.S, self.Vt