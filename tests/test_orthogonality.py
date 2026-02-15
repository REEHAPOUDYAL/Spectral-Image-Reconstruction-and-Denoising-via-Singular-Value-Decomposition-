import sys
import numpy as np
from src.decomposition import SVD, EigenDecomposition
from src.approximation import ProjectionAnalyzer

class OrthogonalityValidator:    
    def __init__(self):
        self.results = []

    def run_validation(self):
        self.results.append(("SVD Orthogonality", self.check_svd_ortho()))
        self.results.append(("Eigendecomposition Ortho", self.check_eigen_ortho()))
        self.results.append(("Fundamental Subspaces", self.check_subspaces()))
        self.results.append(("Projection Properties", self.check_projections()))
        print("\n Validation summary")
        for test_name, status in self.results:
            print(f"{test_name:} {'passed' if status else 'failed'}")
        return all(status for _, status in self.results)

    def check_svd_ortho(self):
        A = np.random.randn(10, 8)
        svd = SVD().fit(A)
        U, S, Vt = svd.get_components()
        u_ortho = np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-6)
        v_ortho = np.allclose(Vt @ Vt.T, np.eye(Vt.shape[0]), atol=1e-6)
        return u_ortho and v_ortho

    def check_eigen_ortho(self):
        A_raw = np.random.randn(6, 6)
        A = A_raw + A_raw.T
        eigen = EigenDecomposition().fit(A)
        _, Q = eigen.get_components()
        return np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-6)

    def check_subspaces(self):
        A = np.random.randn(8, 4) @ np.random.randn(4, 8)
        analyzer = ProjectionAnalyzer().fit(A)
        return analyzer.verify_orthogonality().get('all_orthogonal', False)

    def check_projections(self):
        A = np.random.randn(10, 5)
        projs = ProjectionAnalyzer().fit(A).compute_projection_matrices()
        return all(np.allclose(P @ P, P, atol=1e-6) and np.allclose(P.T, P, atol=1e-6) 
                   for P in projs.values())

if __name__ == "__main__":
    validator = OrthogonalityValidator()
    if not validator.run_validation():
        sys.exit(1)