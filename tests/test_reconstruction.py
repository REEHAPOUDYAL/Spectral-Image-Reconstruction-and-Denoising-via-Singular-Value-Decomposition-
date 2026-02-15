import sys
import os
import logging
import numpy as np
from typing import List, Tuple
from src.decomposition import SVD, EigenDecomposition
from src.approximation import LowRankApproximation
from src.metrics import SpectralMetrics

project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.decomposition import SVD
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

class SVDTestSuite:    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.results = {}

    def run_all(self):
        self.results["Full Reconstruction"] = self.test_full_reconstruction()
        self.results["Eckart-Young Theorem"] = self.test_eckart_young_theorem()
        self.results["Singular Value Properties"] = self.test_singular_value_properties()
        self.results["Rank-Energy Tradeoff"] = self.test_rank_energy_tradeoff()
        self.print_summary()
        return all(self.results.values())

    def test_full_reconstruction(self) -> bool:
        A = np.random.randn(12, 8)
        svd = SVD(max_iter=2000, tol=1e-15).fit(A)
        A_rec = svd.reconstruct()
        error = np.linalg.norm(A - A_rec, 'fro')
        return error < 1e-4

    def test_eckart_young_theorem(self) -> bool:
        A = np.random.randn(15, 10)
        approx = LowRankApproximation().fit(A)
        matches = []
        for k in [1, 3, 5, 7]:
            analysis = approx.compute_approximation_error(rank=k)
            matches.append(analysis['error_match']) 
        return all(matches)

    def test_singular_value_properties(self) -> bool:
        A = np.random.randn(10, 8)
        S = SVD().fit(A).S
        checks = [
            np.all(S >= 0),                         
            np.all(S[:-1] >= S[1:]),                 
            np.allclose(S**2, np.sort(np.linalg.eigvalsh(A.T @ A))[::-1][:len(S)], atol=1e-6)
        ]
        return all(checks)

    def test_rank_energy_tradeoff(self) -> bool:
        A = (np.random.randn(20, 3) @ np.diag([100, 50, 10]) @ np.random.randn(15, 3).T) 
        A += np.random.randn(20, 15) * 0.1
        analysis = LowRankApproximation().fit(A).analyze_rank_tradeoff()
        energy = np.array(analysis['energy_captured'])
        return np.all(np.diff(energy) >= 0) and energy[-1] > 0.99

    def test_condition_number(self) -> bool:
        S_well = SVD().fit(np.eye(5) + 0.1 * np.random.randn(5, 5)).S
        cond_well = SpectralMetrics.condition_number(S_well)        
        A_ill = np.diag([1000.0, 100.0, 10.0, 1.0, 0.0009])
        S_ill = SVD(max_iter=5000, tol=1e-16).fit(A_ill).S
        cond_ill = SpectralMetrics.condition_number(S_ill)        
        A_rank = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9], [1, 1, 1]])
        S_rank = SVD().fit(A_rank).S
        rank_detected = np.sum(S_rank > 1e-10) 
        return (cond_well < 1000) and (cond_ill >= 1e6) and (rank_detected == 2)

    def print_summary(self):
        print("\n test summary")
        for test, passed in self.results.items():
            status = "passed" if passed else "failed"
            print(f"{test:} {status}")

if __name__ == "__main__":
    suite = SVDTestSuite()
    success = suite.run_all()
    sys.exit(0 if success else 1)