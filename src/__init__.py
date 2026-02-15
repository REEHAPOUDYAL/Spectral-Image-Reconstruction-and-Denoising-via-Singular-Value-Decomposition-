
__version__ = "1.0.0"
__author__ = "Spectral Analysis Research"

from .decomposition import SVD, EigenDecomposition
from .approximation import LowRankApproximation, ProjectionAnalyzer
from .metrics import SpectralMetrics

__all__ = [
    'SVD',
    'EigenDecomposition', 
    'LowRankApproximation',
    'ProjectionAnalyzer',
    'SpectralMetrics'
]