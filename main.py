import sys
import os
import argparse
import numpy as np
from pathlib import Path
from src.decomposition import SVD, EigenDecomposition
from src.approximation import LowRankApproximation, ProjectionAnalyzer
from src.metrics import SpectralMetrics

base_dir = Path(__file__).resolve().parent
sys.path.append(str(base_dir))

def analyze_matrix(matrix_path):
    print(f"\n Loading matrix from: {matrix_path}")
    A = np.load(matrix_path)
    rows, cols = A.shape
    print(f"Shape: {rows}x{cols} | Frobenius Norm: {np.linalg.norm(A, 'fro'):.4f}")
    
    print("Running SVD decomposition")
    model = SVD()
    model.fit(A)
    U, S, Vt = model.get_components()
    
    print(f"Found rank {len(S)} subspace.")
    print(f"Singular Value Range: [{S[0]:.4f}, {S[-1]:.6f}]")
    props = SpectralMetrics.analyze_matrix_properties(A, S)

    print("\n Subspace Analysis")
    analyzer = ProjectionAnalyzer()
    analyzer.fit(A)
    bases = analyzer.get_subspace_bases()
    print(f"Column space dim(C): {bases['column_space'].shape[1]}")
    print(f"Row space dim(R): {bases['row_space'].shape[1]}")
    print(f"Null space dim(N): {bases['null_space'].shape[1]}")
    print(f"Left null space dim(LN): {bases['left_null_space'].shape[1]}")
    
    check = analyzer.verify_orthogonality()
    print(f"Verification: C ⊥ N: {'pass' if check['column_vs_left_null'] else 'fail'}")
    print(f"Verification: C ⊥ N: {'pass' if check['row_vs_null'] else 'fail'}")
    
    print("\n Energy Capture")
    for i, val in enumerate(S[:10]):
        print(f"Mode {i+1:02d}: {val:.4f}")

def demonstrate_transformation(matrix_path, vector_path):
    print(f"\n Analyzing transformation: A @ x")
    A = np.load(matrix_path)
    x = np.load(vector_path)
    
    analyzer = ProjectionAnalyzer()
    analyzer.fit(A)
    res = analyzer.analyze_transformation(x)
    
    print(f"Input norm: {np.linalg.norm(x):.4f}")
    print(f"Row component: {np.linalg.norm(res['input_row_component']):.4f}")
    print(f"Null component: {np.linalg.norm(res['input_null_component']):.4f}")
    print("\nValidating Subspace Properties:")
    print(f"- Null space component vanishes: {'pass' if res['null_component_vanishes'] else 'fail'}")
    print(f"- Output lives in Column Space: {'pass' if res['output_in_column_space'] else 'fail'}")
    print(f"Resulting Vector Norm: {np.linalg.norm(res['output']):.4f}")

def run_quadratic_check(matrix_path):
    print(f"\n Quadratic Form Analysis")
    A = np.load(matrix_path)
    if not np.allclose(A, A.T):
        print("Input matrix not symmetric. Testing A.T @ A instead.")
        A = A.T @ A
    
    eig = EigenDecomposition()
    eig.fit(A)
    vals, _ = eig.get_components()
    print(f"Eigenvalue Range: [{vals[-1]:.4f} to {vals[0]:.4f}]")
    if eig.is_positive_definite():
        print("Status: Positive Definite")
    elif eig.is_positive_semidefinite():
        print("Status: Positive Semidefinite")
    else:
        print("Status: Indefinite / Non-positive")

def main():
    parser = argparse.ArgumentParser(description="Spectral Subspace Tools")
    subparsers = parser.add_subparsers(dest='cmd')
    subparsers.add_parser('gen_data')
    anlz = subparsers.add_parser('analyze')
    anlz.add_argument('--path', required=True)
    trans = subparsers.add_parser('transform')
    trans.add_argument('--matrix', required=True)
    trans.add_argument('--vector', required=True)
    quad = subparsers.add_parser('quadratic')
    quad.add_argument('--path', required=True)
    args = parser.parse_args()
    if args.cmd == 'data':
        os.makedirs('data/processed', exist_ok=True)
        np.save('data/processed/test_m.npy', np.random.randn(20, 15))
        np.save('data/processed/test_v.npy', np.random.randn(15))
        print("Generated test data in data/processed/")
        
    elif args.cmd == 'analyze':
        analyze_matrix(args.path)
        
    elif args.cmd == 'transform':
        demonstrate_transformation(args.matrix, args.vector)
        
    elif args.cmd == 'quadratic':
        run_quadratic_check(args.path)
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()