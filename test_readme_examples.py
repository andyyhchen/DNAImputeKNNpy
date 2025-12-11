"""
Test script for README.md examples.
This script verifies that all code examples in README.md work correctly.
"""

import sys
import numpy as np

# Add current directory to path
sys.path.insert(0, '.')

print("=== Testing README.md Examples ===\n")

# Test 1: Verify Installation
print("Test 1: Package Loading")
try:
    import dnaimputeknn
    print(f"  Package version: {dnaimputeknn.__version__}")
    print("  ✓ Package loaded successfully\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    sys.exit(1)

# Test 2: Basic Example from README
print("Test 2: Basic Example")
try:
    from dnaimputeknn import knn, lls
    
    np.random.seed(123)
    data = np.random.randn(10, 10)
    data[0:3, 0:3] = np.nan  # Introduce missing values
    
    original_missing = np.isnan(data).sum()
    print(f"  Original missing values: {original_missing}")
    
    # Impute using KNN method
    imputed_data = knn(data, K=5)
    knn_missing = np.isnan(imputed_data).sum()
    print(f"  After KNN - missing values: {knn_missing}")
    assert knn_missing == 0, "KNN should impute all missing values"
    
    # Impute using LLS method
    imputed_data_lls = lls(data, K=5)
    lls_missing = np.isnan(imputed_data_lls).sum()
    print(f"  After LLS - missing values: {lls_missing}")
    assert lls_missing == 0, "LLS should impute all missing values"
    print("  ✓ Basic example works correctly\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Basic Functions
print("Test 3: Basic Imputation Functions")
try:
    from dnaimputeknn import zero, row_average
    
    np.random.seed(123)
    test_data = np.random.randn(4, 5)
    test_data[0, 0:2] = np.nan
    
    result_zero = zero(test_data)
    print(f"  Zero function: missing values = {np.isnan(result_zero).sum()}")
    assert np.isnan(result_zero).sum() == 0, "Zero should replace all NAs"
    
    result_ra = row_average(test_data)
    print(f"  RowAverage function: missing values = {np.isnan(result_ra).sum()}")
    assert np.isnan(result_ra).sum() == 0, "RowAverage should impute all NAs"
    print("  ✓ Basic functions work\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: KNN Methods
print("Test 4: KNN Methods")
try:
    from dnaimputeknn import knn, sknn, iknn, isknn
    
    np.random.seed(123)
    data = np.random.randn(20, 10)
    data[0:5, 0:3] = np.nan
    
    result_knn = knn(data, K=5)
    result_sknn = sknn(data, K=5)
    result_iknn = iknn(data, K=5, Niter=1)
    result_isknn = isknn(data, K=5, Niter=1)
    
    print("  KNN methods missing values after imputation:")
    print(f"    KNN: {np.isnan(result_knn).sum()}")
    print(f"    SKNN: {np.isnan(result_sknn).sum()}")
    print(f"    IKNN: {np.isnan(result_iknn).sum()}")
    print(f"    ISKNN: {np.isnan(result_isknn).sum()}")
    
    assert np.isnan(result_knn).sum() == 0
    assert np.isnan(result_sknn).sum() == 0
    assert np.isnan(result_iknn).sum() == 0
    assert np.isnan(result_isknn).sum() == 0
    print("  ✓ All KNN methods work\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: LLS Methods
print("Test 5: LLS Methods")
try:
    from dnaimputeknn import lls, slls, ills, islls
    
    np.random.seed(123)
    data = np.random.randn(20, 10)
    data[0:5, 0:3] = np.nan
    
    result_lls = lls(data, K=5)
    result_slls = slls(data, K=5)
    result_ills = ills(data, K=5, Niter=1)
    result_islls = islls(data, K=5, Niter=1)
    
    print("  LLS methods missing values after imputation:")
    print(f"    LLS: {np.isnan(result_lls).sum()}")
    print(f"    SLLS: {np.isnan(result_slls).sum()}")
    print(f"    ILLS: {np.isnan(result_ills).sum()}")
    print(f"    ISLLS: {np.isnan(result_islls).sum()}")
    
    assert np.isnan(result_lls).sum() == 0
    assert np.isnan(result_slls).sum() == 0
    assert np.isnan(result_ills).sum() == 0
    assert np.isnan(result_islls).sum() == 0
    print("  ✓ All LLS methods work\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Weighted LLS Methods
print("Test 6: Weighted LLS Methods")
try:
    from dnaimputeknn import wlls, wslls, wills, hlls
    
    np.random.seed(123)
    data = np.random.randn(20, 10)
    data[0:5, 0:3] = np.nan
    
    result_wlls = wlls(data, K=5)
    result_wslls = wslls(data, K=5)
    result_wills = wills(data, K=5, Niter=1)
    result_hlls = hlls(data, K=5, Niter=1)
    
    print("  Weighted LLS methods missing values after imputation:")
    print(f"    WLLS: {np.isnan(result_wlls).sum()}")
    print(f"    WSLLS: {np.isnan(result_wslls).sum()}")
    print(f"    WILLS: {np.isnan(result_wills).sum()}")
    print(f"    HLLS: {np.isnan(result_hlls).sum()}")
    
    assert np.isnan(result_wlls).sum() == 0
    assert np.isnan(result_wslls).sum() == 0
    assert np.isnan(result_wills).sum() == 0
    assert np.isnan(result_hlls).sum() == 0
    print("  ✓ All weighted LLS methods work\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Shrinkage Methods
print("Test 7: Shrinkage Methods")
try:
    from dnaimputeknn import shrlls, shrslls, shrills, shrwlls
    
    np.random.seed(123)
    data = np.random.randn(20, 10)
    data[0:5, 0:3] = np.nan
    
    result_shrlls = shrlls(data, K=5)
    result_shrslls = shrslls(data, K=5)
    result_shrills = shrills(data, K=5, Niter=1)
    result_shrwlls = shrwlls(data, K=5)
    
    print("  Shrinkage methods missing values after imputation:")
    print(f"    ShrLLS: {np.isnan(result_shrlls).sum()}")
    print(f"    ShrSLLS: {np.isnan(result_shrslls).sum()}")
    print(f"    ShrILLS: {np.isnan(result_shrills).sum()}")
    print(f"    ShrWLLS: {np.isnan(result_shrwlls).sum()}")
    
    assert np.isnan(result_shrlls).sum() == 0
    assert np.isnan(result_shrslls).sum() == 0
    assert np.isnan(result_shrills).sum() == 0
    assert np.isnan(result_shrwlls).sum() == 0
    print("  ✓ All shrinkage methods work\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 8: LS Method
print("Test 8: LS Method")
try:
    from dnaimputeknn import ls
    
    np.random.seed(123)
    data = np.random.randn(20, 10)
    data[0:5, 0:3] = np.nan
    
    result_ls = ls(data, K=5)
    print(f"  LS method missing values after imputation: {np.isnan(result_ls).sum()}")
    assert np.isnan(result_ls).sum() == 0
    print("  ✓ LS method works\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 9: Similarity Calculation
print("Test 9: Similarity Calculation")
try:
    from dnaimputeknn import similarity_cal
    
    np.random.seed(123)
    vec = np.array([1, 2, 3, 4, 5])
    mat = np.random.randn(3, 5)
    
    result_eu = similarity_cal(vec, mat, method="EuDist")
    result_cor = similarity_cal(vec, mat, method="cor")
    result_angle = similarity_cal(vec, mat, method="Angle")
    
    print(f"  Similarity methods results length: {len(result_eu)}")
    print(f"  EuDist range: [{result_eu.min():.6f}, {result_eu.max():.6f}]")
    print(f"  Cor range: [{result_cor.min():.6f}, {result_cor.max():.6f}]")
    print(f"  Angle range: [{result_angle.min():.6f}, {result_angle.max():.6f}]")
    
    assert len(result_eu) == 3
    assert len(result_cor) == 3
    assert len(result_angle) == 3
    print("  ✓ All similarity methods work\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 10: Different Parameters
print("Test 10: Different Parameters")
try:
    from dnaimputeknn import knn
    
    np.random.seed(123)
    data = np.random.randn(20, 10)
    data[0:5, 0:3] = np.nan
    
    # Test different K values
    result_k3 = knn(data, K=3)
    result_k10 = knn(data, K=10)
    print(f"  KNN with K=3: missing values = {np.isnan(result_k3).sum()}")
    print(f"  KNN with K=10: missing values = {np.isnan(result_k10).sum()}")
    assert np.isnan(result_k3).sum() == 0
    assert np.isnan(result_k10).sum() == 0
    
    # Test different similarity methods
    result_eu = knn(data, K=5, sim_method="EuDist")
    result_cor = knn(data, K=5, sim_method="cor")
    result_angle = knn(data, K=5, sim_method="Angle")
    print("  KNN with different similarity methods all work")
    assert np.isnan(result_eu).sum() == 0
    assert np.isnan(result_cor).sum() == 0
    assert np.isnan(result_angle).sum() == 0
    print("  ✓ Parameter variations work\n")
except Exception as e:
    print(f"  ✗ Error: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("=== All README Examples Tested Successfully! ===\n")
print("✓ Package installation works")
print("✓ All basic examples work")
print("✓ All functions work correctly")
print("✓ All parameters work as expected")

