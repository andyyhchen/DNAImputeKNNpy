"""
Tests for DNAImputeKNNpy imputation functions.
"""

import numpy as np
import pytest
from dnaimputeknn import (
    similarity_cal, zero, row_average, knn, sknn, iknn, isknn,
    ls, lls, slls, ills, islls, wlls, wslls, wills, hlls,
    shrlls, shrslls, shrills, shrwlls
)


class TestBasicFunctions:
    """Tests for basic imputation functions."""
    
    def test_zero(self):
        """Test zero imputation."""
        np.random.seed(123)
        data = np.random.randn(10, 10)
        data[0:3, 0:3] = np.nan
        
        result = zero(data)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
        assert (result[np.isnan(data)] == 0).all()
    
    def test_row_average(self):
        """Test row average imputation."""
        np.random.seed(123)
        data = np.random.randn(10, 10)
        data[0:3, 0:3] = np.nan
        
        result = row_average(data)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_similarity_cal_eudist(self):
        """Test similarity calculation with Euclidean distance."""
        vec = np.array([1, 2, 3])
        mat = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        
        result = similarity_cal(vec, mat, method="EuDist")
        assert len(result) == 3
        assert np.all(result >= 0)
    
    def test_similarity_cal_cor(self):
        """Test similarity calculation with correlation."""
        vec = np.array([1, 2, 3, 4, 5])
        mat = np.random.randn(3, 5)
        
        result = similarity_cal(vec, mat, method="cor")
        assert len(result) == 3
        assert np.all(result >= 0)
        assert np.all(result <= 1)
    
    def test_similarity_cal_angle(self):
        """Test similarity calculation with angle."""
        vec = np.array([1, 2, 3])
        mat = np.array([[1, 2, 3], [4, 5, 6]])
        
        result = similarity_cal(vec, mat, method="Angle")
        assert len(result) == 2
        assert np.all(result >= 0)
        assert np.all(result <= 1)


class TestKNNMethods:
    """Tests for KNN-based imputation methods."""
    
    def test_knn(self):
        """Test KNN imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = knn(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_sknn(self):
        """Test SKNN imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = sknn(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_iknn(self):
        """Test IKNN imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = iknn(data, K=5, Niter=2)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_isknn(self):
        """Test ISKNN imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = isknn(data, K=5, Niter=2)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape


class TestLLSMethods:
    """Tests for LLS-based imputation methods."""
    
    def test_lls(self):
        """Test LLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = lls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_slls(self):
        """Test SLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = slls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_ills(self):
        """Test ILLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = ills(data, K=5, Niter=2)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_islls(self):
        """Test ISLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = islls(data, K=5, Niter=2)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape


class TestWeightedLLSMethods:
    """Tests for weighted LLS methods."""
    
    def test_wlls(self):
        """Test WLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = wlls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_wslls(self):
        """Test WSLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = wslls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_wills(self):
        """Test WILLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = wills(data, K=5, Niter=2)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_hlls(self):
        """Test HLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = hlls(data, K=5, Niter=2)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape


class TestShrinkageMethods:
    """Tests for shrinkage LLS methods."""
    
    def test_shrlls(self):
        """Test ShrLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = shrlls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_shrslls(self):
        """Test ShrSLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = shrslls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_shrills(self):
        """Test ShrILLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = shrills(data, K=5, Niter=2)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape
    
    def test_shrwlls(self):
        """Test ShrWLLS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = shrwlls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape


class TestLSMethod:
    """Tests for LS imputation method."""
    
    def test_ls(self):
        """Test LS imputation."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result = ls(data, K=5)
        assert np.isnan(result).sum() == 0
        assert result.shape == data.shape


class TestEdgeCases:
    """Tests for edge cases."""
    
    def test_no_missing_values(self):
        """Test functions with no missing values."""
        np.random.seed(123)
        data = np.random.randn(10, 10)
        
        result_zero = zero(data)
        result_ra = row_average(data)
        
        np.testing.assert_array_almost_equal(result_zero, data)
        np.testing.assert_array_almost_equal(result_ra, data)
    
    def test_different_k_values(self):
        """Test with different K values."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result_k3 = knn(data, K=3)
        result_k10 = knn(data, K=10)
        
        assert np.isnan(result_k3).sum() == 0
        assert np.isnan(result_k10).sum() == 0
    
    def test_different_similarity_methods(self):
        """Test with different similarity methods."""
        np.random.seed(123)
        data = np.random.randn(20, 10)
        data[0:5, 0:3] = np.nan
        
        result_eu = knn(data, K=5, sim_method="EuDist")
        result_cor = knn(data, K=5, sim_method="cor")
        result_angle = knn(data, K=5, sim_method="Angle")
        
        assert np.isnan(result_eu).sum() == 0
        assert np.isnan(result_cor).sum() == 0
        assert np.isnan(result_angle).sum() == 0

