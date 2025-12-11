# DNAImputeKNNpy

A comprehensive Python package for imputing missing values in DNA microarray data using various K-Nearest Neighbors (KNN) and Local Least Squares (LLS) based methods.

## Description

DNAImputeKNNpy provides multiple imputation methods for DNA microarray data:
- **KNN-based methods**: KNN, SKNN, IKNN, ISKNN
- **LLS-based methods**: LLS, SLLS, ILLS, ISLLS
- **Weighted LLS methods**: WLLS, WSLLS, WILLS, HLLS
- **Shrinkage methods**: ShrLLS, ShrSLLS, ShrILLS, ShrWLLS
- **Basic methods**: Zero, RowAverage, LS

## Installation

### Prerequisites

- Python >= 3.7
- Required packages: `numpy`, `scipy`, `scikit-learn` (automatically installed)

### Installation Methods

#### Method 1: Install from Source (Recommended)

```bash
# Clone or download the package
cd DNAImputeKNNpy

# Install the package
pip install .
```

#### Method 2: Install in Development Mode

```bash
cd DNAImputeKNNpy
pip install -e .
```

#### Method 3: Install with Development Dependencies

```bash
cd DNAImputeKNNpy
pip install -e ".[dev]"
```

### Verify Installation

After installation, verify the package is installed correctly:

```python
import dnaimputeknn
print(dnaimputeknn.__version__)
```

## Usage

### Basic Example

```python
import numpy as np
from dnaimputeknn import knn, lls

# Create example data with missing values
np.random.seed(123)
data = np.random.randn(10, 10)
data[0:3, 0:3] = np.nan  # Introduce missing values

# Impute using KNN method
imputed_data = knn(data, K=5)

# Impute using LLS method
imputed_data_lls = lls(data, K=5)

# Check results
print(f"Missing values after KNN: {np.isnan(imputed_data).sum()}")  # Should be 0
print(f"Missing values after LLS: {np.isnan(imputed_data_lls).sum()}")  # Should be 0
```

### Available Functions

#### Basic Imputation
- `zero(x)` - Replace missing values with zeros
- `row_average(x)` - Impute using row averages

#### KNN Methods
- `knn(x, K=15, sim_method="EuDist")` - K-Nearest Neighbors
- `sknn(xmiss, K=15, sim_method="EuDist")` - Sequential KNN
- `iknn(xmiss, K=15, sim_method="EuDist", Niter=2)` - Iterative KNN
- `isknn(xmiss, K=15, sim_method="EuDist", Niter=2)` - Iterative Sequential KNN

#### LLS Methods
- `lls(xmiss, K=15, sim_method="EuDist")` - Local Least Squares
- `slls(xmiss, K=15, sim_method="EuDist")` - Sequential LLS
- `ills(xmiss, K=15, sim_method="EuDist", Niter=2)` - Iterative LLS
- `islls(xmiss, K=15, sim_method="EuDist", Niter=2)` - Iterative Sequential LLS

#### Weighted LLS Methods
- `wlls(xmiss, K=15, sim_method="EuDist", order=1)` - Weighted LLS
- `wslls(xmiss, K=15, sim_method="EuDist", order=1)` - Weighted Sequential LLS
- `wills(xmiss, K=15, sim_method="EuDist", Niter=2, order=1)` - Weighted Iterative LLS
- `hlls(xmiss, K=15, sim_method="EuDist", Niter=2, order=1)` - Hybrid LLS

#### Shrinkage Methods
- `shrlls(xmiss, K=15, sim_method="EuDist")` - Shrinkage LLS
- `shrslls(xmiss, K=15, sim_method="EuDist")` - Shrinkage Sequential LLS
- `shrills(xmiss, K=15, sim_method="EuDist", Niter=2)` - Shrinkage Iterative LLS
- `shrwlls(xmiss, K=15, sim_method="EuDist", order=1)` - Shrinkage Weighted LLS

#### Other Methods
- `ls(xmiss, K=15, sim_method="cor")` - Least Squares
- `similarity_cal(vec, mat, method="EuDist")` - Calculate similarity (helper function)

### Parameters

- `x` or `xmiss`: NumPy array with missing values (NaN)
- `K`: Number of nearest neighbors (default: 15)
- `sim_method`: Similarity method - "EuDist" (Euclidean distance), "cor" (correlation), or "Angle" (angle-based)
- `Niter`: Number of iterations for iterative methods (default: 2)
- `order`: Order parameter for weighted methods (default: 1)

## Running Tests

To run the test suite:

```bash
# Install in development mode with test dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run tests with coverage
pytest --cov=dnaimputeknn
```

## Package Information

- **Package**: DNAImputeKNNpy
- **Version**: 1.0.0
- **License**: GPL-2
- **Dependencies**: numpy (>=1.19.0), scipy (>=1.5.0), scikit-learn (>=0.23.0)
- **Python**: >=3.7

## Citation

If you use this package in your research, please cite appropriately.

## License

This package is licensed under GPL-2.

## Contact

For issues, questions, or contributions, please contact the package maintainer.

