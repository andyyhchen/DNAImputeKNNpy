"""
Imputation functions for DNA microarray data.
"""

import numpy as np
from scipy.linalg import pinv
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression


def similarity_cal(vec, mat, method="EuDist"):
    """
    Calculate similarity between a vector and rows of a matrix.
    
    Parameters:
    -----------
    vec : array-like
        Input vector
    mat : array-like
        Matrix to compare against
    method : str, default="EuDist"
        Similarity method: "EuDist", "cor", or "Angle"
    
    Returns:
    --------
    array
        Similarity scores for each row in mat
    """
    vec = np.array(vec)
    mat = np.array(mat)
    
    if method == "EuDist":
        # Euclidean distance (inverse)
        diff = mat - vec
        dist = np.sqrt(np.sum(diff**2, axis=1))
        return 1.0 / (dist + 1e-10)  # Add small value to avoid division by zero
    
    elif method == "cor":
        # Pearson correlation
        similarities = []
        for i in range(mat.shape[0]):
            corr, _ = pearsonr(vec, mat[i, :])
            similarities.append(abs(corr))
        return np.array(similarities)
    
    elif method == "Angle":
        # Angle-based similarity
        similarities = []
        vec_norm = np.sqrt(np.sum(vec**2))
        for i in range(mat.shape[0]):
            row = mat[i, :]
            dot_product = np.sum(row * vec)
            row_norm = np.sqrt(np.sum(row**2))
            angle = abs(dot_product / (row_norm * vec_norm + 1e-10))
            similarities.append(angle)
        return np.array(similarities)
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'EuDist', 'cor', or 'Angle'")


def zero(x):
    """
    Replace missing values with zeros.
    
    Parameters:
    -----------
    x : array-like
        Matrix with missing values (NaN)
    
    Returns:
    --------
    array
        Matrix with missing values replaced by zeros
    """
    x = np.array(x, copy=True)
    x[np.isnan(x)] = 0
    return x


def row_average(x):
    """
    Impute missing values using row averages.
    
    Parameters:
    -----------
    x : array-like
        Matrix with missing values (NaN)
    
    Returns:
    --------
    array
        Matrix with missing values imputed using row means
    """
    x = np.array(x, copy=True)
    row_means = np.nanmean(x, axis=1, keepdims=True)
    x[np.isnan(x)] = np.tile(row_means, (1, x.shape[1]))[np.isnan(x)]
    return x


def knn(x, K=15, sim_method="EuDist"):
    """
    K-Nearest Neighbors imputation.
    
    Parameters:
    -----------
    x : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    
    Returns:
    --------
    array
        Imputed matrix
    """
    x = np.array(x, copy=True)
    miss_gene = np.isnan(x)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return x
    
    xcomplete = x[np.sum(miss_gene, axis=1) == 0, :]
    xincomplete = x[miss_row, :]
    
    if xcomplete.shape[0] == 0:
        return x
    
    for i, row in enumerate(xincomplete):
        row_miss = np.isnan(row)
        row_exp = np.where(row_miss)[0]
        row_obs = np.where(~row_miss)[0]
        
        if len(row_obs) == 0:
            continue
        
        d = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
        id_idx = np.argsort(d)[::-1][:K]
        id_sel = d[id_idx]
        const = np.sum(id_sel)
        
        if const == 0:
            continue
        
        w = id_sel / const
        if len(row_exp) > 0 and len(id_idx) > 0:
            x[miss_row[i], row_exp] = np.dot(w, xcomplete[id_idx, :][:, row_exp])
    
    return x


def sknn(xmiss, K=15, sim_method="EuDist"):
    """
    Sequential K-Nearest Neighbors imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    xincomplete = xmiss[miss_row, :]
    miss_inc = np.isnan(xincomplete)
    miss_rate = np.sum(miss_inc, axis=1)
    miss_origin = np.argsort(miss_rate)
    xincomplete = xincomplete[miss_origin, :]
    xcomplete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    
    if xcomplete.shape[0] == 0:
        return xmiss
    
    for i, row in enumerate(xincomplete):
        row_miss = np.isnan(row)
        row_exp = np.where(row_miss)[0]
        row_obs = np.where(~row_miss)[0]
        
        if len(row_obs) == 0:
            continue
        
        d = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
        id_idx = np.argsort(d)[::-1][:K]
        id_sel = d[id_idx]
        const = np.sum(id_sel)
        
        if const == 0:
            continue
        
        w = id_sel / const
        if len(row_exp) > 0 and len(id_idx) > 0:
            row[row_exp] = np.dot(w, xcomplete[id_idx, :][:, row_exp])
            xcomplete = np.vstack([xcomplete, row])
    
    xmiss[miss_row[miss_origin], :] = xincomplete
    return xmiss


def iknn(xmiss, K=15, sim_method="EuDist", Niter=2):
    """
    Iterative K-Nearest Neighbors imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    Niter : int, default=2
        Number of iterations
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    xcomplete = row_average(xmiss.copy())
    
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xcomplete
    
    for h in range(Niter):
        for i in miss_row:
            row = xmiss[i, :]
            row_miss = np.isnan(row)
            row_exp = np.where(row_miss)[0]
            row_obs = np.where(~row_miss)[0]
            
            if len(row_obs) == 0:
                continue
            
            d = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
            id_idx = np.argsort(d)[::-1][1:K+1]  # Skip self (index 0)
            id_sel = d[id_idx]
            const = np.sum(id_sel)
            
            if const == 0:
                continue
            
            w = id_sel / const
            if len(row_exp) > 0 and len(id_idx) > 0:
                xcomplete[i, row_exp] = np.dot(w, xcomplete[id_idx, :][:, row_exp])
    
    return xcomplete


def isknn(xmiss, K=15, sim_method="EuDist", Niter=2):
    """
    Iterative Sequential K-Nearest Neighbors imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    Niter : int, default=2
        Number of iterations
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    xcomplete = sknn(xmiss.copy(), K, sim_method)
    
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xcomplete
    
    for h in range(Niter):
        for i in miss_row:
            row = xmiss[i, :]
            row_miss = np.isnan(row)
            row_exp = np.where(row_miss)[0]
            row_obs = np.where(~row_miss)[0]
            
            if len(row_obs) == 0:
                continue
            
            d = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
            id_idx = np.argsort(d)[::-1][1:K+1]  # Skip self
            id_sel = d[id_idx]
            const = np.sum(id_sel)
            
            if const == 0:
                continue
            
            w = id_sel / const
            if len(row_exp) > 0 and len(id_idx) > 0:
                xcomplete[i, row_exp] = np.dot(w, xcomplete[id_idx, :][:, row_exp])
    
    return xcomplete


def ls(xmiss, K=15, sim_method="cor"):
    """
    Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="cor"
        Similarity method
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    xcomplete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    xincomplete = xmiss[miss_row, :]
    
    if xcomplete.shape[0] == 0:
        return xmiss
    
    for i, row in enumerate(xincomplete):
        row_exp = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            continue
        
        gene = row[row_obs]
        cand_x = xcomplete[:, row_obs]
        
        sim = similarity_cal(gene, cand_x, sim_method)
        row_idx = np.argsort(sim)[::-1][:K]
        row_r = sim[row_idx]
        row_cand = cand_x[row_idx, :]
        row_impcand = xcomplete[row_idx, :][:, row_exp]
        
        # Fit linear models
        lg = []
        for j in range(row_cand.shape[0]):
            model = LinearRegression()
            model.fit(row_cand[j:j+1, :].T, gene)
            lg.append([model.intercept_, model.coef_[0]])
        lg = np.array(lg)
        
        # Calculate weights
        w = (row_r**2 / (1 - row_r**2 + 0.000001))**2
        w = w / np.sum(w)
        
        # Impute
        y = np.zeros((row_impcand.shape[0], row_impcand.shape[1]))
        for j in range(row_impcand.shape[0]):
            y[j, :] = lg[j, 1] * row_impcand[j, :] + lg[j, 0]
        
        if len(row_exp) > 0:
            xmiss[miss_row[i], row_exp] = np.dot(w, y)
    
    return xmiss


def lls(xmiss, K=15, sim_method="EuDist"):
    """
    Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    x_complete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    x_incomplete = xmiss[miss_row, :]
    
    if x_complete.shape[0] == 0:
        return xmiss
    
    x_imputed = []
    for row in x_incomplete:
        row_miss = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            x_imputed.append(row)
            continue
        
        sim = similarity_cal(row[row_obs], x_complete[:, row_obs], sim_method)
        sim_id = np.argsort(sim)[::-1][:K]
        
        if len(row_miss) > 0:
            try:
                A = x_complete[sim_id, :][:, row_obs].T
                b = row[row_obs]
                x_tmp = pinv(A) @ b
                row[row_miss] = (x_complete[sim_id, :][:, row_miss].T @ x_tmp)
            except:
                pass
        
        x_imputed.append(row)
    
    xmiss[miss_row, :] = np.array(x_imputed)
    return xmiss


def slls(xmiss, K=15, sim_method="EuDist"):
    """
    Sequential Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    x_complete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    x_incomplete = xmiss[miss_row, :]
    miss_rate = np.sum(np.isnan(x_incomplete), axis=1)
    miss_rate_order = np.argsort(miss_rate)
    threshold = np.mean(miss_rate)
    x_incomplete = x_incomplete[miss_rate_order, :]
    
    if x_complete.shape[0] == 0:
        return xmiss
    
    x_imputed = []
    for row in x_incomplete:
        row_miss = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            x_imputed.append(row)
            continue
        
        sim = similarity_cal(row[row_obs], x_complete[:, row_obs], sim_method)
        sim_id = np.argsort(sim)[::-1][:K]
        
        if len(row_miss) > 0:
            try:
                A = x_complete[sim_id, :][:, row_obs].T
                b = row[row_obs]
                x_tmp = pinv(A) @ b
                row[row_miss] = (x_complete[sim_id, :][:, row_miss].T @ x_tmp)
            except:
                pass
        
        if len(row_miss) < threshold:
            x_complete = np.vstack([x_complete, row])
        
        x_imputed.append(row)
    
    xmiss[miss_row[miss_rate_order], :] = np.array(x_imputed)
    return xmiss


def ills(xmiss, K=15, sim_method="EuDist", Niter=2):
    """
    Iterative Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    Niter : int, default=2
        Number of iterations
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    xcomplete = row_average(xmiss.copy())
    
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xcomplete
    
    for h in range(Niter):
        for i in miss_row:
            row = xmiss[i, :]
            row_miss = np.where(np.isnan(row))[0]
            row_obs = np.where(~np.isnan(row))[0]
            
            if len(row_obs) == 0:
                continue
            
            sim = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
            sim_id = np.argsort(sim)[::-1][1:K+1]  # Skip self
            
            if len(row_miss) > 0:
                try:
                    A = xcomplete[sim_id, :][:, row_obs].T
                    b = row[row_obs]
                    x_tmp = pinv(A) @ b
                    xcomplete[i, row_miss] = (xcomplete[sim_id, :][:, row_miss].T @ x_tmp)
                except:
                    pass
    
    return xcomplete


def islls(xmiss, K=15, sim_method="EuDist", Niter=2):
    """
    Iterative Sequential Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    Niter : int, default=2
        Number of iterations
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    xcomplete = slls(xmiss.copy(), K, sim_method)
    
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xcomplete
    
    for h in range(Niter):
        for i in miss_row:
            row = xmiss[i, :]
            row_miss = np.where(np.isnan(row))[0]
            row_obs = np.where(~np.isnan(row))[0]
            
            if len(row_obs) == 0:
                continue
            
            sim = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
            sim_id = np.argsort(sim)[::-1][1:K+1]  # Skip self
            
            if len(row_miss) > 0:
                try:
                    A = xcomplete[sim_id, :][:, row_obs].T
                    b = row[row_obs]
                    x_tmp = pinv(A) @ b
                    xcomplete[i, row_miss] = (xcomplete[sim_id, :][:, row_miss].T @ x_tmp)
                except:
                    pass
    
    return xcomplete


def wlls(xmiss, K=15, sim_method="EuDist", order=1):
    """
    Weighted Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    order : int, default=1
        Order parameter for weighting
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    x_complete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    x_incomplete = xmiss[miss_row, :]
    
    if x_complete.shape[0] == 0:
        return xmiss
    
    x_imputed = []
    for row in x_incomplete:
        row_miss = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            x_imputed.append(row)
            continue
        
        sim = similarity_cal(row[row_obs], x_complete[:, row_obs], sim_method)
        sim_id = np.argsort(sim)[::-1][:K]
        x_diag = np.diag(sim[sim_id]**order)
        
        if len(row_miss) > 0:
            try:
                A = (x_diag @ x_complete[sim_id, :][:, row_obs]).T
                b = row[row_obs]
                x_tmp = pinv(A) @ b
                row[row_miss] = (x_diag @ x_complete[sim_id, :][:, row_miss]).T @ x_tmp
            except:
                pass
        
        x_imputed.append(row)
    
    xmiss[miss_row, :] = np.array(x_imputed)
    return xmiss


def wslls(xmiss, K=15, sim_method="EuDist", order=1):
    """
    Weighted Sequential Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    order : int, default=1
        Order parameter for weighting
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    x_complete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    x_incomplete = xmiss[miss_row, :]
    miss_rate = np.sum(np.isnan(x_incomplete), axis=1)
    miss_rate_order = np.argsort(miss_rate)
    threshold = np.mean(miss_rate)
    x_incomplete = x_incomplete[miss_rate_order, :]
    
    if x_complete.shape[0] == 0:
        return xmiss
    
    x_imputed = []
    for row in x_incomplete:
        row_miss = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            x_imputed.append(row)
            continue
        
        sim = similarity_cal(row[row_obs], x_complete[:, row_obs], sim_method)
        sim_id = np.argsort(sim)[::-1][:K]
        x_diag = np.diag(sim[sim_id]**order)
        
        if len(row_miss) > 0:
            try:
                A = (x_diag @ x_complete[sim_id, :][:, row_obs]).T
                b = row[row_obs]
                x_tmp = pinv(A) @ b
                row[row_miss] = (x_diag @ x_complete[sim_id, :][:, row_miss]).T @ x_tmp
            except:
                pass
        
        if len(row_miss) <= threshold:
            x_complete = np.vstack([x_complete, row])
        
        x_imputed.append(row)
    
    xmiss[miss_row[miss_rate_order], :] = np.array(x_imputed)
    return xmiss


def wills(xmiss, K=15, sim_method="EuDist", Niter=2, order=1):
    """
    Weighted Iterative Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    Niter : int, default=2
        Number of iterations
    order : int, default=1
        Order parameter for weighting
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    xcomplete = row_average(xmiss.copy())
    
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xcomplete
    
    for h in range(Niter):
        for i in miss_row:
            row = xmiss[i, :]
            row_miss = np.where(np.isnan(row))[0]
            row_obs = np.where(~np.isnan(row))[0]
            
            if len(row_obs) == 0:
                continue
            
            sim = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
            sim_id = np.argsort(sim)[::-1][1:K+1]  # Skip self
            x_diag = np.diag(sim[sim_id]**order)
            
            if len(row_miss) > 0:
                try:
                    A = (x_diag @ xcomplete[sim_id, :][:, row_obs]).T
                    b = row[row_obs]
                    x_tmp = pinv(A) @ b
                    xcomplete[i, row_miss] = (x_diag @ xcomplete[sim_id, :][:, row_miss]).T @ x_tmp
                except:
                    pass
    
    return xcomplete


def hlls(xmiss, K=15, sim_method="EuDist", Niter=2, order=1):
    """
    Hybrid Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    Niter : int, default=2
        Number of iterations
    order : int, default=1
        Order parameter for weighting
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    xcomplete = wslls(xmiss.copy(), K, sim_method, order)
    
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xcomplete
    
    for h in range(Niter):
        for i in miss_row:
            row = xmiss[i, :]
            row_miss = np.where(np.isnan(row))[0]
            row_obs = np.where(~np.isnan(row))[0]
            
            if len(row_obs) == 0:
                continue
            
            sim = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
            sim_id = np.argsort(sim)[::-1][1:K+1]  # Skip self
            x_diag = np.diag(sim[sim_id]**order)
            
            if len(row_miss) > 0:
                try:
                    A = (x_diag @ xcomplete[sim_id, :][:, row_obs]).T
                    b = row[row_obs]
                    x_tmp = pinv(A) @ b
                    xcomplete[i, row_miss] = (x_diag @ xcomplete[sim_id, :][:, row_miss]).T @ x_tmp
                except:
                    pass
    
    return xcomplete


def shrlls(xmiss, K=15, sim_method="EuDist"):
    """
    Shrinkage Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    x_complete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    x_incomplete = xmiss[miss_row, :]
    
    if x_complete.shape[0] == 0:
        return xmiss
    
    x_imputed = []
    for row in x_incomplete:
        row_miss = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            x_imputed.append(row)
            continue
        
        sim = similarity_cal(row[row_obs], x_complete[:, row_obs], sim_method)
        sim_id = np.argsort(sim)[::-1][:K]
        
        if len(row_miss) > 0:
            try:
                A = x_complete[sim_id, :][:, row_obs].T
                b = row[row_obs]
                x_tmp = pinv(A) @ b
                n_obs = len(row_obs)
                shrink_factor = 1 - (K - 2) * np.var(x_tmp) / (n_obs * np.sum(x_tmp**2) + 1e-10)
                x_shrink = shrink_factor * x_tmp
                row[row_miss] = (x_complete[sim_id, :][:, row_miss].T @ x_shrink)
            except:
                pass
        
        x_imputed.append(row)
    
    xmiss[miss_row, :] = np.array(x_imputed)
    return xmiss


def shrslls(xmiss, K=15, sim_method="EuDist"):
    """
    Shrinkage Sequential Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    x_complete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    x_incomplete = xmiss[miss_row, :]
    miss_rate = np.sum(np.isnan(x_incomplete), axis=1)
    miss_rate_order = np.argsort(miss_rate)
    threshold = np.mean(miss_rate)
    x_incomplete = x_incomplete[miss_rate_order, :]
    
    if x_complete.shape[0] == 0:
        return xmiss
    
    x_imputed = []
    for row in x_incomplete:
        row_miss = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            x_imputed.append(row)
            continue
        
        sim = similarity_cal(row[row_obs], x_complete[:, row_obs], sim_method)
        sim_id = np.argsort(sim)[::-1][:K]
        
        if len(row_miss) > 0:
            try:
                A = x_complete[sim_id, :][:, row_obs].T
                b = row[row_obs]
                x_tmp = pinv(A) @ b
                n_obs = len(row_obs)
                shrink_factor = 1 - (K - 2) * np.var(x_tmp) / (n_obs * np.sum(x_tmp**2) + 1e-10)
                x_shrink = shrink_factor * x_tmp
                row[row_miss] = (x_complete[sim_id, :][:, row_miss].T @ x_shrink)
            except:
                pass
        
        if len(row_miss) <= threshold:
            x_complete = np.vstack([x_complete, row])
        
        x_imputed.append(row)
    
    xmiss[miss_row[miss_rate_order], :] = np.array(x_imputed)
    return xmiss


def shrills(xmiss, K=15, sim_method="EuDist", Niter=2):
    """
    Shrinkage Iterative Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    Niter : int, default=2
        Number of iterations
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    xcomplete = row_average(xmiss.copy())
    
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xcomplete
    
    for h in range(Niter):
        for i in miss_row:
            row = xmiss[i, :]
            row_miss = np.where(np.isnan(row))[0]
            row_obs = np.where(~np.isnan(row))[0]
            
            if len(row_obs) == 0:
                continue
            
            sim = similarity_cal(row[row_obs], xcomplete[:, row_obs], sim_method)
            sim_id = np.argsort(sim)[::-1][1:K+1]  # Skip self
            
            if len(row_miss) > 0:
                try:
                    A = xcomplete[sim_id, :][:, row_obs].T
                    b = row[row_obs]
                    x_tmp = pinv(A) @ b
                    n_obs = len(row_obs)
                    shrink_factor = 1 - (K - 2) * np.var(x_tmp) / (n_obs * np.sum(x_tmp**2) + 1e-10)
                    x_shrink = shrink_factor * x_tmp
                    xcomplete[i, row_miss] = (xcomplete[sim_id, :][:, row_miss].T @ x_shrink)
                except:
                    pass
    
    return xcomplete


def shrwlls(xmiss, K=15, sim_method="EuDist", order=1):
    """
    Shrinkage Weighted Local Least Squares imputation.
    
    Parameters:
    -----------
    xmiss : array-like
        Matrix with missing values (NaN)
    K : int, default=15
        Number of nearest neighbors
    sim_method : str, default="EuDist"
        Similarity method
    order : int, default=1
        Order parameter for weighting
    
    Returns:
    --------
    array
        Imputed matrix
    """
    xmiss = np.array(xmiss, copy=True)
    miss_gene = np.isnan(xmiss)
    miss_row = np.where(np.sum(miss_gene, axis=1) != 0)[0]
    
    if len(miss_row) == 0:
        return xmiss
    
    x_complete = xmiss[np.sum(miss_gene, axis=1) == 0, :]
    x_incomplete = xmiss[miss_row, :]
    
    if x_complete.shape[0] == 0:
        return xmiss
    
    x_imputed = []
    for row in x_incomplete:
        row_miss = np.where(np.isnan(row))[0]
        row_obs = np.where(~np.isnan(row))[0]
        
        if len(row_obs) == 0:
            x_imputed.append(row)
            continue
        
        sim = similarity_cal(row[row_obs], x_complete[:, row_obs], sim_method)
        sim_id = np.argsort(sim)[::-1][:K]
        x_diag = np.diag(sim[sim_id]**order)
        
        if len(row_miss) > 0:
            try:
                A = (x_diag @ x_complete[sim_id, :][:, row_obs]).T
                b = row[row_obs]
                x_tmp = pinv(A) @ b
                n_obs = len(row_obs)
                shrink_factor = 1 - (K - 2) * np.var(x_tmp) / (n_obs * np.sum(x_tmp**2) + 1e-10)
                x_shrink = shrink_factor * x_tmp
                row[row_miss] = (x_diag @ x_complete[sim_id, :][:, row_miss]).T @ x_shrink
            except:
                pass
        
        x_imputed.append(row)
    
    xmiss[miss_row, :] = np.array(x_imputed)
    return xmiss

