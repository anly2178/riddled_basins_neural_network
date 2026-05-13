import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import kl_div
from scipy.stats import pearsonr, spearmanr
from scipy.linalg import sqrtm

# Functional similarity measures
def churn(x, y):
    return np.mean(np.argmax(x, axis=-1) != np.argmax(y, axis=-1))

def min_max_normalized_churn(x, y, labels):
    churn_val = churn(x, y)
    x_err = np.mean(np.argmax(x, axis=-1) != labels)
    y_err = np.mean(np.argmax(y, axis=-1) != labels)
    min_churn = np.abs(x_err - y_err)
    max_churn = np.min([x_err + y_err, 1])
    return (churn_val - min_churn) / (max_churn - min_churn) 

def cohen_kappa(x, y, labels):
    churn_val = churn(x, y)
    expected_agreement = 1/x.shape[0]**2 * np.sum([np.sum(np.argmax(x, axis=-1) == c) * np.sum(np.argmax(y, axis=-1) == c) for c in np.unique(labels)])
    return 1 - churn_val / (1 - expected_agreement)

def l2_distance(x, y):
    return np.linalg.norm(x - y, axis=-1).mean()

def surrogate_churn(x, y, alpha=1): 
    x = x / np.max(x, axis=-1, keepdims=True)
    y = y / np.max(y, axis=-1, keepdims=True)
    return 0.5 * np.mean(np.linalg.norm(x**alpha - y**alpha, axis=-1, ord=1))

def jsd(x, y):
    avg_output = 0.5 * (x + y)
    val = 0
    for i in range(avg_output.shape[0]):
        val += np.sum(kl_div(x[i,:], avg_output[i,:]) + kl_div(y[i,:], avg_output[i,:]))
    return 0.5 * val / avg_output.shape[0]    

def rsm(x, mode='euclidean'):
    if mode == 'euclidean':
        rsm_matrix = cdist(x, x, metric='euclidean')
        return rsm_matrix
    elif mode == 'cos':
        rsm_matrix = cdist(x, x, metric='cosine')
    elif mode == 'linear':
        rsm_matrix = x @ x.T
    elif mode == 'pearson':
        # Mean center
        x = x - np.mean(x, axis=0, keepdims=True)
        rsm_matrix = rsm(x, mode='cos')
    else:
        raise ValueError("Invalid mode")
    return rsm_matrix 

def rsm_norm(x, y, mode='linear'):
    return np.linalg.norm(rsm(x, mode=mode) - rsm(y, mode=mode), ord='fro')
    
def rsa(x, y):
    rsm_x = rsm(x, mode='pearson')
    rsm_y = rsm(y, mode='pearson')
    # Vectorise lower triangle
    idxs = np.tril_indices_from(rsm_x, k=-1)
    rsm_x_vec = rsm_x[idxs]
    rsm_y_vec = rsm_y[idxs]
    # Spearman correlation
    return spearmanr(rsm_x_vec, rsm_y_vec).statistic

def cka(x, y):
    x = x - np.mean(x, axis=0, keepdims=True)
    y = y - np.mean(y, axis=0, keepdims=True)
    return np.linalg.norm(y.T @ x, ord='fro')**2 / (np.linalg.norm(x.T @ x, ord='fro') * np.linalg.norm(y.T @ y, ord='fro'))

def distance_correlation(x, y):
    rsm_x = rsm(x, mode='euclidean')
    rsm_y = rsm(y, mode='euclidean')
    rsm_x = rsm_x - np.mean(rsm_x, axis=0, keepdims=True) - np.mean(rsm_x, axis=1, keepdims=True) + np.mean(rsm_x)
    rsm_y = rsm_y - np.mean(rsm_y, axis=0, keepdims=True) - np.mean(rsm_y, axis=1, keepdims=True) + np.mean(rsm_y)
    dcov_xy = 1/x.shape[0]**2 * np.sum(rsm_x * rsm_y)
    dcov_xx = 1/x.shape[0]**2 * np.sum(rsm_x * rsm_x)
    dcov_yy = 1/x.shape[0]**2 * np.sum(rsm_y * rsm_y)
    return dcov_xy / np.sqrt(dcov_xx * dcov_yy)

def normalized_bures_similarity(x, y):
    # Slow
    rsm_x = rsm(x, mode='linear')
    rsm_y = rsm(y, mode='linear')
    sqrt_rsm_x = sqrtm(rsm_x)
    return np.trace(sqrtm(sqrt_rsm_x @ rsm_y @ sqrt_rsm_x)) / np.sqrt(np.trace(rsm_x) * np.trace(rsm_y))

def eos(x, y):
    rsm_x = rsm(x, mode='linear')
    rsm_y = rsm(y, mode='linear')
    # Stabilize
    rsm_x = (rsm_x + rsm_x.T) / 2
    rsm_y = (rsm_y + rsm_y.T) / 2
    rsm_x += 1e-8 * np.eye(rsm_x.shape[0])
    rsm_y += 1e-8 * np.eye(rsm_y.shape[0])
    try:
        eigvals_x, eigvecs_x = np.linalg.eigh(rsm_x)
        eigvals_y, eigvecs_y = np.linalg.eigh(rsm_y)    
    except np.linalg.LinAlgError:
        return np.nan
    # Get eigenvectors corresponding to non-zero eigenvalues
    idxs_x = np.where(np.abs(eigvals_x) > 1e-12)[0]
    idxs_y = np.where(np.abs(eigvals_y) > 1e-12)[0]
    eigvecs_x = eigvecs_x[:, idxs_x]
    eigvecs_y = eigvecs_y[:, idxs_y]
    return np.linalg.norm(eigvecs_x.T @ eigvecs_y, ord='fro')**2 / np.max([eigvecs_x.shape[1], eigvecs_y.shape[1]])

def gulp(x, y, lam=0.1):
    # Center and normalize
    x = x - np.mean(x, axis=0, keepdims=True)
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = y - np.mean(y, axis=0, keepdims=True)
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    rsm_x = x.T @ x / x.shape[0]
    rsm_y = y.T @ y / y.shape[0]
    rsm_xy = x.T @ y / x.shape[0]
    inv_cov_x = np.linalg.inv(rsm_x + lam * np.eye(rsm_x.shape[0]))
    inv_cov_y = np.linalg.inv(rsm_y + lam * np.eye(rsm_y.shape[0]))
    return (np.trace(inv_cov_x @ rsm_x @ inv_cov_x @ rsm_x) + np.trace(inv_cov_y @ rsm_y @ inv_cov_y @ rsm_y) 
            - 2 * np.trace(inv_cov_x @ rsm_xy @ inv_cov_y @ rsm_xy.T))**0.5

def riemannian_distance(x, y): 
    # Cannot be applied because D > N needed to guarantee positive definiteness
    rsm_x = x @ x.T / x.shape[1]
    rsm_y = y @ y.T / y.shape[1]
    eigvals, _ = np.linalg.eigh(np.linalg.inv(rsm_x) @ rsm_y)
    return np.sqrt(np.sum(np.log(eigvals)**2))

def jaccard_similarity(x, y, k, mode='euclidean'):
    rsm_x = rsm(x, mode=mode)
    rsm_y = rsm(y, mode=mode)
    nbrs_x = np.argsort(-rsm_x, axis=1)[:,1:k+1] # Exclude self
    nbrs_y = np.argsort(-rsm_y, axis=1)[:,1:k+1] # Exclude self
    vjac = np.zeros((x.shape[0],))
    for i in range(x.shape[0]):
        neighbors_x = set(nbrs_x[i,:])
        neighbors_y = set(nbrs_y[i,:])
        intersection = len(neighbors_x & neighbors_y)
        union = len(neighbors_x | neighbors_y)
        vjac[i] = intersection / union if union > 0 else 0
    return np.mean(vjac)

def hamilton_similarity(x, y, k):
    rsm_x = rsm(x, mode='cos')
    rsm_y = rsm(y, mode='cos')
    nbrs_x = np.argsort(-rsm_x, axis=1)[:,1:k+1] # Exclude self
    nbrs_y = np.argsort(-rsm_y, axis=1)[:,1:k+1] # Exclude self
    vham = np.zeros((x.shape[0],))
    for i in range(x.shape[0]):
        neighbors_x = set(nbrs_x[i,:])
        neighbors_y = set(nbrs_y[i,:])
        union = neighbors_x | neighbors_y
        rsm_x_union = rsm_x[i, list(union)]
        rsm_y_union = rsm_y[i, list(union)]
        vham[i] = np.dot(rsm_x_union, rsm_y_union) / (np.linalg.norm(rsm_x_union) * np.linalg.norm(rsm_y_union))
    return np.mean(vham)

def rank_similarity(x, y, k, mode='euclidean'):
    rsm_x = rsm(x, mode=mode)
    rsm_y = rsm(y, mode=mode)
    nbrs_x = np.argsort(-rsm_x, axis=1)[:,1:k+1] # Exclude self
    nbrs_y = np.argsort(-rsm_y, axis=1)[:,1:k+1] # Exclude self
    vrank = np.zeros((x.shape[0],))
    for i in range(x.shape[0]):
        neighbors_x = set(nbrs_x[i,:])
        neighbors_y = set(nbrs_y[i,:])
        intersection = neighbors_x & neighbors_y
        vmax = 0
        for k, j in enumerate(intersection):
            rank_x = np.argwhere(nbrs_x[i,:] == j)[0][0] + 1
            rank_y = np.argwhere(nbrs_y[i,:] == j)[0][0] + 1
            vrank[i] += 2 / ((1 + np.abs(rank_x - rank_y)) * (rank_x + rank_y))
            vmax += 1/(k+1)
        if vmax > 0:
            vrank[i] /= vmax 
    return np.mean(vrank)

def jac_rank_similarity(x, y, k, mode='euclidean'):
    rsm_x = rsm(x, mode=mode)
    rsm_y = rsm(y, mode=mode)
    nbrs_x = np.argsort(-rsm_x, axis=1)[:,1:k+1] # Exclude self
    nbrs_y = np.argsort(-rsm_y, axis=1)[:,1:k+1] # Exclude self
    vjac = np.zeros((x.shape[0],))
    vrank = np.zeros((x.shape[0],))
    for i in range(x.shape[0]):
        neighbors_x = set(nbrs_x[i,:])
        neighbors_y = set(nbrs_y[i,:])
        intersection = neighbors_x & neighbors_y
        union = neighbors_x | neighbors_y
        vjac[i] = len(intersection) / len(union) if len(union) > 0 else 0
        vmax = 0
        for k, j in enumerate(intersection):
            rank_x = np.argwhere(nbrs_x[i,:] == j)[0][0] + 1
            rank_y = np.argwhere(nbrs_y[i,:] == j)[0][0] + 1
            vrank[i] += 2 / ((1 + np.abs(rank_x - rank_y)) * (rank_x + rank_y))
            vmax += 1/(k+1)
        if vmax > 0:
            vrank[i] /= vmax
    vjacrank = vjac * vrank
    return np.mean(vjacrank)
    
def prediction_correlation(x, y):
    return pearsonr(x.flatten(), y.flatten())

def ensemble_change(x, y, labels):
    x_acc = np.argmax(x, axis=-1) == labels
    y_acc = np.argmax(y, axis=-1) == labels
    ensemble_acc = x_acc | y_acc
    return np.mean(ensemble_acc) - np.mean([np.mean(x_acc), np.mean(y_acc)])

def procrustes_distance(x, y):
    x = x - np.mean(x, axis=0, keepdims=True)
    y = y - np.mean(y, axis=0, keepdims=True)
    return np.linalg.norm(x, ord='fro')**2 + np.linalg.norm(y, ord='fro')**2 - 2 * np.linalg.norm(x.T @ y, ord='nuc')