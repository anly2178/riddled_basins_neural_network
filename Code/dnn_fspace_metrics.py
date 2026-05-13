import os 
import argparse
from mutils import str2bool

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax, kl_div
from scipy.linalg import sqrtm
from dnn_main import load_dataset, unflatten_params, VGG12
import jax
import flax.linen as nn
from scipy.stats import pearsonr, spearmanr

def pos_idx_to_checkpoint(pos_idx, resolution, nsplit):
    split = resolution // nsplit
    split_idx = int(((pos_idx[1]*resolution + pos_idx[0]) // split) % nsplit)
    checkpoint_val = pos_idx[1] * split + pos_idx[0] - split * split_idx
    checkpoint = int(((checkpoint_val // 8) + 1) * 8)
    idx = int(checkpoint_val - (checkpoint - 8))
    return split_idx, checkpoint, idx
    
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
 
if __name__ == "__main__":
    np.random.seed(0) # For reproducibility
    
    print(jax.devices())
    parser = argparse.ArgumentParser(description='Calculate the uncertainty exponent.')
    parser.add_argument('--net', type=str, default='vgg12', help='Networks available: vgg12')
    parser.add_argument('--dataset', type=str, default='mnist', help='Datasets available: mnist')
    parser.add_argument('--activation', type=str, default='tanh', help='Activation function: tanh or relu or gelu')
    parser.add_argument('--bias', type=str2bool, nargs='?', const=False, default=False, help="Whether to use bias parameters")
    parser.add_argument('--path', type=str, help='Path to directory')
    parser.add_argument('--folder', type=str, help='Folder where imaging results are stored')
    parser.add_argument('--nsplit', type=int, help='Number of splits in the imaging results')
    parser.add_argument('--resolution', type=int, help='Resolution of the imaging results')
    args = parser.parse_args()
    
    # Ensure imaging results are processed
    if not os.path.exists(args.path + args.folder + "all_results.npz"):
        raise ValueError("Imaging results not found. Please run dnn_main.py to process imaging before running this script.")
    
    # Fixed down-sampling of dataset
    train_ds, test_ds = load_dataset(batch_size=128, dataset=args.dataset, label_noise=0, test_size=1000)
    x = test_ds["image"]
    y = test_ds["label"]

    # Functional similarity of 100 networks closest in generalisation to mean 
    all_accs = np.load(args.path + args.folder + "all_results.npz")["all_accs"]
    mean_acc = np.mean(all_accs[all_accs > 0.8]) # Only consider those that learn 
    acc_diff = np.abs(all_accs - mean_acc)
    idxs = np.unravel_index(np.argsort(acc_diff, axis=None), acc_diff.shape)
    pos_idxs = np.array(list(zip(idxs[0], idxs[1])))[:100] # Closest 100

    # Create networks
    key = jax.random.PRNGKey(0)
    
    if args.activation == 'tanh':
        activation = nn.tanh
    elif args.activation == 'relu':
        activation = nn.relu
    elif args.activation == 'gelu':
        activation = nn.gelu
    
    if args.net == 'vgg12':
        model = VGG12(bias=args.bias, activation=activation)

    # Apply function
    apply_fn = jax.jit(model.apply)

    # Saving
    logit_cka = np.zeros((len(pos_idxs), len(pos_idxs)))
    prob_cka = np.zeros((len(pos_idxs), len(pos_idxs)))
    churn_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    min_max_normalized_churn_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    cohen_kappa_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    surrogate_churn_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    jsd_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    rsm_norm_vals = np.zeros((len(pos_idxs), len(pos_idxs), 4)) 
    rsa_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    cka_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    distance_correlation_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    eos_vals = np.zeros((len(pos_idxs), len(pos_idxs)))
    gulp_vals = np.zeros((len(pos_idxs), len(pos_idxs), 4))
    jaccard_similarity_vals = np.zeros((len(pos_idxs), len(pos_idxs), 2, 2))
    hamilton_similarity_vals = np.zeros((len(pos_idxs), len(pos_idxs), 2))
    rank_similarity_vals = np.zeros((len(pos_idxs), len(pos_idxs), 2, 2))
    jac_rank_similarity_vals = np.zeros((len(pos_idxs), len(pos_idxs), 2, 2))
    correlations = np.zeros((len(pos_idxs), len(pos_idxs),2)) # Store both correlation and p-value
    ensemble_changes = np.zeros((len(pos_idxs), len(pos_idxs)))
    logit_distances = np.zeros((len(pos_idxs), len(pos_idxs)))
    probability_distances = np.zeros((len(pos_idxs), len(pos_idxs)))
    procrustes_distances = np.zeros((len(pos_idxs), len(pos_idxs)))
    
    # Loop through every pair 
    for i1 in range(len(pos_idxs)):
        pos_idx1 = pos_idxs[i1]
        try:
            split_idx1, checkpoint1, idx1 = pos_idx_to_checkpoint(pos_idx1, resolution=args.resolution, nsplit=args.nsplit)
        except:
            print("Error with pos_idx:", pos_idx1)
            continue
        params1 = np.load(args.path + args.folder + f"final_states_{split_idx1}_checkpoint_{checkpoint1}.npz")["final_states"][idx1,:]
        params1 = unflatten_params(params1, net="vgg12", bias=args.bias)
        logits1 = apply_fn({'params': params1}, x)
        p1 = softmax(logits1, axis=-1)
        for i2 in range(i1+1, len(pos_idxs)):
            pos_idx2 = pos_idxs[i2]
            split_idx2, checkpoint2, idx2 = pos_idx_to_checkpoint(pos_idx2, resolution=args.resolution, nsplit=args.nsplit)
            # Load parameters
            params2 = np.load(args.path + args.folder + f"final_states_{split_idx2}_checkpoint_{checkpoint2}.npz")["final_states"][idx2,:]
            # Unflatten
            params2 = unflatten_params(params2, net="vgg12", bias=args.bias)
            # Compute logits for both networks on the test set
            logits2 = apply_fn({'params': params2}, x)
            p2 = softmax(logits2, axis=-1)
            # Evaluate similarity
            logit_cka[i1,i2] = cka(logits1, logits2)
            prob_cka[i1,i2] = cka(p1, p2)
            churn_vals[i1,i2] = churn(p1, p2)
            min_max_normalized_churn_vals[i1,i2] = min_max_normalized_churn(p1, p2, y)
            cohen_kappa_vals[i1,i2] = cohen_kappa(p1, p2, y)
            surrogate_churn_vals[i1,i2] = surrogate_churn(p1, p2)
            jsd_vals[i1,i2] = jsd(p1, p2)
            rsm_norm_vals[i1,i2,0] = rsm_norm(logits1, logits2, mode='euclidean')
            rsm_norm_vals[i1,i2,1] = rsm_norm(logits1, logits2, mode='cos')
            rsm_norm_vals[i1,i2,2] = rsm_norm(logits1, logits2, mode='linear')
            rsm_norm_vals[i1,i2,3] = rsm_norm(logits1, logits2, mode='pearson')
            rsa_vals[i1,i2] = rsa(logits1, logits2)
            cka_vals[i1,i2] = cka(logits1, logits2)
            distance_correlation_vals[i1,i2] = distance_correlation(logits1, logits2)
            eos_vals[i1,i2] = eos(logits1, logits2)
            gulp_vals[i1,i2,0] = gulp(logits1, logits2, lam=0)
            gulp_vals[i1,i2,1] = gulp(logits1, logits2, lam=0.01)
            gulp_vals[i1,i2,2] = gulp(logits1, logits2, lam=0.1)
            gulp_vals[i1,i2,3] = gulp(logits1, logits2, lam=1)
            jaccard_similarity_vals[i1,i2,0,0] = jaccard_similarity(logits1, logits2, k=50, mode='euclidean')
            jaccard_similarity_vals[i1,i2,0,1] = jaccard_similarity(logits1, logits2, k=50, mode='cos')
            jaccard_similarity_vals[i1,i2,1,0] = jaccard_similarity(logits1, logits2, k=100, mode='euclidean')
            jaccard_similarity_vals[i1,i2,1,1] = jaccard_similarity(logits1, logits2, k=100, mode='cos')
            hamilton_similarity_vals[i1,i2,0] = hamilton_similarity(logits1, logits2, k=50)
            hamilton_similarity_vals[i1,i2,1] = hamilton_similarity(logits1, logits2, k=100)
            rank_similarity_vals[i1,i2,0,1] = rank_similarity(logits1, logits2, k=50, mode='cos')
            rank_similarity_vals[i1,i2,1,0] = rank_similarity(logits1, logits2, k=100, mode='euclidean')
            rank_similarity_vals[i1,i2,1,1] = rank_similarity(logits1, logits2, k=100, mode='cos')
            jac_rank_similarity_vals[i1,i2,0,0] = jac_rank_similarity(logits1, logits2, k=50, mode='euclidean')
            jac_rank_similarity_vals[i1,i2,0,1] = jac_rank_similarity(logits1, logits2, k=50, mode='cos')
            jac_rank_similarity_vals[i1,i2,1,0] = jac_rank_similarity(logits1, logits2, k=100, mode='euclidean')
            jac_rank_similarity_vals[i1,i2,1,1] = jac_rank_similarity(logits1, logits2, k=100, mode='cos')
            correlations[i1,i2,0] = prediction_correlation(p1, p2).statistic
            correlations[i1,i2,1] = prediction_correlation(p1, p2).pvalue
            ensemble_changes[i1,i2] = ensemble_change(p1, p2, y)
            logit_distances[i1,i2] = l2_distance(logits1, logits2)
            probability_distances[i1,i2] = l2_distance(p1, p2)
            procrustes_distances[i1,i2] = procrustes_distance(logits1, logits2)
    np.savez(args.path + f"generalisation_function_analysis.npz", logit_cka=logit_cka, prob_cka=prob_cka, 
            churn_vals=churn_vals, min_max_normalized_churn_vals=min_max_normalized_churn_vals, cohen_kappa_vals=cohen_kappa_vals, 
            surrogate_churn_vals=surrogate_churn_vals, jsd_vals=jsd_vals, rsm_norm_vals=rsm_norm_vals, rsa_vals=rsa_vals, 
            cka_vals=cka_vals, distance_correlation_vals=distance_correlation_vals,
            eos_vals=eos_vals, gulp_vals=gulp_vals, jaccard_similarity_vals=jaccard_similarity_vals,
            hamilton_similarity_vals=hamilton_similarity_vals, rank_similarity_vals=rank_similarity_vals, jac_rank_similarity_vals=jac_rank_similarity_vals,
            correlations=correlations, ensemble_changes=ensemble_changes, logit_distances=logit_distances, procrustes_distances=procrustes_distances)