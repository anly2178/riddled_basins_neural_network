import os 
import argparse
from mutils import str2bool

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
from dnn_main import load_dataset, unflatten_params, VGG12
import jax
import flax.linen as nn
import re
from scipy.special import softmax
from dnn_fspace_metrics import churn, min_max_normalized_churn, cohen_kappa, surrogate_churn, jsd, rsm_norm, rsa, cka, distance_correlation, eos, gulp, jaccard_similarity, hamilton_similarity, rank_similarity, jac_rank_similarity, prediction_correlation, ensemble_change, l2_distance, procrustes_distance
from tqdm import tqdm

def find_highest_checkpoint(path, idx):
    """Find the highest checkpoint number in a directory."""
    files = os.listdir(path)
    checkpoints = []
    for file in files:
        if f"destinations_{idx}_checkpoint_" in file:
            match = re.search(r"checkpoint_(\d+)", file)
            if match:
                checkpoints.append(int(match.group(1)))
    if len(checkpoints) == 0:
        return 0
    else:
        return max(checkpoints)

# Given results of dnn_exponent.py, use the saved final states to evaluate the scaling of 
# function space unpredictability across all metrics.

if __name__ == "__main__":
    print(jax.devices())
    parser = argparse.ArgumentParser(description='Calculate the uncertainty exponent.')
    parser.add_argument('--net', type=str, default='vgg12', help='Networks available: vgg12')
    parser.add_argument('--dataset', type=str, default='mnist', help='Datasets available: mnist')
    parser.add_argument('--activation', type=str, default='tanh', help='Activation function: tanh or relu or gelu')
    parser.add_argument('--bias', type=str2bool, nargs='?', const=False, default=False, help="Whether to use bias parameters")
    parser.add_argument('--path', type=str, help='Path to directory')
    parser.add_argument('--load_folder', type=str, help='Folder where exponent results are stored')
    parser.add_argument('--save_folder', type=str, help='Folder where results are saved')
    parser.add_argument('--uncertainty', type=str, default='np.logspace(-14,-5,10)', help='Uncertainty values to evaluate, in the form of a Python expression that evaluates to a list or array')
    parser.add_argument('--ncpus_per_unc', type=int, default=10, help='Number of CPUs per uncertainty')
    parser.add_argument('--N', type=int, default=250, help='Number of pairs per uncertainty')
    parser.add_argument('--gpu', type=str2bool, nargs='?', const=False, default=False, help='Whether GPU was used to calculate uncertainty, which determines how results are loaded')
    parser.add_argument('--keys', type=str, default=None, help='Comma-separated list of keys to load results for if GPU was used, in the form of a Python expression that evaluates to a list or array')
    args = parser.parse_args()
    
    np.random.seed(0) # For reproducibility
    
    if args.activation == 'tanh':
        activation = nn.tanh
    elif args.activation == 'relu':
        activation = nn.relu
    elif args.activation == 'gelu':
        activation = nn.gelu
    else:
        raise ValueError("Invalid activation function. Choose from 'tanh', 'relu', or 'gelu'.")
    
    uncertainty = eval(args.uncertainty)

    # Create folder to save results
    if os.path.exists(args.path + args.save_folder) == False:
        os.makedirs(args.path + args.save_folder)
    # Load things
    train_ds, test_ds = load_dataset(batch_size=128, dataset=args.dataset, label_noise=0, test_size=1000)
    x = test_ds["image"]
    y = test_ds["label"] 
    model = VGG12(bias=args.bias, activation=activation)
    apply_fn = jax.jit(model.apply)
    # Evaluate uncertainty
    for unc_idx, unc in enumerate(uncertainty):
        if os.path.exists(args.path + args.save_folder + f"function_space_similarities_{unc_idx}.npz"):
            continue
        all_states = []
        if args.gpu:
            keys = eval(args.keys)
            for key_idx, key in enumerate(keys):
                data = np.load(args.path + args.load_folder + f"destinations_{key}_checkpoint_{unc_idx+1}.npz")
                states = data["states"]
                if len(states.shape) == 2:
                    states = states[:, :, np.newaxis]
                all_states.append(states)
        else:
            keys = np.arange(unc_idx * args.ncpus_per_unc, (unc_idx + 1) * args.ncpus_per_unc, dtype=int)
            for key_idx, key in enumerate(keys):
                # Find largest checkpoint
                checkpoint = find_highest_checkpoint(args.path + args.load_folder, key)
                data = np.load(args.path + args.load_folder + f"destinations_{key}_checkpoint_{checkpoint}.npz")
                states = data["states"][:checkpoint]
                if len(states.shape) == 2:
                    states = states[:, :, np.newaxis]
                all_states.append(states)
        all_states = np.concatenate(all_states, axis=0)
        nepochs = all_states.shape[2]
        all_logits = np.zeros((all_states.shape[0], x.shape[0], 10, nepochs)) 
        all_probabilities = np.zeros((all_states.shape[0], x.shape[0], 10, nepochs))
        # For each state, determine logits and probabilities on test set.
        for epoch_idx in range(nepochs):
            for i, state in enumerate(all_states[:, :, epoch_idx]):
                params = unflatten_params(state, net=args.net, bias=args.bias)
                logits = apply_fn({'params': params}, x, training=False)
                probabilities = softmax(logits, axis=-1)
                all_logits[i, :, :, epoch_idx] = logits
                all_probabilities[i, :, :, epoch_idx] = probabilities
        n_pairs = args.N
        idxs = np.random.choice(all_states.shape[0], size=(n_pairs, 2), replace=False)
        logit_cka = np.zeros((n_pairs, nepochs))
        prob_cka = np.zeros((n_pairs, nepochs))
        churn_vals = np.zeros((n_pairs, nepochs))
        min_max_normalized_churn_vals = np.zeros((n_pairs, nepochs))
        cohen_kappa_vals = np.zeros((n_pairs, nepochs))
        surrogate_churn_vals = np.zeros((n_pairs, nepochs))
        jsd_vals = np.zeros((n_pairs, nepochs))
        rsm_norm_vals = np.zeros((n_pairs, 4, nepochs)) 
        rsa_vals = np.zeros((n_pairs, nepochs))
        cka_vals = np.zeros((n_pairs, nepochs))
        distance_correlation_vals = np.zeros((n_pairs, nepochs))
        eos_vals = np.zeros((n_pairs, nepochs))
        gulp_vals = np.zeros((n_pairs, 4, nepochs))
        jaccard_similarity_vals = np.zeros((n_pairs, 2, 2, nepochs))
        hamilton_similarity_vals = np.zeros((n_pairs, 2, nepochs))
        rank_similarity_vals = np.zeros((n_pairs, 2, 2, nepochs))
        jac_rank_similarity_vals = np.zeros((n_pairs, 2, 2, nepochs))
        correlations = np.zeros((n_pairs, 2, nepochs)) # Store both correlation and p-value
        ensemble_changes = np.zeros((n_pairs, nepochs))
        logit_distances = np.zeros((n_pairs, nepochs))
        probability_distances = np.zeros((n_pairs, nepochs))
        procrustes_distances = np.zeros((n_pairs, nepochs))
        for epoch_idx in range(nepochs):
            for i, (idx1, idx2) in tqdm(enumerate(idxs)):
                logits1 = all_logits[idx1, :, :, epoch_idx]
                logits2 = all_logits[idx2, :, :, epoch_idx]
                p1 = all_probabilities[idx1, :, :, epoch_idx]
                p2 = all_probabilities[idx2, :, :, epoch_idx]
                logit_distances[i, epoch_idx] = np.linalg.norm(logits1 - logits2)
                probability_distances[i, epoch_idx] = np.linalg.norm(p1 - p2)
                procrustes_distances[i, epoch_idx] = procrustes_distance(logits1, logits2)
                logit_cka[i, epoch_idx] = cka(logits1, logits2)
                prob_cka[i, epoch_idx] = cka(p1, p2)
                churn_vals[i, epoch_idx] = churn(p1, p2)
                min_max_normalized_churn_vals[i, epoch_idx] = min_max_normalized_churn(p1, p2, y)
                cohen_kappa_vals[i, epoch_idx] = cohen_kappa(p1, p2, y)
                surrogate_churn_vals[i, epoch_idx] = surrogate_churn(p1, p2)
                jsd_vals[i, epoch_idx] = jsd(p1, p2)
                rsm_norm_vals[i,0, epoch_idx] = rsm_norm(logits1, logits2, mode='euclidean')
                rsm_norm_vals[i,1, epoch_idx] = rsm_norm(logits1, logits2, mode='cos')
                rsm_norm_vals[i,2, epoch_idx] = rsm_norm(logits1, logits2, mode='linear')
                rsm_norm_vals[i,3, epoch_idx] = rsm_norm(logits1, logits2, mode='pearson')
                rsa_vals[i, epoch_idx] = rsa(logits1, logits2)
                cka_vals[i, epoch_idx] = cka(logits1, logits2)
                distance_correlation_vals[i, epoch_idx] = distance_correlation(logits1, logits2)
                eos_vals[i, epoch_idx] = eos(logits1, logits2)
                gulp_vals[i,0, epoch_idx] = gulp(logits1, logits2, lam=0.001)
                gulp_vals[i,1, epoch_idx] = gulp(logits1, logits2, lam=0.01)
                gulp_vals[i,2, epoch_idx] = gulp(logits1, logits2, lam=0.1)
                gulp_vals[i,3, epoch_idx] = gulp(logits1, logits2, lam=1)
                jaccard_similarity_vals[i,0,0, epoch_idx] = jaccard_similarity(logits1, logits2, k=50, mode='euclidean')
                jaccard_similarity_vals[i,0,1, epoch_idx] = jaccard_similarity(logits1, logits2, k=50, mode='cos')
                jaccard_similarity_vals[i,1,0, epoch_idx] = jaccard_similarity(logits1, logits2, k=100, mode='euclidean')
                jaccard_similarity_vals[i,1,1, epoch_idx] = jaccard_similarity(logits1, logits2, k=100, mode='cos')
                hamilton_similarity_vals[i,0, epoch_idx] = hamilton_similarity(logits1, logits2, k=50)
                hamilton_similarity_vals[i,1, epoch_idx] = hamilton_similarity(logits1, logits2, k=100)
                rank_similarity_vals[i,0,1, epoch_idx] = rank_similarity(logits1, logits2, k=50, mode='cos')
                rank_similarity_vals[i,1,0, epoch_idx] = rank_similarity(logits1, logits2, k=100, mode='euclidean')
                rank_similarity_vals[i,1,1, epoch_idx] = rank_similarity(logits1, logits2, k=100, mode='cos')
                jac_rank_similarity_vals[i,0,0, epoch_idx] = jac_rank_similarity(logits1 , logits2 , k=50 , mode='euclidean')
                jac_rank_similarity_vals[i,0,1, epoch_idx] = jac_rank_similarity(logits1, logits2, k=50, mode='cos')
                jac_rank_similarity_vals[i,1,0, epoch_idx] = jac_rank_similarity(logits1, logits2, k=100, mode='euclidean')
                jac_rank_similarity_vals[i,1,1, epoch_idx] = jac_rank_similarity(logits1, logits2, k=100, mode='cos')
                correlations[i,0, epoch_idx] = prediction_correlation(p1, p2).statistic
                correlations[i,1, epoch_idx] = prediction_correlation(p1, p2).pvalue
                ensemble_changes[i, epoch_idx] = ensemble_change(p1, p2, y)
                logit_distances[i, epoch_idx] = l2_distance(logits1, logits2)
                probability_distances[i, epoch_idx] = l2_distance(p1, p2)
                procrustes_distances[i, epoch_idx] = procrustes_distance(logits1, logits2)
        np.savez(args.path + args.save_folder + f"function_space_similarities_{unc_idx}.npz", 
                logit_cka=logit_cka,
                prob_cka=prob_cka,
                churn=churn_vals,
                min_max_normalized_churn=min_max_normalized_churn_vals,
                cohen_kappa=cohen_kappa_vals,
                surrogate_churn=surrogate_churn_vals,
                jsd=jsd_vals,
                rsm_norm=rsm_norm_vals,
                rsa=rsa_vals,
                cka=cka_vals,
                distance_correlation=distance_correlation_vals,
                eos=eos_vals,
                gulp=gulp_vals,
                jaccard_similarity=jaccard_similarity_vals,
                hamilton_similarity=hamilton_similarity_vals,
                rank_similarity=rank_similarity_vals,
                jac_rank_similarity=jac_rank_similarity_vals,
                correlations=correlations,
                ensemble_changes=ensemble_changes,
                logit_distances=logit_distances,
                probability_distances=probability_distances,
                procrustes_distances=procrustes_distances)