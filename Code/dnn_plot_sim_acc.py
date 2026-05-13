import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from riddled_basins.dnn_utils.helpers import load_tensorboard_as_numpy
# Plot average similarity vs average accuracy for all experimental configurations

folders = ["resnet9adamw", "vgg12fullbatch", "vgg12l1", "resnet9gelu", "bert"] # Add BERT when finished
paths = [os.path.join("Results2/dnn/", f) for f in folders]
paths += ["Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5", # Original
        "Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5", # Relu
        "Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5", # With bias
        "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0", # No label noise
        ]
regimes = ['', '_NR']
eps_idxs = [0,1,2,0,0,0,0,0,4] # Stay in clear riddling scaling to avoid floating point issues
eps_idx_NR = [0,0,0,0,0,0,0,0,0]
if os.path.exists("Results2/similarity_vs_accuracy.pkl"):
    with open("Results2/similarity_vs_accuracy.pkl", "rb") as f:
        all_results = pickle.load(f)
        plot_keys = all_results["plot_keys"]
else:
    plot_keys = []
    # Load results
    all_results = {}
    keys = ['logit_cka', 'prob_cka', 'churn', 'min_max_normalized_churn', 'cohen_kappa', 'surrogate_churn', 
            'jsd', 'rsm_norm', 'rsa', 'cka', 'distance_correlation', 'eos', 'gulp', 'jaccard_similarity', 
            'hamilton_similarity', 'rank_similarity', 'jac_rank_similarity', 'correlations', 'ensemble_changes', 
            'logit_distances', 'probability_distances', 'procrustes_distances']
    for path in paths:
        results = {}
        for regime in regimes:
            if regime == "_NR":
                eps_idx = 0
            else:
                eps_idx = eps_idxs[paths.index(path)]
            if "Results2/" in path: # New codebase:
                if "bert" in path and regime == "_NR":
                    inits = os.listdir(os.path.join(path, f"experiments/uncertainty{regime}_1/epsilon_{eps_idx}/logs/"))
                else:
                    # Get average test error among nearby initializations
                    inits = os.listdir(os.path.join(path, f"experiments/uncertainty{regime}/epsilon_{eps_idx}/logs/"))
                inits = [init for init in inits if not init.startswith('.')] # Remove hidden files
                errs = []
                for init in inits:
                    if "bert" in path and regime == "_NR":
                        log_folder = f"experiments/uncertainty{regime}_1/epsilon_{eps_idx}/logs/{init}/"
                    else:
                        log_folder = f"experiments/uncertainty{regime}/epsilon_{eps_idx}/logs/{init}/"
                    log = load_tensorboard_as_numpy(os.path.join(path, log_folder))
                    # Get final test error
                    eval_accs = log[f'eval/acc/model_0'][1]
                    errs.append(1 - eval_accs[-1]) 
                results['error_mean' + regime] = np.mean(errs)
                results['error_median' + regime] = np.median(errs)
                results['error_lower' + regime] = np.median(errs) - np.percentile(errs, 2.5)
                results['error_upper' + regime] = np.percentile(errs, 97.5) - np.median(errs)
                results['error_std' + regime] = np.std(errs)
                # Get average of each measure among nearby initializations
                if "bert" in path and regime == "_NR":
                    all_vals = np.load(os.path.join(path, f"experiments/fspace{regime}_1/epsilon_{eps_idx}.npz"))
                else:
                    all_vals = np.load(os.path.join(path, f"experiments/fspace{regime}/epsilon_{eps_idx}.npz"))
            else: # Old codebase
                # Get average test error among nearby initializations
                all_accs = np.load(os.path.join(path, f"all_accuracies{regime}.npy"))
                errs = 1 - all_accs[0, :, -1]
                results['error_mean' + regime] = np.mean(errs)
                results['error_median' + regime] = np.median(errs)
                results['error_lower' + regime] = np.median(errs) - np.percentile(errs, 2.5)
                results['error_upper' + regime] = np.percentile(errs, 97.5) - np.median(errs)
                results['error_std' + regime] = np.std(errs)
                # Get average of each measure among nearby initializations
                all_vals = np.load(os.path.join(path, f"fspace{regime}/function_space_similarities_{eps_idx}.npz"))
            for key in keys:
                if key in ['correlations', 'rsm_norm', 'gulp', 'hamilton_similarity']:
                    vals = all_vals[key]
                    for i in range(vals.shape[1]):
                        results[key + f"_{i}_mean{regime}"] = np.nanmean(vals[:, i, -1])
                        results[key + f"_{i}_median{regime}"] = np.nanmedian(vals[:, i, -1])
                        results[key + f"_{i}_lower{regime}"] = np.nanmedian(vals[:, i, -1]) - np.nanpercentile(vals[:, i, -1], 2.5)
                        results[key + f"_{i}_upper{regime}"] = np.nanpercentile(vals[:, i, -1], 97.5) - np.nanmedian(vals[:, i, -1])
                        results[key + f"_{i}_std{regime}"] = np.nanstd(vals[:, i, -1])
                        plot_keys.append(key + f"_{i}")
                elif key in ['jaccard_similarity', 'rank_similarity', 'jac_rank_similarity']:
                    vals = all_vals[key]
                    for i in range(vals.shape[1]):
                        for j in range(vals.shape[2]):
                            results[key + f"_{i}_{j}_mean{regime}"] = np.nanmean(vals[:, i, j, -1])
                            results[key + f"_{i}_{j}_median{regime}"] = np.nanmedian(vals[:, i, j, -1])
                            results[key + f"_{i}_{j}_lower{regime}"] = np.nanmedian(vals[:, i, j, -1]) - np.nanpercentile(vals[:, i, j, -1], 2.5)
                            results[key + f"_{i}_{j}_upper{regime}"] = np.nanpercentile(vals[:, i, j, -1], 97.5) - np.nanmedian(vals[:, i, j, -1])
                            results[key + f"_{i}_{j}_std{regime}"] = np.nanstd(vals[:, i, j, -1])
                            plot_keys.append(key + f"_{i}_{j}")
                else:
                    vals = all_vals[key]
                    results[key + "_mean" + regime] = np.nanmean(vals[:, -1])
                    results[key + "_median" + regime] = np.nanmedian(vals[:, -1])
                    results[key + "_lower" + regime] = np.nanmedian(vals[:, -1]) - np.nanpercentile(vals[:, -1], 2.5)
                    results[key + "_upper" + regime] = np.nanpercentile(vals[:, -1], 97.5) - np.nanmedian(vals[:, -1])
                    results[key + "_std" + regime] = np.nanstd(vals[:, -1])
                    plot_keys.append(key)
        all_results[path] = results
        
    all_results["plot_keys"] = plot_keys
    # Save results
    with open("Results2/similarity_vs_accuracy.pkl", "wb") as f:
        pickle.dump(all_results, f)

# Linear function
def linear(x, m, c):
    return m * x + c
# Plot
regimes = ['', '_NR']
labels = ['Riddling', 'No riddling'] # Manually add labels
colors = ['#377eb8', '#e41a1c']
for key in plot_keys:
    if key in []: # Manually remove keys we don't want to plot
        continue 
    fig, ax = plt.subplots(figsize=(3,3))
    for regime, color in zip(regimes, colors):
        x = []
        x_err = []
        y = []
        y_err = []
        for path in paths:
            results = all_results[path]
            x.append(results['error_median' + regime])
            x_err.append([[results['error_lower' + regime], results['error_upper' + regime]]])
            y.append(results[key + "_median" + regime])
            y_err.append([[results[key + "_lower" + regime], results[key + "_upper" + regime]]])
        x_err = np.array(x_err).squeeze().T
        y_err = np.array(y_err).squeeze().T
        ax.errorbar(x, y, xerr=x_err, yerr=y_err, fmt='o', label=key, color=color)
    ax.set_xlim([0,0.2])
    ax.legend()
    ax.set_xlabel("Test error")
    ax.set_ylabel(key)
    plt.tight_layout()
    plt.savefig(os.path.join("Results2/", f"similarity_vs_accuracy_{key}.png"))