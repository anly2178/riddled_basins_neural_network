import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import re
from scipy.optimize import curve_fit
from dnn_main import find_zero_neurons, find_matching_neurons
import os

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

def plot_uncertainty(uncertainty, N, epochs, path, folder, ltfile, symmetry, 
                     range_idxs=None, ncpus_per_unc=None, keys=None, gpu=False, 
                     include_level=2, agreement_threshold=None):
    """
    uncertainty: array of uncertainty values
    N: number of PAIRS for each CPU or list of number of pairs for each key for GPU
    epochs: list of epochs to plot
    path: path to results
    folder: folder within path where results are stored
    ltfile: filename of long_vecs and trans_vecs
    symmetry: "sign" or "perm", whether to consider sign or permutation symmetry when determining the target destination
    range_idxs: tuple of (min, max) uncertainty indexes to plot, if None, plot all
    ncpus_per_unc: number of CPUs used for each uncertainty level (only for CPU results)
    keys: list of keys (only for GPU results)
    gpu: True or False, whether the results are from GPU
    include_level: level of inclusion for agreement threshold
    agreement_threshold: threshold for agreement
    threshold: proximity threshold
    """
    
    def power_law(x, a, b):
        return a * np.power(x, b)
    def linear(x, m, c):
        return m * x + c
    
    if gpu:
        assert keys is not None, "Keys must be provided for GPU results"
        Ps, P_errs, log_derivs, log_derivs_errs = get_uncertainty_gpu(uncertainty, N, epochs, path, folder, ltfile, keys, symmetry=symmetry, include_level=include_level, agreement_threshold=agreement_threshold)
    elif not gpu:
        assert ncpus_per_unc is not None, "Number of CPUs per uncertainty level must be provided for CPU results"
        Ps, P_errs, log_derivs, log_derivs_errs = get_uncertainty_cpu(uncertainty, N, epochs, path, folder, ltfile, ncpus_per_unc, symmetry=symmetry, include_level=include_level, agreement_threshold=agreement_threshold)
    # log_derivs, log_derivs_errs = get_log_derivative(Ps, P_errs, uncertainty, epochs, seeds=10000)
    
    # Plot
    for epoch_idx, epoch in enumerate(epochs):
        print(epoch_idx, epoch, epochs)
        fig, axs = plt.subplots(1,2)
        fig.set_size_inches(3, 1.25)
        idxs = np.arange(len(uncertainty))
        if range_idxs is not None:
            idxs = idxs[(idxs >= range_idxs[0]) & (idxs < range_idxs[1])]
        popt, pcov = curve_fit(power_law, uncertainty[idxs], Ps[idxs, epoch_idx], sigma=P_errs[idxs, epoch_idx], absolute_sigma=True)
        a_fit, b_fit = popt
        perr = np.sqrt(np.diag(pcov))
        a_err, b_err = perr
        print(b_fit)
        print(b_err)
    
        # Uncertainty exponent
        ax = axs[0]
        if range_idxs is None:
            range_idxs = (0, len(uncertainty))
        ax.errorbar(uncertainty[range_idxs[0]:range_idxs[1]], Ps[range_idxs[0]:range_idxs[1], epoch_idx], yerr=1.96*P_errs[range_idxs[0]:range_idxs[1], epoch_idx], fmt='o', color='#377eb8', label=f'CPU, epoch {epoch}', markersize=2) # 95% CI
        ax.plot(uncertainty[idxs], power_law(uncertainty[idxs], *popt), '-', color='#377eb8')
        print("To improve predictability by just 1%, need a reduction of uncertainty by a factor of", 0.99**(1/b_fit))
        ax.set_ylabel(r'$f(\varepsilon)$', fontsize=6)
        # ax.set_yticks([0.4, 0.45, 0.5, 0.55])
        
        # Logarithmic derivative
        ax = axs[1]
        dlog_Ps_dlog_unc = log_derivs[:, epoch_idx]
        dlog_errs = log_derivs_errs[:, epoch_idx]
        popt, pcov = curve_fit(linear, np.log(uncertainty[idxs]), dlog_Ps_dlog_unc[idxs], sigma=dlog_errs[idxs], absolute_sigma=True)
        ax.plot(uncertainty[idxs], linear(np.log(uncertainty[idxs]), *popt), '-', color='#377eb8')
        ax.errorbar(uncertainty[range_idxs[0]:range_idxs[1]], dlog_Ps_dlog_unc[range_idxs[0]:range_idxs[1]], yerr=dlog_errs[range_idxs[0]:range_idxs[1]], fmt='o', color='#377eb8', label=f'Log derivative, epoch {epoch}', markersize=2)
        ax.set_ylabel(r'$d\log f(\varepsilon)/d\log\varepsilon$', fontsize=6)

        for ax in axs:
            ax.set_xscale('log')
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.set_xlabel(r'$\varepsilon$', fontsize=6)
            ax.tick_params(axis='both', which='major', labelsize=6)
            ax.set_xticks([1e-14, 1e-10, 1e-6])
            # ax.legend(frameon=False, fontsize=6, loc='upper right')

        plt.tight_layout()
        plt.savefig(path + folder + f'uncertainty_exponent_{epoch}.pdf')
        plt.show()
    
def get_uncertainty_gpu(uncertainty, Ns, epochs, path, folder, ltfile, keys, symmetry="sign", include_level=2, agreement_threshold=None):
    long_vec = np.load(path + ltfile)["long_vecs"][0,:]
    if "bias_True" in path:
        bias = True
    else:    
        bias = False
    if symmetry == "sign":
        target = find_zero_neurons(long_vec, bias=bias, threshold=0)
    elif symmetry == "perm":
        target = find_matching_neurons(long_vec, bias=bias, threshold=0)
    seeds = 10000
    all_agreements = []
    bootstrap_results = np.zeros((seeds, len(uncertainty), len(epochs))) # For storing bootstrap samples
    for unc_idx in range(len(uncertainty)): 
        in_target_all = np.zeros((2 * sum(Ns), len(epochs)))
        agreements = []
        for key_idx, key in enumerate(keys):
            data = np.load(path + folder + f"destinations_{key}_checkpoint_{unc_idx+1}.npz")
            destinations = data["destinations"]
            if len(destinations.shape) == 2:
                destinations = destinations[:, :, np.newaxis]
            destinations = destinations.astype(bool)
            agreement = (destinations == target[np.newaxis, :, np.newaxis]).mean(axis=1)
            agreements.append(agreement)
            if include_level == 0: # Exact match (excluding subspaces)
                destinations = (destinations==target[np.newaxis, :, np.newaxis]).all(axis=1)
            elif include_level == 1: # Approximate match
                if agreement_threshold is not None:
                    destinations = agreement >= agreement_threshold
                elif agreement_threshold is None: 
                    # Apply dynamic threshold.
                    # Whether initialization converges to the same invariant subspace
                    # would depend on how far it initially started from the target, 
                    # and how long it has trained for. We account for both factors. 
                    agreement_threshold = np.mean(agreement, axis=0)
                    destinations = agreement >= agreement_threshold[None,:]
                    agreement_threshold = None # Reset
            elif include_level == 2: # Exact match (including subspaces)
                assert (~target).all() == False, "Target does not specify an invariant subspace: [False, ..., False]"
                destinations = (~target[np.newaxis, :, np.newaxis] | destinations).all(axis=1)
            elif include_level == 3: # Any matching neurons
                destinations = (destinations & target[np.newaxis, :, np.newaxis]).any(axis=1)
            in_target_all[2*sum(Ns[:key_idx]):2*sum(Ns[:key_idx+1]), :] = destinations
        agreements = np.concatenate(agreements, axis=0)
        all_agreements.append(agreements)
        # Bootstrap
        for seed in range(seeds):
            np.random.seed(seed)
            for epoch_idx in range(len(epochs)):
                in_target_all_epoch = in_target_all[:,epoch_idx]
                # Randomly split the data into two groups
                sample = np.random.choice(in_target_all_epoch, size=(2, len(in_target_all_epoch)//2), replace=True)
                # Calculate the proportion of samples that are not the same
                not_same = np.where(sample[0,:] != sample[1,:], 1, 0)
                P_val = np.mean(not_same)
                bootstrap_results[seed, unc_idx, epoch_idx] = P_val
    all_agreements = np.concatenate(all_agreements, axis=0)
    np.save(os.path.join(path, folder, "all_agreements.npy"), all_agreements)
    Ps = bootstrap_results.mean(axis=0)
    P_errs = bootstrap_results.std(axis=0)
    # Add small constant to avoid log(0)
    log_derivs = np.gradient(np.log(bootstrap_results + 1e-10), np.log(uncertainty), axis=1)
    return Ps, P_errs, log_derivs.mean(axis=0), log_derivs.std(axis=0)

        
def get_uncertainty_cpu(uncertainty, N, epochs, path, folder, ltfile, cpus_per_unc, symmetry="sign", include_level=2, agreement_threshold=None):
    long_vec = np.load(path + ltfile)["long_vecs"][0,:]
    if "bias_True" in path:
        bias = True
    else:    
        bias = False
    if symmetry == "sign":
        target = find_zero_neurons(long_vec, bias=bias, threshold=0)
    elif symmetry == "perm":
        target = find_matching_neurons(long_vec, bias=bias, threshold=0)
    seeds = 10000
    all_agreements = []
    bootstrap_results = np.zeros((seeds, len(uncertainty), len(epochs))) # For storing bootstrap samples
    for unc_idx in range(len(uncertainty)):
        agreements = []
        in_target_all = []
        keys = np.arange(unc_idx * cpus_per_unc, (unc_idx + 1) * cpus_per_unc, dtype=int)
        for key_idx, key in enumerate(keys):
            # Find largest checkpoint
            checkpoint = find_highest_checkpoint(path + folder, key)
            if checkpoint != 2*N:
                print(f"Index {key} is incomplete. Highest checkpoint is {checkpoint}.")
                if checkpoint == 0:
                    continue
            data = np.load(path + folder + f"destinations_{key}_checkpoint_{checkpoint}.npz")
            if "destinations" not in data:
                states = data["states"]
                destinations = []
                for i in range(states.shape[0]):
                    dests = []
                    for j in range(states.shape[2]):
                        if symmetry == 'sign':
                            bool_array = find_zero_neurons(states[i, :, j], net='vgg12', threshold=1e-2, bias=bias, dataset="mnist")
                        elif symmetry == 'perm':
                            bool_array = find_matching_neurons(states[i, :, j], net='vgg12', threshold=1e-2, bias=bias, dataset="mnist")
                        dests.append(bool_array)
                    dests = np.stack(dests, axis=-1)
                    destinations.append(dests)
                destinations = np.stack(destinations, axis=0)
                # Save destinations for future use
                np.savez(path + folder + f"destinations_{key}_checkpoint_{checkpoint}.npz", destinations=destinations, states=states)
            else:
                destinations = data["destinations"]
                if len(destinations.shape) == 2:
                    destinations = destinations[:, :, np.newaxis]
            destinations = destinations[:checkpoint, :, :len(epochs)].astype(bool)
            agreement = (destinations == target[np.newaxis, :, np.newaxis]).mean(axis=1)
            agreements.append(agreement)
            if include_level == 0: # Exact match (excluding subspaces)
                destinations = (destinations==target[np.newaxis, :, np.newaxis]).all(axis=1)
            elif include_level == 1: # Approximate match
                if agreement_threshold is not None:
                    destinations = agreement >= agreement_threshold
                elif agreement_threshold is None: 
                    # Apply dynamic threshold.
                    # Whether initialization converges to the same invariant subspace
                    # would depend on how far it initially started from the target, 
                    # and how long it has trained for. We account for both factors. 
                    agreement_threshold = np.mean(agreement, axis=0)
                    destinations = agreement >= agreement_threshold[None,:]
                    agreement_threshold = None # Reset
            elif include_level == 2: # Exact match (including subspaces)
                assert (~target).all() == False, "Target does not specify an invariant subspace: [False, ..., False]"
                destinations = (~target[np.newaxis, :, np.newaxis] | destinations).all(axis=1)
            elif include_level == 3: # Any matching neurons
                destinations = (destinations & target[np.newaxis, :, np.newaxis]).any(axis=1)
            in_target_all.append(destinations)
        agreements = np.concatenate(agreements, axis=0)
        all_agreements.append(agreements)
        in_target_all = np.concatenate(in_target_all, axis=0)
        # Bootstrap
        for seed in range(seeds):
            np.random.seed(seed)
            for epoch_idx in range(len(epochs)):
                in_target_all_epoch = in_target_all[:, epoch_idx]
                # Randomly split the data into two groups
                sample = np.random.choice(in_target_all_epoch, size=(2, len(in_target_all_epoch)//2), replace=True)
                # Calculate the proportion of samples that are not the same
                not_same = np.where(sample[0,:] != sample[1,:], 1, 0)
                P_val = np.mean(not_same)
                bootstrap_results[seed, unc_idx, epoch_idx] = P_val
    all_agreements = np.concatenate(all_agreements, axis=0)
    np.save(os.path.join(path, folder, "all_agreements.npy"), all_agreements)
    Ps = bootstrap_results.mean(axis=0)
    P_errs = bootstrap_results.std(axis=0)
    # Add small constant to avoid log(0)
    log_derivs = np.gradient(np.log(bootstrap_results + 1e-10), np.log(uncertainty), axis=1)
    return Ps, P_errs, log_derivs.mean(axis=0), log_derivs.std(axis=0)


if __name__ == "__main__":
    # Original
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=50, epochs=[20,25,30,35,40], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/", 
                                         folder="exponent_cpu/", ltfile="ltvecs.npz", symmetry="sign", ncpus_per_unc=10, keys=None, gpu=False) 
    
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=25, epochs=[20,25,30,35,40], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/", 
                                         folder="exponent_cpu_0.001/", ltfile="ltvecs.npz", symmetry="sign", ncpus_per_unc=10, keys=None, gpu=False) 
    
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=[125,125], epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/", 
                                         folder="exponent_2/", ltfile="ltvecs_2.npz", symmetry="sign", ncpus_per_unc=None, keys=[0,1], gpu=True) 
    
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=25, epochs=[20,25,30,35,40], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/", 
                                         folder="exponent_cpu_2/", ltfile="ltvecs_2.npz", symmetry="sign", ncpus_per_unc=10, keys=None, gpu=False) 
    
    # Relu
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=[25,75,75,75], epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/", 
                                         folder="exponent/", ltfile="ltvecs.npz", symmetry="sign", range_idxs=(1,10), ncpus_per_unc=None, keys=[0,1,2,3], gpu=True) 
    
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=[125,125], epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/", 
                                         folder="exponent_0.001/", ltfile="ltvecs.npz", symmetry="sign", range_idxs=None, ncpus_per_unc=None, keys=[0,1], gpu=True) 
    
    # No label noise
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=25, epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/", 
                                         folder="exponent_cpu/", ltfile="ltvecs.npz", symmetry="perm", ncpus_per_unc=10, keys=None, gpu=False)
    plot_uncertainty(uncertainty=np.logspace(-10, -5, 10), N=[125,125], epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/", 
                                         folder="exponent/", ltfile="ltvecs.npz", symmetry="perm", ncpus_per_unc=None, keys=[0,1], gpu=True)
    
    # No label noise
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=25, epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/", 
                                         folder="exponent_cpu_0.01/", ltfile="ltvecs.npz", symmetry="perm", ncpus_per_unc=10, keys=None, gpu=False,
                                         include_level=1, agreement_threshold=None)
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=25, epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/", 
                                         folder="exponent_cpu_0.001/", ltfile="ltvecs.npz", symmetry="perm", ncpus_per_unc=10, keys=None, gpu=False)
    
    # Bias
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=[125,125], epochs=[20,25,30], 
                                         path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/", 
                                         folder="exponent/", ltfile="ltvecs.npz", symmetry="sign", ncpus_per_unc=None, keys=[0,1], gpu=True)
    plot_uncertainty(uncertainty=np.logspace(-14, -5, 10), N=75, epochs=[30,], 
                                         path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/", 
                                         folder="exponent_cpu_0.001/", ltfile="ltvecs.npz", symmetry="sign", ncpus_per_unc=3, keys=[0,1], gpu=False)