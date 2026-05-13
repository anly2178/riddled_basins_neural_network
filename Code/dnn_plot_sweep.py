import numpy as np
import matplotlib.pyplot as plt
import re
import os

# Set fonts to size 8
plt.rcParams.update({'font.size': 8})

def plot_sweep(lrs, seeds, path, results_path):
    min_train_losses = np.zeros((len(lrs), seeds))
    min_test_errors = np.zeros((len(lrs), seeds))
    train_conv_rates = np.zeros((len(lrs), seeds))
    test_conv_rates = np.zeros((len(lrs), seeds))
    for lr_idx, lr in enumerate(lrs):
        train_losses = []
        test_errors = []
        for seed in range(123, seeds+123):
            path = re.sub(r'lr_[^_]+', f'lr_{lr}', path)
            path = re.sub(r'seed_[^_]+', f'seed_{seed}', path)
            if not os.path.exists(path):
                print(f"No results for lr={lr}, seed={seed}")
            else:
                data = np.load(os.path.join(path, "learning_curves.npz"))
                train_losses.append(data['train_losses'])
                test_errors.append(1-data['test_accuracies'])
        train_losses = np.stack(train_losses)
        test_errors = np.stack(test_errors)
        min_train_losses[lr_idx] = np.min(train_losses, axis=1)
        min_test_errors[lr_idx] = np.min(test_errors, axis=1)
        train_conv_rates[lr_idx] = np.sum(1/train_losses, axis=1)
        test_conv_rates[lr_idx] = np.sum(1/test_errors, axis=1)
    Ys = [min_train_losses, min_test_errors, train_conv_rates, test_conv_rates]
    ylabels = ['Training loss', 'Testing error', 'Loss convergence rate', 'Error convergence rate']
    # Save raw data
    np.savez(os.path.join(results_path, "lr_sweep_data.npz"), lrs=lrs, 
             min_train_losses=min_train_losses, min_test_errors=min_test_errors, 
             train_conv_rates=train_conv_rates, test_conv_rates=test_conv_rates)
    fig, axs = plt.subplots(2,2)
    fig.set_size_inches(4.5, 3)
    for i, (Y, ylabel) in enumerate(zip(Ys, ylabels)):
        row = i // 2
        col = i % 2
        ax = axs[row, col]
        Y_mean = Y.mean(axis=1)
        Y_upper = Y.max(axis=1)
        Y_lower = Y.min(axis=1)
        Y_err = np.stack([Y_mean - Y_lower, Y_upper - Y_mean], axis=1)
        ax.errorbar(lrs, Y_mean, yerr=Y_err.T, color='k', marker='o', markersize=4, linestyle='none')
        ax.set_xscale('log')
        ax.set_xlabel('Learning rate')
        ax.set_ylabel(ylabel)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.minorticks_off()
    axs[0,0].set_yscale('log')
    axs[0,1].set_yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, "lr_sweep.pdf"))

if __name__ == "__main__":
    # Relu
    plot_sweep(lrs=np.logspace(-3, 0, 10), 
               seeds=5, 
               path="Results/dnn/vgg12_mnist_sgd_l2_relu_batch_size_128_lr_0.01_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_123_label_noise_0.5/",
               results_path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/")
    
    # No label noise
    plot_sweep(lrs=np.logspace(-3, 0, 10), 
               seeds=5, 
               path="Results/dnn/vgg12_mnist_sgd_l2_tanh_batch_size_128_lr_1.0_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_127/",
               results_path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/")
    
    # Bias
    plot_sweep(lrs=np.logspace(-3, 0, 10), 
               seeds=5, 
               path="Results/dnn/vgg12_mnist_sgd_l2_tanh_batch_size_128_lr_1.0_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_124_label_noise_0.5/",
               results_path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/")