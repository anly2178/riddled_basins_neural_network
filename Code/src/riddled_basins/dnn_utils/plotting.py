## Standard libraries
import os
from typing import Any
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from copy import deepcopy
from scipy.optimize import curve_fit

## Riddling library
from .training import load_classifier
from .helpers import load_tensorboard_as_numpy

## Tensorflow
import tensorflow as tf

## JAX
import jax

## Flax
import flax.linen as nn

## Orbax
import orbax.checkpoint as ocp

#-----------------------------Plotter class-----------------------------#
class PlotterModule:
    def __init__(self,
                model_class : nn.Module,
                model_hparams : dict,
                optimizer_name : str,
                optimizer_hparams : dict,
                logger_hparams: dict,
                checkpointer_hparams: dict,
                exmp_imgs : Any,
                epoch : int,
                plot_path: str,
                label_smoothing=0,
                regularisation='l2',
                model=None,
                interval_unit='epoch'):
        """
        Module for summarizing all training functionalities.

        Inputs:
            model_class - Class implementing the neural network
            model_hparams - Hyperparameters of the model, used as input to model constructor
            optimizer_name - String of the optimizer name, supporting ['sgd', 'adam', 'adamw']
            optimizer_hparams - Hyperparameters of the optimizer, including learning rate as 'lr'
            logger_hparams - Hyperparameters for logging, including interval and path
            checkpointer_hparams - Hyperparameters for checkpointing, including interval and path
            exmp_imgs - Example imgs, used as input to initialize the model
            epoch - Epoch of the checkpoint to load for the model
            plot_path - Path to save plots
            label_smoothing - Label smoothing value to use in the loss function
            regularisation - Regularisation type to use: 'l1' or 'l2'
            model - Optionally, a pre-initialized model can be passed in. If provided, model_hparams will be ignored.
            interval_unit - Whether to log at 'step' or 'epoch' intervals 
        """
        self.trainer = load_classifier(model_class,
                            model_hparams,
                            optimizer_name,
                            optimizer_hparams,
                            logger_hparams,
                            checkpointer_hparams,
                            exmp_imgs,
                            epoch=epoch,
                            label_smoothing=label_smoothing,
                            regularisation=regularisation,
                            model=model,
                            interval_unit=interval_unit)
        self.log_dir = logger_hparams["log_path"]
        self.plot_path = plot_path
        if not os.path.exists(self.plot_path):
            os.makedirs(self.plot_path)

    def plot_learning_curves(self):
        log = load_tensorboard_as_numpy(self.log_dir)
        try:
            # New version
            train_steps = log[f'train/loss/model_0'][0]
            train_losses = log[f'train/loss/model_0'][1]
            eval_steps = log[f'eval/acc/model_0'][0]
            eval_accs = log[f'eval/acc/model_0'][1]
            # If has both new and old version, which means training restarted after new version implemented,
            # then prepend old version to new version
            if 'train/loss/model_0/' in log:
                train_steps = np.concatenate([log[f'train/loss/model_0/'][0], train_steps])
                train_losses = np.concatenate([log[f'train/loss/model_0/'][1], train_losses])
        except KeyError:
            # Check if old version
            if 'train/loss/model_0/' in log:
                print(f"Warning: 'train/loss/model_0' not found in log, but 'train/loss/model_0/' found. \
                    This was due to an earlier bug. ")
                # model_steps = log['train/loss'][0]
                # model_losses = log['train/loss'][1]
                # model_accs = log['eval/acc'][1]
                train_steps = log[f'train/loss/model_0/'][0]
                train_losses = log[f'train/loss/model_0/'][1]
                eval_steps = log[f'eval/acc/model_0/'][0]
                eval_accs = log[f'eval/acc/model_0'][1]
            else:
                raise KeyError(f"'train/loss/model_0' not found in log for {self.log_dir}.")
        # Plot training and test accuracy curves
        plt.close('all')
        fig, axs = plt.subplots(1, 2, figsize=(7, 3))
        # Training loss
        axs[0].plot(train_steps, train_losses)
        axs[0].set_xlabel('Epoch')
        axs[0].set_ylabel('Training loss')
        # Test accuracy
        axs[1].plot(eval_steps, eval_accs)
        axs[1].set_xlabel('Epoch')
        axs[1].set_ylabel('Testing accuracy')
        plt.tight_layout()
        plt.savefig(os.path.join(self.plot_path, f"learning_curves.png"), dpi=300)
        
    def plot_similarity(self, normalize=False, threshold=0.001, max_neurons=128, absolute_threshold=False):
        """ Plot similarity matrices (parameter space).
            normalize - Whether to normalize distances by the norms of the neurons, i.e. plot 2 * ||w_i -/+ w_j||^2 / (||w_i||^2 + ||w_j||^2)
            threshold - Determines the threshold below which we print neuron pair and distance. 
            max_neurons - Maximum number of neurons in a layer to plot, to limit memory consumption
            absolute_threshold - If True, threshold is threshold. If False, threshold is threshold * mean in layer.
        """
        def similarity_helper(layer_type, layer_num):
            if layer_num is None:
                layer_key = layer_type
            else:
                layer_key = f"{layer_type}_{layer_num}"
            try:
                neurons = self.trainer.get_neurons_in_layer(layer_key)
            except KeyError:
                raise KeyError(f"Layer {layer_key} not found in model parameters.")
            if neurons.shape[0] > max_neurons:
                print(f"To limit memory consumption, only layers with <= {max_neurons} neurons are plotted.")
                print(f"Layer {layer_key} has {neurons.shape[0]} neurons, skipping.")
                return
            norms = np.sum(neurons**2, axis=-1)
            D_minus = np.sqrt(np.maximum(norms[:, None] + norms[None, :] - 2 * neurons @ neurons.T, 0))
            # Force zero diagonal
            D_minus[np.diag_indices_from(D_minus)] = 0
            if normalize:
                D_minus = 2 * D_minus**2 / (norms[:, None] + norms[None, :])
            if (self.trainer.model_class.act_fn == nn.tanh and (not self.trainer.model_class.has_batchnorm)) or (layer_type in ['V', 'pooler']):
                # If activation is not odd, or batch normalization is present, P_- invariant subspace does not exist
                D_plus = np.sqrt(np.maximum(norms[:, None] + norms[None, :] + 2 * neurons @ neurons.T, 0))
                # Force zero diagonal
                D_plus[np.diag_indices_from(D_plus)] = 0
                if normalize:
                    D_plus = 2 * D_plus**2 / (norms[:, None] + norms[None, :])
                Ds = [D_minus, D_plus]
                D_signs = ['-', '+']
            else:
                Ds = [D_minus]
                D_signs = ['-']
            # Plot; print D below threshold and corresponding indices
            plt.close('all')
            fig, axs = plt.subplots(1, len(Ds), figsize=(3.5*len(Ds), 3))
            if len(Ds) == 1:
                axs = [axs]
            for plot_idx, (D, D_sign) in enumerate(zip(Ds, D_signs)):
                mean_D = np.mean(D[np.triu(np.ones_like(D), k=1).astype(bool)]) # Ignore diagonal
                threshold_val = threshold if absolute_threshold else threshold * mean_D
                idxs = np.where(D <= threshold_val)
                for i in range(len(idxs[0])):
                    idx_i = idxs[0][i]
                    idx_j = idxs[1][i]
                    if idx_i >= idx_j:
                        continue
                    print(rf"{layer_type} layer {layer_num}: $P_{{{idx_i},{idx_j}}}$; $\Vert w_{{{idx_i}}} {D_sign} w_{{{idx_j}}} \Vert$ = {D[idx_i, idx_j]}")
                ax = axs[plot_idx]
                im = ax.imshow(D)
                ax.set_title(rf"{layer_type} layer {layer_num} - $\Vert w_i {D_sign} w_j \Vert$")
                divider = make_axes_locatable(ax)
                cax = divider.append_axes('right', size='5%', pad=0.05)
                fig.colorbar(im, cax=cax, orientation='vertical')
            plt.tight_layout()
            plt.savefig(os.path.join(self.plot_path, f"{layer_key}_similarity_normalize={normalize}.pdf"), dpi=300)
            
        if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
            for layer_num in range(12):
                for layer_type in ["QK", "V", "O", "FF1", "FF2"]:
                    similarity_helper(layer_type=layer_type, layer_num=layer_num)
            similarity_helper(layer_type="pooler", layer_num=None)
            similarity_helper(layer_type="classifier", layer_num=None)
        else:
            for layer_type in ['Conv', 'Dense']:
                layer_num = 0
                while True:
                    try:
                        similarity_helper(layer_type=layer_type, layer_num=layer_num)
                        layer_num += 1
                    except KeyError:
                        break
                
    def plot_norms(self, threshold=0.001, absolute_threshold=False):
        """ Plot neuron norms for each layer. 
            threshold - Print neuron indices and norms for neurons with norm below threshold * mean in same layer.
            absolute_threshold - If True, threshold is threshold. If False, threshold is threshold * mean in layer.
        """
        def norm_helper(layer_type, layer_num):
            if layer_num is None:
                layer_key = layer_type
            else:
                layer_key = f"{layer_type}_{layer_num}"
            try:
                neurons = self.trainer.get_neurons_in_layer(layer_key)
            except KeyError:
                raise KeyError(f"Layer {layer_key} not found in model parameters.")
            norms = np.linalg.norm(neurons, axis=-1)
            plt.close('all')
            plt.semilogy(norms, '-o')
            plt.xlabel('Index')
            plt.ylabel('Norm')
            plt.title(f'{layer_key} neuron norms')
            plt.tight_layout()
            plt.savefig(os.path.join(self.plot_path, f"{layer_key}_norms.png"), dpi=300)
            for idx, norm in enumerate(norms):
                threshold_val = threshold if absolute_threshold else threshold * np.mean(norms)
                if norm <= threshold_val:
                    print(rf"{layer_key} neuron {idx}: $\Vert w_{{{idx}}} \Vert$ = {norm}")
                    
        if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
            for layer_num in range(12):
                for layer_type in ["QK", "V", "FF1"]:
                    norm_helper(layer_type=layer_type, layer_num=layer_num)
            norm_helper(layer_type="pooler", layer_num=None)
            norm_helper(layer_type="classifier", layer_num=None)
        else:
            for layer_type in ['Conv', 'Dense']:
                layer_num = 0
                while True:
                    try:
                        norm_helper(layer_type=layer_type, layer_num=layer_num)
                        layer_num += 1
                    except KeyError:
                        break
        
    def plot_basin(self, path, save_name, lvals, tvals, symmetry, epochs, 
                   threshold=1e-3, num_parallel=1, include_level=2, 
                   include_nonlearners=False, nonlearner_threshold=0.4,
                   absolute_threshold=False, normalize=False, ncpus=0,
                   target_from='middle', agreement_threshold=None, max_neurons=128):
        """ Plot basin of attraction, losses and accuracies.
            path - String of path to imaging results
            save_name - Name of the file to save the plot as
            lvals - 1D array of lval values used in imaging experiment
            tvals - 1D array of tval values used in imaging experiment
            symmetry - Symmetry to use for get_destination: 'sign' or 'permutation'
            threshold - Threshold to consider symmetric
            absolute_threshold - If True, threshold is threshold. If False, threshold is threshold * mean in layer.
            normalize - Whether to normalize distances by the norms of the neurons, i.e. plot 2 * ||w_i -/+ w_j||^2 / (||w_i||^2 + ||w_j||^2)
            num_parallel - Number of parallel models
            include_level - Int: 
                0 to include only exactly matching destinations,
                1 to include those whose destination mostly matches (see agreement_threshold),
                2 to include subspaces,
                3 to include non-zero intersections
            include_nonlearners - Whether to include non-learners (destinations that have low accuracy)
            nonlearner_threshold - Accuracy threshold below which to consider a destination as a non-learner
            ncpus - Number of CPUs used on HPC
            target_from - String specifying target destination: 
                'middle' for continuation of training from final state, 
                'original' for destination based on final state of original training
            agreement_threshold - Float between 0 and 1 to consider same destination if destination vector matches with > agreement_threshold 
        """
        def create_checkpoint_manager(init_idx):
            if ncpus > 1:
                inits_per_cpu = (len(lvals) * len(tvals)) // ncpus
                checkpoint_folder = f"job_{init_idx // inits_per_cpu}/checkpoints/"
                log_folder = f"job_{init_idx // inits_per_cpu}/logs/"
                folder_idx = init_idx % inits_per_cpu
            else:
                checkpoint_folder = f"checkpoints/"
                log_folder = f"logs/"
                folder_idx = init_idx
            if num_parallel == 1:
                checkpoint_folder += f"{folder_idx}/" 
                log_folder += f"{folder_idx}/"
            elif num_parallel > 1:
                checkpoint_folder += f"{folder_idx}_{folder_idx + num_parallel}/"
                log_folder += f"{folder_idx}_{folder_idx + num_parallel}/"
            checkpoint_path = os.path.join(path, checkpoint_folder)
            # Create new checkpoint manager
            tmp_checkpointer = self.trainer.init_checkpointer({
                "checkpoint_path": checkpoint_path,
                "steps": [],
                "checkpoint_interval": 12345
            })
            return tmp_checkpointer, checkpoint_folder, log_folder
        target = self.trainer.get_destination(
            symmetry=symmetry,
            threshold=threshold,
            absolute_threshold=absolute_threshold,
            max_neurons=max_neurons,
            normalize=normalize)
        original_state = deepcopy(self.trainer.state) # Save original model state to restore later
        # Create trainer copy with potentially multiple models; keep original trainer with single model
        if num_parallel > 1:
            self.trainer.init_multimodel(num_parallel=num_parallel)
        for epoch in epochs:
            if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf: 
                # More memory efficient for BERT
                destinations = [[None for _ in range(len(tvals))] for _ in range(len(lvals))]
            else:
                destinations = np.zeros((len(lvals), len(tvals), len(target))).astype(bool)
            losses = np.zeros((len(lvals), len(tvals)))
            accuracies = np.zeros((len(lvals), len(tvals)))
            # Load each checkpoint, get destination, loss and accuracy
            init_idx = 0
            while init_idx < len(lvals) * len(tvals):
                tmp_checkpointer, checkpoint_folder, log_folder = create_checkpoint_manager(init_idx)
                if epoch not in tmp_checkpointer.all_steps():
                    print(f"Warning: Epoch {epoch} not found in checkpoints for {checkpoint_folder}. Skipping.")
                    init_idx += num_parallel
                    continue
                tmp_state = tmp_checkpointer.restore(epoch, args=ocp.args.StandardRestore(self.trainer.state))
                for i in range(num_parallel):
                    if init_idx + i >= len(lvals) * len(tvals):
                        break
                    if num_parallel > 1:
                        self.trainer.load_params(tmp_state.params[i], flat=False) # NOT TESTED
                    else:
                        self.trainer.load_params(tmp_state.params, flat=False)
                    lval_idx, tval_idx = (init_idx + i) // len(tvals), (init_idx + i) % len(tvals)
                    if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf: 
                        if symmetry == 'sign':
                            destinations[lval_idx][tval_idx] = self.trainer.find_zero_neurons(threshold=threshold, absolute_threshold=absolute_threshold)
                        elif symmetry == 'permutation':
                            destinations[lval_idx][tval_idx] = self.trainer.find_matching_neurons(threshold=threshold, absolute_threshold=absolute_threshold, normalize=normalize, max_neurons=max_neurons)
                    else:
                        destinations[lval_idx, tval_idx] = self.trainer.get_destination(
                            symmetry=symmetry,
                            threshold=threshold,
                            absolute_threshold=absolute_threshold,
                            max_neurons=max_neurons,
                            normalize=normalize)
                    log = load_tensorboard_as_numpy(os.path.join(path, log_folder))
                    try:
                        # New version
                        train_steps = log[f'train/loss/model_{i}'][0]
                        train_losses = log[f'train/loss/model_{i}'][1]
                        eval_steps = log[f'eval/acc/model_{i}'][0]
                        eval_accs = log[f'eval/acc/model_{i}'][1]
                    except KeyError:
                        # Check if old version
                        if f'train/loss/model_{i}/' in log:
                            print(f"Warning: 'train/loss/model_{i}' not found in log, but 'train/loss/model_{i}/' found. \
                                This was due to an earlier bug. ")
                            train_steps = log[f'train/loss/model_{i}/'][0]
                            train_losses = log[f'train/loss/model_{i}/'][1]
                            eval_steps = log[f'eval/acc/model_{i}/'][0]
                            eval_accs = log[f'eval/acc/model_{i}'][1]
                        elif 'train/loss_latest/model_0' in log:
                            print(f"Warning: 'train/loss/model_{i}' not found in log, but 'train/loss_latest/model_{i}/' found. \
                                This was due to an earlier bug. Using training acc as eval acc was not saved...")
                            train_steps = log[f'train/loss_latest/model_0'][0][:3125]
                            train_losses = log[f'train/loss_latest/model_0'][1][:3125]
                            eval_steps = log[f'train/acc_latest/model_0'][0][:3125]
                            eval_accs = log[f'train/acc_latest/model_0'][1][:3125]
                        else:
                            raise KeyError(f"'train/loss/model_{i}' not found in log for {checkpoint_folder} model {i}.")
                    if len(train_steps) == 0:
                        print(f"Warning: No training steps found in log for {checkpoint_folder} model {i}. Loss and accuracy set to np.nan.")
                        losses[lval_idx, tval_idx] = np.nan
                        accuracies[lval_idx, tval_idx] = np.nan
                    else:
                        losses[lval_idx, tval_idx] = train_losses[train_steps == epoch]
                        accuracies[lval_idx, tval_idx] = eval_accs[eval_steps == epoch]
                init_idx += num_parallel
            if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
                target = destinations[len(lvals) // 2][len(tvals) // 2] 
                in_target = np.zeros((len(lvals), len(tvals))).astype(bool)
                for lval_idx in range(len(lvals)):
                    for tval_idx in range(len(tvals)):
                        possible_pairs = 71036545
                        destination = destinations[lval_idx][tval_idx]
                        pairs1 = list(zip(target['layer_keys'], target['neuron_idxs'], target['neuron_sign_differences']))
                        pairs2 = list(zip(destination['layer_keys'], destination['neuron_idxs'], destination['neuron_sign_differences']))
                        num_match_pairs = len(set(pairs1) & set(pairs2))
                        num_mismatch = max(len(pairs1), len(pairs2)) - num_match_pairs
                        num_match = possible_pairs - num_mismatch
                        if include_level == 0:
                            in_target[lval_idx, tval_idx] = num_match_pairs == len(pairs1) == len(pairs2)
                        elif include_level == 1:
                            assert agreement_threshold is not None, "Agreement threshold must be specified for include_level 1."
                            agreement = num_match / possible_pairs
                            in_target[lval_idx, tval_idx] = agreement >= agreement_threshold
                        elif include_level == 2:
                            in_target[lval_idx, tval_idx] = num_match_pairs == len(pairs1)
                        elif include_level == 3:
                            in_target[lval_idx, tval_idx] = num_match_pairs > 0
                        if not include_nonlearners:
                            in_target[lval_idx, tval_idx] = in_target[lval_idx, tval_idx] & (accuracies[lval_idx, tval_idx] > nonlearner_threshold) # Exclude non-learners
            else:
                # Determine if destinations are in target
                if target_from == 'middle':
                    target = destinations[len(lvals) // 2, len(tvals) // 2] # Set target as destination of middle point, which is continuation of training from final state
                elif target_from == 'original':
                    pass # Keep target as destination of original final state
                else:
                    raise ValueError(f"Invalid target_from value: {target_from}. Must be 'middle' or 'original'.")
                if include_level == 0:
                    in_target = (destinations==target).all(axis=-1)
                elif include_level == 1:
                    assert agreement_threshold is not None, "Agreement threshold must be specified for include_level 1."
                    agreement = (destinations == target).mean(axis=-1)
                    in_target = agreement >= agreement_threshold
                elif include_level == 2:
                    assert (~target).all() == False, "Target does not specify an invariant subspace: [False, ..., False]"
                    in_target = (~target | destinations).all(axis=-1)
                elif include_level == 3:
                    in_target = (destinations & target).any(axis=-1)
                if not include_nonlearners:
                    in_target = in_target & (accuracies > nonlearner_threshold) # Exclude non-learners
                # Label each destination with unique value
                unique, inverse, counts = np.unique(destinations.reshape(-1, destinations.shape[-1]), axis=0, return_counts=True, return_inverse=True)
                print("Number of unique destinations: ", len(unique))
                order = np.argsort(-counts)
                rank = np.empty_like(order)
                rank[order] = np.arange(len(order)) 
                labels_flat = rank[inverse]
                destination_labels = labels_flat.reshape(destinations.shape[0], destinations.shape[1])
                # Construct a discrete color map for destinations
                n = len(np.unique(destination_labels))
                colors = generate_maximal_contrast_colors(n, add_white=True)
                cmap = matplotlib.colors.ListedColormap(colors)
                bounds = np.arange(n+1) - 0.5
                norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)
            
            # Plot
            extent = (tvals[0], tvals[-1], lvals[0], lvals[-1])
            # aspect = (extent[1]-extent[0])/(extent[3]-extent[2])
            aspect = 'auto'
            plt.close('all')
            fig, axs = plt.subplots(2, 2, figsize=(7,7))
            ax = axs[0, 0]
            im1 = ax.imshow(accuracies, extent=extent, aspect=aspect, origin='lower')
            ax.set_title('Accuracy')
            ax = axs[0, 1]
            im2 = ax.imshow(losses, extent=extent, aspect=aspect, origin='lower')
            ax.set_title('Loss')
            ax = axs[1, 0]
            if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
                # Bypass finding unique destinations... tedious...
                im3 = ax.imshow(in_target, extent=extent, aspect=aspect, origin='lower', vmin=0, vmax=1, cmap='gray')
                ax.set_title('In target')
            else:
                im3 = ax.imshow(destination_labels, origin='lower', aspect=aspect, extent=extent, cmap=cmap, norm=norm, interpolation='none')
                ax.set_title('Destination')
            ax = axs[1, 1]
            im4 = ax.imshow(in_target, extent=extent, aspect=aspect, origin='lower', vmin=0, vmax=1, cmap='gray')
            ax.set_title('In target')
            for ax, im in zip(axs.flatten(), [im1, im2, im3, im4]):
                ax.set_xlabel('x')
                ax.set_ylabel('y')
                divider = make_axes_locatable(ax)
                cax = divider.append_axes('right', size='5%', pad=0.05)
                fig.colorbar(im, cax=cax, orientation='vertical')
            plt.tight_layout()
            plt.savefig(os.path.join(self.plot_path, f"{save_name}_{epoch}.png"), dpi=300)
            # Plot agreement if include_level == 1
            if include_level == 1:
                plt.close('all')
                fig, ax = plt.subplots(figsize=(3.5, 3))
                im = ax.imshow(agreement, extent=extent, aspect=aspect, origin='lower', cmap='viridis')
                ax.set_title('Agreement with target')
                ax.set_xlabel('x')
                ax.set_ylabel('y')
                divider = make_axes_locatable(ax)
                cax = divider.append_axes('right', size='5%', pad=0.05)
                fig.colorbar(im, cax=cax, orientation='vertical')
                plt.tight_layout()
                plt.savefig(os.path.join(self.plot_path, f"{save_name}_{epoch}_agreement.png"), dpi=300)
        self.trainer.state = original_state # Restore original model state
        self.num_parallel = 1 # Reset num_parallel to 1 for original trainer
    
    
    def plot_uncertainty(self, path, save_name, epsilons, N, symmetry, epochs, 
                   threshold=1e-3, include_level=2, include_nonlearners=False, 
                   nonlearner_threshold=0.4, absolute_threshold=False, normalize=False, 
                   agreement_threshold=None, seeds = 10000, range_idxs=None, load=False,
                   num_std=1.96, max_neurons=128):
        def create_checkpoint_manager(epsilon_idx, init_idx):
            checkpoint_folder = f"epsilon_{epsilon_idx}/checkpoints/{init_idx}/"
            log_folder = f"epsilon_{epsilon_idx}/logs/{init_idx}/"
            checkpoint_path = os.path.join(path, checkpoint_folder)
            # Create new checkpoint manager
            tmp_checkpointer = self.trainer.init_checkpointer({
                "checkpoint_path": checkpoint_path,
                "steps": [],
                "checkpoint_interval": 12345
            })
            return tmp_checkpointer, checkpoint_folder, log_folder
        def power_law(x, a, b):
            return a * np.power(x, b)
        def linear(x, m, c):
            return m * x + c
        target = self.trainer.get_destination(
            symmetry=symmetry,
            threshold=threshold,
            absolute_threshold=absolute_threshold,
            max_neurons=max_neurons,
            normalize=normalize)
        original_state = deepcopy(self.trainer.state) # Save original model state to restore later
        bootstrap_results = np.zeros((seeds, len(epsilons), len(epochs))) # Store results
        losses = np.zeros((len(epsilons), 2*N, len(epochs)))
        accuracies = np.zeros((len(epsilons), 2*N, len(epochs)))
        for epoch_idx, epoch in enumerate(epochs):
            file_path = os.path.join(self.plot_path, f"{save_name}_{epoch_idx}.npz")
            if load and os.path.exists(file_path):
                print(f"Loading results from {file_path}")
                data = np.load(file_path)
                destinations = data['destinations']
                losses[:,:,epoch_idx] = data['losses']
                accuracies[:,:,epoch_idx] = data['accuracies']
                agreement = data['agreement']
                # If include_level == 1, recompute destinations since agreement_threshold can change
                if include_level == 1:
                    if agreement_threshold is not None:
                        destinations = agreement >= agreement_threshold
                    elif agreement_threshold is None: 
                        agreement_threshold = np.mean(agreement, axis=-1)
                        destinations = agreement >= agreement_threshold[:,None]
                        agreement_threshold = None # Reset
            else: # If not load or file does not exist, compute destinations, losses and accuracies from checkpoints
                destinations = np.zeros((len(epsilons), 2*N, len(target))).astype(bool)
                for epsilon_idx in range(len(epsilons)):
                    for init_idx in range(2*N):
                        tmp_checkpointer, checkpoint_folder, log_folder = create_checkpoint_manager(epsilon_idx, init_idx)
                        if epoch not in tmp_checkpointer.all_steps():
                            print(f"Warning: Epoch {epoch} not found in checkpoints for {checkpoint_folder}. Skipping.")
                            continue
                        tmp_state = tmp_checkpointer.restore(epoch, args=ocp.args.StandardRestore(self.trainer.state))
                        self.trainer.load_params(tmp_state.params, flat=False)
                        destinations[epsilon_idx, init_idx, :] = self.trainer.get_destination(
                            symmetry=symmetry,
                            threshold=threshold,
                            absolute_threshold=absolute_threshold,
                            max_neurons=max_neurons,
                            normalize=normalize)
                        log = load_tensorboard_as_numpy(os.path.join(path, log_folder))
                        # Due to potential restarts during training, there could be discrepancy
                        # between train_steps and eval_steps
                        train_steps = log[f'train/loss/model_0'][0]
                        train_losses = log[f'train/loss/model_0'][1]
                        eval_steps = log[f'eval/acc/model_0'][0]
                        eval_accs = log[f'eval/acc/model_0'][1]
                        if len(train_steps) == 0:
                            print(f"Warning: No training steps found in log for {checkpoint_folder} model_0. Loss and accuracy set to np.nan.")
                            losses[epsilon_idx, init_idx, epoch_idx] = np.nan
                            accuracies[epsilon_idx, init_idx, epoch_idx] = np.nan
                        else:
                            idx = np.argwhere(train_steps == epoch)[0][0]
                            losses[epsilon_idx, init_idx, epoch_idx] = train_losses[idx]
                            idx = np.argwhere(eval_steps == epoch)[0][0]
                            accuracies[epsilon_idx, init_idx, epoch_idx] = eval_accs[idx]
                # Replace destinations with whether it is inside target 
                agreement = (destinations == target).mean(axis=-1)
                if include_level == 0: # Exact match (excluding subspaces)
                    destinations = (destinations==target).all(axis=-1)
                elif include_level == 1: # Approximate match
                    if agreement_threshold is not None:
                        destinations = agreement >= agreement_threshold
                    elif agreement_threshold is None: 
                        # Apply dynamic threshold.
                        # Whether initialization converges to the same invariant subspace
                        # would depend on how far it initially started from the target, 
                        # and how long it has trained for. We account for both factors. 
                        agreement_threshold = np.mean(agreement, axis=-1)
                        destinations = agreement >= agreement_threshold[:,None]
                        agreement_threshold = None # Reset
                elif include_level == 2: # Exact match (including subspaces)
                    assert (~target).all() == False, "Target does not specify an invariant subspace: [False, ..., False]"
                    destinations = (~target | destinations).all(axis=-1)
                elif include_level == 3: # Any matching neurons
                    destinations = (destinations & target).any(axis=-1)
                if not include_nonlearners:
                    destinations = destinations & (accuracies[:,:,epoch_idx] > nonlearner_threshold) # Exclude non-learners
                # Save results 
                np.savez(file_path, destinations=destinations, losses=losses[:,:,epoch_idx], accuracies=accuracies[:,:,epoch_idx], agreement=agreement)
            # Randomly pair the 2N initializations into N pairs, and check if they have the same destination. 
            # Repeat for number of seeds to get bootstrap distribution.
            for eps_idx in range(len(epsilons)): 
                for seed in range(seeds):
                    np.random.seed(seed)
                    pair_idxs = np.random.permutation(2*N).reshape(-1, 2)
                    pairs = destinations[eps_idx, pair_idxs] # Shape (N, 2)
                    not_same = np.where(pairs[:,0] != pairs[:,1], 1, 0)
                    P_val = not_same.mean() # Probability of different destination in random pairs
                    bootstrap_results[seed, eps_idx, epoch_idx] = P_val
        Ps = bootstrap_results.mean(axis=0) 
        P_errs = bootstrap_results.std(axis=0)
        log_derivs = np.gradient(np.log(Ps + 1e-10), np.log(epsilons), axis=0)
        log_derivs_errs = np.zeros_like(log_derivs)
        rel_errs = P_errs / (Ps + 1e-10)
        log_derivs_errs[1:-1] = np.sqrt((rel_errs[2:]**2 + rel_errs[:-2]**2) / (np.log(epsilons[2:, None]) - np.log(epsilons[:-2, None]))) # Error propagation for central difference
        log_derivs_errs[0] = np.sqrt((rel_errs[1]**2 + rel_errs[0]**2) / (np.log(epsilons[1]) - np.log(epsilons[0]))) # Forward difference for first point
        log_derivs_errs[-1] = np.sqrt((rel_errs[-1]**2 + rel_errs[-2]**2) / (np.log(epsilons[-1]) - np.log(epsilons[-2]))) # Backward difference for last point
        # Save raw data
        np.savez(os.path.join(self.plot_path, f'{save_name}_data.npz'), epsilons=epsilons, Ps=Ps, P_errs=P_errs, log_derivs=log_derivs, log_derivs_errs=log_derivs_errs, accuracies=accuracies) 
        # Plot
        for epoch_idx, epoch in enumerate(epochs):
            fig, axs = plt.subplots(1,2)
            fig.set_size_inches(4.5, 1.5)
            idxs = np.arange(len(epsilons))
            if range_idxs is not None:
                idxs = idxs[(idxs >= range_idxs[0]) & (idxs < range_idxs[1])]
            popt, pcov = curve_fit(power_law, epsilons[idxs], Ps[idxs, epoch_idx], sigma=P_errs[idxs, epoch_idx], absolute_sigma=True)
            a_fit, b_fit = popt
            perr = np.sqrt(np.diag(pcov))
            a_err, b_err = perr
            print(f"Uncertainty exponent is {b_fit} +/- {b_err}")
            # Uncertainty exponent
            ax = axs[0]
            if range_idxs is None:
                range_idxs = (0, len(epsilons))
            ax.errorbar(epsilons, Ps[:, epoch_idx], yerr=num_std*P_errs[:, epoch_idx], fmt='o', color='#377eb8', label=f'CPU, epoch {epoch}', markersize=4) # 95% CI
            ax.plot(epsilons[idxs], power_law(epsilons[idxs], *popt), '--', color='#377eb8')
            print("To improve predictability by just 1%, need a reduction of uncertainty by a factor of", 0.99**(1/b_fit))
            ax.set_ylabel(r'$f(\varepsilon)$', fontsize=8)
            ax.set_yscale('log')
            # Logarithmic derivative
            log_idxs = [idxs[0], idxs[-1]]
            if log_idxs[0] != 0:
                log_idxs[0] += 1
            if log_idxs[1] != len(epsilons)-1:
                log_idxs[1] -= 1
            log_idxs = np.arange(log_idxs[0], log_idxs[1]+1)
            ax = axs[1]
            dlog_Ps_dlog_unc = log_derivs[:, epoch_idx]
            dlog_errs = log_derivs_errs[:, epoch_idx]
            popt, pcov = curve_fit(linear, np.log10(epsilons[log_idxs]), dlog_Ps_dlog_unc[log_idxs], sigma=dlog_errs[log_idxs], absolute_sigma=True)
            ax.plot(epsilons[log_idxs], linear(np.log10(epsilons[log_idxs]), *popt), '--', color='#377eb8')
            ax.errorbar(epsilons, dlog_Ps_dlog_unc, yerr=num_std*dlog_errs, fmt='o', color='#377eb8', label=f'Log derivative, epoch {epoch}', markersize=4)
            ax.set_ylabel(r'$d\log f(\varepsilon)/d\log\varepsilon$', fontsize=8)
            for ax in axs:
                ax.set_xscale('log')
                ax.spines['right'].set_visible(False)
                ax.spines['top'].set_visible(False)
                # ax.set_xlabel(r'$\varepsilon$', fontsize=8)
                ax.set_xlabel('Uncertainty', fontsize=8)
                ax.tick_params(axis='both', which='major', labelsize=8)
                ax.set_xticks([1e-14, 1e-10, 1e-6])
                # ax.legend(frameon=False, fontsize=8, loc='upper right')
            plt.tight_layout()
            plt.savefig(os.path.join(self.plot_path, f'{save_name}_{epoch}.pdf'))
            # Plot accuracies as a function of epsilon
            plt.close('all')
            fig, ax = plt.subplots()
            fig.set_size_inches(3, 1.5)
            acc_mean = accuracies[:, :, epoch_idx].mean(axis=-1)
            acc_std = accuracies[:, :, epoch_idx].std(axis=-1)
            ax.errorbar(epsilons, acc_mean, yerr=num_std*acc_std, fmt='o', color='k', markersize=4)
            popt, pcov = curve_fit(linear, np.log10(epsilons), acc_mean, sigma=acc_std, absolute_sigma=True)
            ax.plot(epsilons, linear(np.log10(epsilons), *popt), '--', color='k')
            ax.set_xscale('log')
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            # ax.set_xlabel(r'$\varepsilon$', fontsize=8)
            ax.set_xlabel('Uncertainty', fontsize=8)
            ax.set_ylabel('Testing accuracy', fontsize=8)
            ax.tick_params(axis='both', which='major', labelsize=8)
            ax.set_xticks([1e-14, 1e-10, 1e-6])
            plt.savefig(os.path.join(self.plot_path, f'{save_name}_accuracy_{epoch}.pdf'))
        # Recover original model state
        self.trainer.state = original_state
        
    def plot_fspace_uncertainty(self, path, epsilons, epochs, range_idxs=None, tag=''):
        def plot_similarity_scaling(epsilons, vals, errs, key, range_idxs):
            fig, ax = plt.subplots(1, 1, figsize=(2.25, 1.5))
            def power_law(x, a, b):
                return a * np.power(x, b)
            idx1, idx2 = range_idxs
            try:
                popt, pcov = curve_fit(power_law, epsilons[idx1:idx2], vals[idx1:idx2], sigma=errs[idx1:idx2], absolute_sigma=True)
                _, b_fit = popt
                perr = np.sqrt(np.diag(pcov))
                _, b_err = perr
                print(b_fit)
                print(b_err)
                ax.plot(epsilons[idx1:idx2], power_law(epsilons[idx1:idx2], *popt), '--', color='#377eb8')
            except Exception as e:
                print(f"Could not fit power law for {key}: {e}")
            ax.errorbar(epsilons, vals, yerr=1.96*errs, fmt='o', color='#377eb8', label='CPU', markersize=4) # 95% CI
            ax.set_xscale('log')
            # ax.set_yscale('log')
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.tick_params(axis='both', which='major', labelsize=8)
            ax.set_xlabel(r'$\varepsilon$')
            ax.set_ylabel(key)
            plt.tight_layout()
            plt.savefig(os.path.join(self.plot_path, f"{key}_scaling{tag}.pdf"))
            plt.close()
        if range_idxs is None:
            range_idxs = (0, len(epsilons))
        keys = ['logit_cka', 'prob_cka', 'churn', 'min_max_normalized_churn', 'cohen_kappa', 'surrogate_churn', 
                'jsd', 'rsm_norm', 'rsa', 'cka', 'distance_correlation', 'eos', 'gulp', 'jaccard_similarity', 
                'hamilton_similarity', 'rank_similarity', 'jac_rank_similarity', 'correlations', 'ensemble_changes', 
                'logit_distances', 'probability_distances', 'procrustes_distances']
        for epoch_idx, epoch in enumerate(epochs):
            for key in keys:
                # Find shape
                vals = np.load(os.path.join(path, f"epsilon_0.npz"))[key]
                if len(vals.shape) == 2:
                    shape = (len(epsilons),)
                else:
                    shape = (len(epsilons),) + vals.shape[1:-1]
                Y = np.zeros(shape)
                Y_std = np.zeros(shape)
                if key == "churn":
                    Y_bounds = np.zeros(shape + (2,))
                    Y_median = np.zeros(shape)
                for eps_idx in range(len(epsilons)):
                    vals = np.load(os.path.join(path, f"epsilon_{eps_idx}.npz"))[key]
                    if len(vals.shape) == 2:
                        Y[eps_idx] = np.nanmean(vals[:, epoch_idx])
                        Y_std[eps_idx] = np.nanstd(vals[:, epoch_idx])
                        if key == "churn":
                            Y_bounds[eps_idx, 0] = np.nanpercentile(vals[:, epoch_idx], 2.5)
                            Y_bounds[eps_idx, 1] = np.nanpercentile(vals[:, epoch_idx], 97.5)
                            Y_median[eps_idx] = np.nanmedian(vals[:, epoch_idx])
                    else:
                        for idx in np.ndindex(vals.shape[1:-1]):
                            Y[(eps_idx,) + idx] = np.nanmean(vals[(slice(None),) + idx + (epoch_idx,)])
                            Y_std[(eps_idx,) + idx] = np.nanstd(vals[(slice(None),) + idx + (epoch_idx,)])
                if len(vals.shape) == 2:
                    plot_similarity_scaling(epsilons, Y, Y_std, f"{key}_epoch_{epochs[epoch_idx]}", range_idxs=range_idxs)
                else:
                    for idx in np.ndindex(vals.shape[1:-1]):
                        name = f"{key}_" + "_".join(map(str, idx)) + f"_epoch_{epochs[epoch_idx]}"
                        plot_similarity_scaling(epsilons, Y[(slice(None),) + idx], Y_std[(slice(None),) + idx], name, range_idxs=range_idxs)
                if key == "churn":
                    np.savez(os.path.join(self.plot_path, f'churn_data_{epoch}{tag}.npz'), epsilons=epsilons, Y=Y, Y_bounds=Y_bounds, Y_std=Y_std, Y_median=Y_median)
 
    def plot_lr_sweep(self, path, save_name, lrs, num_trials):
        min_train_losses = np.zeros((len(lrs), num_trials))
        min_test_errors = np.zeros((len(lrs), num_trials))
        train_conv_rates = np.zeros((len(lrs), num_trials))
        test_conv_rates = np.zeros((len(lrs), num_trials))
        for lr_idx, lr in enumerate(lrs):
            steps = []
            train_losses = []
            test_errors = []
            for init_idx in range(num_trials):
                log = load_tensorboard_as_numpy(os.path.join(path, f"logs/{lr}/{init_idx}/"))
                try:
                    # New version
                    model_steps = log[f'train/loss/model_0'][0]
                    model_losses = log[f'train/loss/model_0'][1]
                    model_accs = log[f'eval/acc/model_0'][1]
                except KeyError:
                    # Check if old versions
                    if 'train/loss/model_0/' in log:
                        print(f"Warning: 'train/loss/model_0' not found in log, but 'train/loss/model_0/' found. \
                            This was due to an earlier bug. ")
                        # model_steps = log['train/loss'][0]
                        # model_losses = log['train/loss'][1]
                        # model_accs = log['eval/acc'][1]
                        model_steps = log[f'train/loss/model_0/'][0]
                        model_losses = log[f'train/loss/model_0/'][1]
                        model_accs = log[f'eval/acc/model_0'][1]
                    elif 'train/loss_latest/model_0' in log:
                        model_steps = log[f'train/loss_latest/model_0'][0]
                        model_losses = log[f'train/loss_latest/model_0'][1]
                        model_accs = log[f'eval/acc/model_0'][1]
                    else:
                        raise KeyError(f"'train/loss/model_0' not found in log for {self.log_dir}.")
                train_losses.append(model_losses)
                test_errors.append(1-model_accs) 
                steps.append(model_steps)
            steps = np.stack(steps)
            train_losses = np.stack(train_losses)
            test_errors = np.stack(test_errors)
            min_train_losses[lr_idx] = np.min(train_losses, axis=1)
            min_test_errors[lr_idx] = np.min(test_errors, axis=1)
            train_conv_rates[lr_idx] = np.sum(1/train_losses, axis=1)
            test_conv_rates[lr_idx] = np.sum(1/test_errors, axis=1)
        Ys = [min_train_losses, min_test_errors, train_conv_rates, test_conv_rates]
        ylabels = ['Training loss', 'Testing error', 'Loss convergence rate', 'Error convergence rate']
        # Save raw data
        np.savez(os.path.join(self.plot_path, f"{save_name}_data.npz"), lrs=lrs, 
                min_train_losses=min_train_losses, min_test_errors=min_test_errors, 
                train_conv_rates=train_conv_rates, test_conv_rates=test_conv_rates)
        fig, axs = plt.subplots(2, 2, figsize=(4.5, 3))
        plt.rcParams.update({'font.size': 8})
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
        axs[0,0].set_yscale('log')
        axs[0,1].set_yscale('log')
        plt.tight_layout()
        plt.savefig(os.path.join(self.plot_path, f"{save_name}.pdf"))
            
    def plot_eos(self, path, save_name):
        # Set fontsize to 8
        plt.rcParams.update({'font.size': 8})
        log_folder = "logs/"
        log = load_tensorboard_as_numpy(os.path.join(path, log_folder))
        train_steps = log['train/eigval/model_0'][0]
        eigvals = log['train/eigval/model_0'][1]
        fig, ax = plt.subplots()
        fig.set_size_inches(3, 2)
        ax.plot(train_steps, eigvals, linewidth=1)
        ax.set_xlabel('Step', fontsize=8)
        ax.set_ylabel('Leading Hessian eigenvalue', fontsize=8)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.set_xlim([0,1000])
        plt.savefig(os.path.join(self.plot_path, f'{save_name}.pdf'), bbox_inches='tight')

def generate_maximal_contrast_colors(n, add_white=True):
    """Generates n colors that are maximally spread on the color wheel."""
    cmap = matplotlib.cm.get_cmap('hsv')
    colors = [0]
    while len(colors) < n:
        spacing = 360 / len(colors)
        step = spacing / 2
        new_colors = []
        for i in range(len(colors)):
            new_colors.append((colors[i] + step) % 360)
        colors += new_colors
    colors = [cmap(c / 360) for c in colors]
    if add_white:
        colors = [(1, 1, 1, 1)] + colors  # Add white at the start
    return colors

