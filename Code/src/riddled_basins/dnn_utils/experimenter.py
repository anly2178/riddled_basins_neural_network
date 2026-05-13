## Standard libraries
import os
from typing import Any
import numpy as np
from copy import deepcopy
import pickle

## Riddling library
from .training import load_classifier, train_classifier, train_multiclassifier
from .helpers import flatten_tree, group_matching_neurons
from .fspace import *
from ..general_utils.helpers import njoin
from ..general_utils.qsub_parser import qsub, job_setup

## JAX
import jax
import jax.numpy as jnp

## Flax
import flax.linen as nn
from flax.core import unfreeze

## Orbax
import orbax.checkpoint as ocp

class ExperimentManager:

    def __init__(self,
                model_class : nn.Module,
                model_hparams : dict,
                optimizer_name : str,
                optimizer_hparams : dict,
                logger_hparams: dict,
                checkpointer_hparams: dict,
                exmp_imgs : Any,
                epoch : int,
                symmetry : str,
                threshold : float,
                absolute_threshold : bool,
                exp_path : str,
                normalize : bool = True,
                ngpus : int = 0,
                ncpus : int = 1,
                num_parallel : int = 1,
                seed = 0,
                label_smoothing=0,
                regularisation='l2',
                model=None,
                interval_unit='epoch'):
        """
        Module for coordinating all experiments.

        Inputs:
            model_class - Class implementing the neural network
            model_hparams - Hyperparameters of the model, used as input to model constructor
            optimizer_name - String of the optimizer name, supporting ['sgd', 'adam', 'adamw']
            optimizer_hparams - Hyperparameters of the optimizer, including learning rate as 'lr'
            logger_hparams - Hyperparameters for logging, including interval and path
            checkpointer_hparams - Hyperparameters for checkpointing, including interval and path
            exmp_imgs - Example imgs, used as input to initialize the model
            epoch - Epoch of the checkpoint to load for the model
            symmetry - Type of symmetry: 'sign' or 'permutation'
            threshold - Threshold for determining vanishing neurons in sign symmetry, or matching neurons in permutation symmetry
                Considered vanishing if norm * threshold < mean norm of all neurons in the layer
                Considered matching if difference < threshold 
            normalize - Whether to normalize distances between neurons by norm of neurons.
            exp_path - Path to save results of experiments
            ngpus - Number of GPUs available for training
            ncpus - Number of CPUs available for training
            num_parallel - Number of models to train in parallel
            seed - Random seed for reproducibility
            label_smoothing - Label smoothing value to use in the loss function
            model - Pre-initialized model instance
            interval_unit - Unit for the training interval ('epoch' or 'step')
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
        self.symmetry = symmetry 
        self.threshold = threshold
        self.seed = seed
        self.absolute_threshold = absolute_threshold
        self.exp_path = exp_path
        if os.path.exists(exp_path):
            print(f"Experiment path {exp_path} already exists.")
        else:
            os.makedirs(exp_path)
        self.normalize = normalize
        self.symmetric_neurons = self.find_symmetric_neurons()
        # To save computation/memory,
        # and because the ltvecs don't matter much vs random vectors when image is local,
        # we use random vectors for BERT
        if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
            print("Using random vectors for BERT model.")
            self.lvec = jax.random.normal(jax.random.PRNGKey(seed+1), shape=self.trainer.get_params(flat=True).shape)
            self.tvec = jax.random.normal(jax.random.PRNGKey(seed+2), shape=self.trainer.get_params(flat=True).shape)   
        else:
            self.lvec, self.tvec = self.create_ltvecs()
        self.ncpus = ncpus
        self.ngpus = ngpus
        self.num_parallel = num_parallel
    
    def find_symmetric_neurons(self):
        # Wrapper function
        if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
            max_neurons = 4096 # Improvement to calculation after BERT implementation allows for more neurons
        else:
            max_neurons = 128 # Original results based on 128
        if self.symmetry == 'sign':
            return self.trainer.find_zero_neurons(self.threshold, absolute_threshold=self.absolute_threshold)
        elif self.symmetry == 'permutation':
            return self.trainer.find_matching_neurons(self.threshold, absolute_threshold=self.absolute_threshold, normalize=self.normalize, max_neurons=max_neurons)
        
    def create_ltvecs(self, seed=123):
        # Check if ltvecs already exist
        ltvecs_path = os.path.join(self.exp_path, 'ltvecs.npz')
        if os.path.exists(ltvecs_path):
            print(f"Loading existing ltvecs from {ltvecs_path}")
            loaded = np.load(ltvecs_path)
            return loaded['long_vec'], loaded['trans_vec']
        if self.symmetry == 'sign':
            return self.create_ltvecs_sign(seed)
        elif self.symmetry == 'permutation':
            return self.create_ltvecs_permutation(seed)
        
    def create_ltvecs_sign(self, seed=123):
        # Create longitudinal and transverse vectors based on vanishing neurons for sign symmetry
        tmp_params = unfreeze(deepcopy(self.trainer.get_params(flat=False)))
        layer_keys = self.symmetric_neurons['layer_keys']
        neuron_idxs = self.symmetric_neurons['neuron_idxs']
        if len(neuron_idxs) == 0:
            raise ValueError("No vanishing neurons found. Discontinuing experiments.")
        for layer_key, idx in zip(layer_keys, neuron_idxs):
            layer_type, layer_num = layer_key.split('_')
            key1 = layer_type + f"_{layer_num}"
            key2 = layer_type + f"_{int(layer_num)+1}"
            tmp_params[key1]['kernel'] = tmp_params[key1]['kernel'].at[:, idx].set(0)
            tmp_params[key2]['kernel'] = tmp_params[key2]['kernel'].at[idx, :].set(0)
            # Check if layer has bias term
            if 'bias' in tmp_params[key1]: 
                tmp_params[key1]['bias'] = tmp_params[key1]['bias'].at[idx].set(0)
            # Check if there is batchnorm next
            next_is_bn, next_key = self.trainer.next_is_batchnorm(layer_key)
            if next_is_bn:
                tmp_params[next_key]['scale'] = tmp_params[next_key]['scale'].at[idx].set(0)
                tmp_params[next_key]['bias'] = tmp_params[next_key]['bias'].at[idx].set(0)
        key = jax.random.PRNGKey(seed)
        key, long_subkey, trans_subkey = jax.random.split(key, 3)
        flat_params = flatten_tree(tmp_params)
        long_vec = jax.random.normal(long_subkey, shape=flat_params.shape)
        long_vec = jnp.where(flat_params == 0, 0, long_vec)
        long_vec = long_vec / jnp.linalg.norm(long_vec)
        trans_vec = jax.random.normal(trans_subkey, shape=flat_params.shape)
        trans_vec = jnp.where(flat_params == 0, trans_vec, 0)
        trans_vec = trans_vec / jnp.linalg.norm(trans_vec)
        cos_sim = jnp.abs(jnp.dot(long_vec, trans_vec)) / (jnp.linalg.norm(long_vec) * jnp.linalg.norm(trans_vec))
        print(f"Cosine similarity of longitudinal and transverse vectors: {cos_sim}")
        print(f"Angle between longitudinal and transverse vectors (degrees): {jnp.arccos(cos_sim) * 180 / jnp.pi}")
        # Save vectors
        np.savez(os.path.join(self.exp_path, 'ltvecs.npz'), long_vec=long_vec, trans_vec=trans_vec)
        return long_vec, trans_vec
    
    def create_ltvecs_permutation(self, seed=123):
        # Create longitudinal and transverse vectors based on matching neurons for permutation symmetry
        layer_keys = self.symmetric_neurons['layer_keys']
        neuron_idxs = self.symmetric_neurons['neuron_idxs']
        neuron_sign_differences = self.symmetric_neurons['neuron_sign_differences']
        # Group neurons to adjust weights wrt the lowest index
        group_layer_keys, group_neuron_idxs, group_sign_differences = \
            group_matching_neurons(layer_keys, neuron_idxs, neuron_sign_differences)
        # Create random longitudinal vector
        flat_params = deepcopy(self.trainer.get_params(flat=True))
        key = jax.random.PRNGKey(seed)
        key, long_subkey, trans_subkey = jax.random.split(key, 3)
        long_vec = jax.random.normal(long_subkey, shape=flat_params.shape)
        long_vec = self.trainer.unflatten_params(long_vec)
        long_vec = unfreeze(long_vec)
        for glk, gni, gsd in zip(group_layer_keys, group_neuron_idxs, group_sign_differences):
            layer_type, layer_num = glk.split('_')
            key1 = layer_type + f"_{layer_num}"
            key2 = layer_type + f"_{int(layer_num)+1}"
            # Adjust weights in group
            for idx, sign in zip(gni[1:], gsd[1:]):
                if layer_type == 'Conv':
                    long_vec[key1]['kernel'] = long_vec[key1]['kernel'].at[:, :, :, idx].set(sign * long_vec[key1]['kernel'][:, :, :, gni[0]])
                    long_vec[key2]['kernel'] = long_vec[key2]['kernel'].at[:, :, idx, :].set(sign * long_vec[key2]['kernel'][:, :, gni[0], :])
                elif layer_type == 'Dense':
                    long_vec[key1]['kernel'] = long_vec[key1]['kernel'].at[:, idx].set(sign * long_vec[key1]['kernel'][:, gni[0]])
                    long_vec[key2]['kernel'] = long_vec[key2]['kernel'].at[idx, :].set(sign * long_vec[key2]['kernel'][gni[0], :])
                if 'bias' in long_vec[key1]: # Check if layer has bias term
                    long_vec[key1]['bias'] = long_vec[key1]['bias'].at[idx].set(sign * long_vec[key1]['bias'][gni[0]])
                next_is_bn, next_key = self.trainer.next_is_batchnorm(glk)
                if next_is_bn: # Check if there is batchnorm next
                    long_vec[next_key]['scale'] = long_vec[next_key]['scale'].at[idx].set(sign * long_vec[next_key]['scale'][gni[0]])
                    long_vec[next_key]['bias'] = long_vec[next_key]['bias'].at[idx].set(sign * long_vec[next_key]['bias'][gni[0]])
        long_vec = flatten_tree(long_vec)
        long_vec = long_vec / jnp.linalg.norm(long_vec)
        # Create random transverse vectors
        def create_single_trans_vec(layer_type, layer_num, idx1, idx2, sign):
            # Creates a single transverse vector
            trans_vec = jnp.zeros(flat_params.shape)
            trans_vec = self.trainer.unflatten_params(trans_vec)
            trans_vec = unfreeze(trans_vec)
            key1 = layer_type + f"_{layer_num}"
            key2 = layer_type + f"_{int(layer_num)+1}"
            subkey1, subkey2, subkey3, subkey4, subkey5 = jax.random.split(trans_subkey, 5)
            if layer_type == 'Conv':
                trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, :, :, idx1].set(jax.random.normal(subkey1, shape=trans_vec[key1]['kernel'][:, :, :, idx1].shape))
                trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[:, :, idx1, :].set(jax.random.normal(subkey2, shape=trans_vec[key2]['kernel'][:, :, idx1, :].shape))
                trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, :, :, idx2].set(-sign * trans_vec[key1]['kernel'][:, :, :, idx1])
                trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[:, :, idx2, :].set(-sign * trans_vec[key2]['kernel'][:, :, idx1, :])
            elif layer_type == 'Dense':
                trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, idx1].set(jax.random.normal(subkey1, shape=trans_vec[key1]['kernel'][:, idx1].shape))
                trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[idx1, :].set(jax.random.normal(subkey2, shape=trans_vec[key2]['kernel'][idx1, :].shape))
                trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, idx2].set(-sign * trans_vec[key1]['kernel'][:, idx1])
                trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[idx2, :].set(-sign * trans_vec[key2]['kernel'][idx1, :])
            if 'bias' in trans_vec[key1]: # Check if layer has bias term
                trans_vec[key1]['bias'] = trans_vec[key1]['bias'].at[idx1].set(jax.random.normal(subkey3, shape=trans_vec[key1]['bias'][idx1].shape))
                trans_vec[key1]['bias'] = trans_vec[key1]['bias'].at[idx2].set(-sign * trans_vec[key1]['bias'][idx1])
            next_is_bn, next_key = self.trainer.next_is_batchnorm(key1)
            if next_is_bn: # Check if there is batchnorm next
                trans_vec[next_key]['scale'] = trans_vec[next_key]['scale'].at[idx1].set(jax.random.normal(subkey4, shape=trans_vec[next_key]['scale'][idx1].shape))
                trans_vec[next_key]['bias'] = trans_vec[next_key]['bias'].at[idx2].set(jax.random.normal(subkey5, shape=trans_vec[next_key]['bias'][idx2].shape))
                trans_vec[next_key]['scale'] = trans_vec[next_key]['scale'].at[idx2].set(-sign * trans_vec[next_key]['scale'][idx1])
                trans_vec[next_key]['bias'] = trans_vec[next_key]['bias'].at[idx2].set(-sign * trans_vec[next_key]['bias'][idx1])
            trans_vec = flatten_tree(trans_vec) 
            return trans_vec / jnp.linalg.norm(trans_vec)
        key, comb_subkey = jax.random.split(key)
        comb_weights = jax.random.normal(comb_subkey, shape=(len(layer_keys),))
        trans_vec = jnp.zeros(flat_params.shape)
        for lk, ni, sd, cw in zip(layer_keys, neuron_idxs, neuron_sign_differences, comb_weights):
            layer_type, layer_num = lk.split('_')
            idx1, idx2 = ni
            trans_vec += cw * create_single_trans_vec(layer_type, layer_num, idx1, idx2, sd)
        trans_vec = trans_vec / jnp.linalg.norm(trans_vec)
        cos_sim = jnp.abs(jnp.dot(long_vec, trans_vec)) / (jnp.linalg.norm(long_vec) * jnp.linalg.norm(trans_vec))
        print(f"Cosine similarity of longitudinal and transverse vectors: {cos_sim}")
        print(f"Angle between longitudinal and transverse vectors (degrees): {jnp.arccos(cos_sim) * 180 / jnp.pi}")
        # Save vectors
        np.savez(os.path.join(self.exp_path, 'ltvecs.npz'), long_vec=long_vec, trans_vec=trans_vec)
        return long_vec, trans_vec
    
    def image_basin(self, *args, image_folder, lvals, tvals, train_loader, test_loader, num_epochs, center, **kwargs):
        # Run training on multiple initializations along the plane spanned by the longitudinal and transverse vectors
        if self.ngpus >= 1:
            if self.ngpus > 1:
                print("Library does not currently support multiple GPUs. Running on single GPU.")
            if self.num_parallel > 1:
                print(f"Training {self.num_parallel} models in parallel on one GPU.")
                self._image_basin_parallel(*args, image_folder=image_folder, lvals=lvals, tvals=tvals, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, center=center, **kwargs)
            else:
                print("Training 1 model at a time on GPU.")
                self._image_basin_serial(*args, image_folder=image_folder, lvals=lvals, tvals=tvals, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, center=center, **kwargs)
        elif self.ncpus == 1:
            print("Running on single CPU. This may take a long time.")
            self._image_basin_serial(*args, image_folder=image_folder, lvals=lvals, tvals=tvals, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, center=center, **kwargs)
        elif self.ncpus > 1:
            raise ValueError("Use image_basin_hpc method.")
        pass
        
    def _image_basin_parallel(self, *args, image_folder, lvals, tvals, train_loader, test_loader, num_epochs, center='projection', **kwargs):
        # Use batch stats from original model
        batch_stats = self.trainer.get_batch_stats()
        num_trained = 0
        while num_trained < len(lvals) * len(tvals): # Train in batches of num_parallel
            # Check if batch already trained
            checkpoint_path = os.path.join(self.exp_path, image_folder, f"checkpoints/{num_trained}_{num_trained+self.num_parallel}/")
            log_path = os.path.join(self.exp_path, image_folder, f"logs/{num_trained}_{num_trained+self.num_parallel}/")
            if self.trainer.interval_unit == 'epoch':
                last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs}/")
            elif self.trainer.interval_unit == 'step':
                last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs * len(train_loader)}/")
            if os.path.exists(checkpoint_path):
                # Reached this batch
                if os.path.exists(last_checkpoint_path):
                    # Finished this batch
                    num_trained += self.num_parallel
                    continue
                else:
                    print(f"Training from partially trained batch at {checkpoint_path}")
            # Create initializations for this batch
            initializations = []
            if center == 'projection':
                center_params = self.project_on_subspace(self.trainer.get_params(flat=True), flat=True)
            elif center == 'origin':
                center_params = 0
            elif center == 'network':
                center_params = self.trainer.get_params(flat=True)
            else:
                raise ValueError("Invalid center value. Use 'projection', 'origin', or 'network'.")
            for i in range(self.num_parallel):
                if num_trained + i >= len(lvals) * len(tvals):
                    break
                lval_idx, tval_idx = (num_trained + i) // len(tvals), (num_trained + i) % len(tvals)
                lval, tval = lvals[lval_idx], tvals[tval_idx]
                initializations.append(lval * self.lvec + tval * self.tvec + center_params)
            # Train batch in parallel
            kwargs['checkpointer_hparams']['checkpoint_path'] = checkpoint_path
            kwargs['logger_hparams']['log_path'] = log_path
            train_multiclassifier(*args, initializations=initializations, batch_stats=batch_stats, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, **kwargs)
            num_trained += self.num_parallel
            
    def _image_basin_serial(self, *args, image_folder, lvals, tvals, train_loader, test_loader, num_epochs, center='projection', **kwargs):
        # Use batch stats from original model
        batch_stats = self.trainer.get_batch_stats()
        for init_idx in range(len(lvals) * len(tvals)):
            # Check if already trained
            checkpoint_path = os.path.join(self.exp_path, image_folder, f"checkpoints/{init_idx}/")
            log_path = os.path.join(self.exp_path, image_folder, f"logs/{init_idx}/")
            checkpoints = os.listdir(checkpoint_path)
            checkpoints = [c for c in checkpoints if not c.startswith('.')] # Remove hidden files
            if self.trainer.interval_unit == 'epoch':
                last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs}/")
            elif self.trainer.interval_unit == 'step':
                last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs * len(train_loader)}/")
            if os.path.exists(checkpoint_path) and os.path.exists(last_checkpoint_path):
                # Finished this batch
                print(f"Init {init_idx} already trained. Skipping.")
                continue
            elif os.path.exists(checkpoint_path) and len(checkpoints) > 0:
                print(f"Training from partially trained at {checkpoint_path}")
                init_dict = None
            else:
                # Create initialization
                lval_idx, tval_idx = init_idx // len(tvals), init_idx % len(tvals)
                lval, tval = lvals[lval_idx], tvals[tval_idx]
                initialization = lval * self.lvec + tval * self.tvec
                if center == 'projection':
                    initialization += self.project_on_subspace(self.trainer.get_params(flat=True), flat=True)
                elif center == 'origin':
                    pass 
                elif center == 'network':
                    initialization += self.trainer.get_params(flat=True)
                else:
                    raise ValueError("Invalid center value. Use 'projection', 'origin', or 'network'.")
                # Train model on this initialization
                kwargs['checkpointer_hparams']['checkpoint_path'] = checkpoint_path
                kwargs['logger_hparams']['log_path'] = log_path
                init_dict = {
                    'params': self.trainer.unflatten_params(initialization),
                    'batch_stats': batch_stats,
                }
            train_classifier(*args, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, init_dict=init_dict, **kwargs)
            
    def project_on_subspace(self, params, flat=False):
        # Projects params to the subspace, specifically along lvec
        if not flat:
            params = flatten_tree(params)
        l_coeff = jnp.dot(params, self.lvec)
        proj_params = l_coeff * self.lvec
        print(f"Projection coefficient = {l_coeff}. Orthogonal residual = {jnp.linalg.norm(params - proj_params)}.")
        return proj_params

    def image_basin_hpc(self, batch_size, dataset, label_noise, augment, train_size, test_size, walltime, ncpus, mem, args_exp, image_args):
        assert ncpus > 1, "Use image_basin method for single CPU."
        # Ensure jobs train serially on 1 CPU
        tmp_args_exp = deepcopy(args_exp)
        tmp_args_exp['ngpus'] = 0
        tmp_args_exp['ncpus'] = 1
        # Remove any data loaders
        if 'train_loader' in image_args:
            image_args.pop('train_loader', None)
        if 'test_loader' in image_args:
            image_args.pop('test_loader', None)
        tmp_image_args = deepcopy(image_args)
        # Split lvals among requested CPUs
        lvals = tmp_image_args['lvals']
        assert len(lvals) % self.ncpus == 0, "Number of lvals must be divisible by number of CPUs."
        lvals_split = np.array_split(lvals, ncpus)
        # Set up arguments for each job
        kwargss_all = []
        for job_idx in range(ncpus):
            # Replace lvals with split lvals
            tmp_image_args['lvals'] = lvals_split[job_idx]
            # Adjust image folder name 
            tmp_image_args['image_folder'] = f"{image_args['image_folder']}" + f"job_{job_idx}/"
            # Add dataloader arguments
            all_args = {"args_exp": tmp_args_exp, 
                        "image_args": tmp_image_args, 
                        "batch_size": batch_size, 
                        "dataset": dataset, 
                        "label_noise": label_noise, 
                        "augment": augment, 
                        "train_size": train_size, 
                        "test_size": test_size,
                        "job_idx": job_idx}
            # Check if job is complete
            job_path = os.path.join(self.exp_path, tmp_image_args["image_folder"])
            if os.path.exists(os.path.join(job_path, f'checkpoints/{len(tmp_image_args["lvals"]) * len(tmp_image_args["tvals"])}/')):
                continue
            # Check if arguments already pickled
            config_path = os.path.join(job_path, 'config.pkl')
            if os.path.exists(config_path):
                print(f"Job {job_idx} already has pickled arguments. Skipping pickling.")
            else:
                # Pickle all arguments 
                if not os.path.exists(job_path):
                    os.makedirs(job_path)
                with open(config_path, "wb") as f:
                    pickle.dump(all_args, f)
            # hpc_image.py only takes config path as argument
            kwargss_all.append({'config_path': config_path})
        # Batch job on HPC
        script_name = "Code/helper_scripts/hpc_image.py"
        select = 1; ncpus = 1; ngpus = 0
        email = 'anly2178@uni.sydney.edu.au'
        job_path = njoin(os.path.abspath(os.getcwd()), 'PBSout')
        nstack = 1  
        CLUSTER = 'PHYSICS'
        commands, script_names, pbs_array_trues, kwargs_qsubs =\
                job_setup(script_name, kwargss_all,
                        ncpus=ncpus,
                        ngpus=ngpus,
                        select=select, 
                        walltime=walltime,
                        mem=mem,
                        email=email,
                        job_path=job_path,
                        nstack=nstack,
                        cluster=CLUSTER)    
        for i in range(len(commands)):
            qsub(f'{commands[i]} {script_names[i]}', pbs_array_trues[i], path=job_path, **kwargs_qsubs[i]) 

    def calculate_uncertainty(self, *args, uncertainty_folder, epsilons, N, train_loader, test_loader, num_epochs, seed=0, **kwargs):
        # Run training on multiple initializations along the plane spanned by the longitudinal and transverse vectors
        if self.ngpus >= 1:
            if self.ngpus > 1:
                print("Library does not currently support multiple GPUs. Running on single GPU.")
            if self.num_parallel > 1:
                print(f"Training {self.num_parallel} models in parallel on one GPU.")
                self._calculate_uncertainty_parallel(*args, uncertainty_folder=uncertainty_folder, epsilons=epsilons, N=N, seed=seed, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, **kwargs)
            else:
                print("Training 1 model at a time on GPU.")
                self._calculate_uncertainty_serial(*args, uncertainty_folder=uncertainty_folder, epsilons=epsilons, N=N, seed=seed, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, **kwargs)
        elif self.ncpus == 1:
            print("Running on single CPU. This may take a long time.")
            self._calculate_uncertainty_serial(*args, uncertainty_folder=uncertainty_folder, epsilons=epsilons, N=N, seed=seed, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs **kwargs)
        elif self.ncpus > 1:
            raise ValueError("Use calculate_uncertainty_hpc method.")
        pass
    
    def _calculate_uncertainty_parallel(self, *args, uncertainty_folder, epsilons, N, seed, train_loader, test_loader, num_epochs, **kwargs):
        raise NotImplementedError("Parallel training not implemented for uncertainty calculation.")
    
    def _calculate_uncertainty_serial(self, *args, uncertainty_folder, epsilons, N, seed, train_loader, test_loader, num_epochs, **kwargs):
        key = jax.random.PRNGKey(seed)
        # Perturbations are to original model
        center = self.trainer.get_params(flat=True)
        batch_stats = self.trainer.get_batch_stats()
        for epsilon_idx, epsilon in enumerate(epsilons):
            for init_idx in range(2*N):
                key, subkey = jax.random.split(key)
                # Check if already trained
                checkpoint_path = os.path.join(self.exp_path, uncertainty_folder, f"epsilon_{epsilon_idx}/checkpoints/{init_idx}/")
                log_path = os.path.join(self.exp_path, uncertainty_folder, f"epsilon_{epsilon_idx}/logs/{init_idx}/")
                if self.trainer.interval_unit == 'epoch':
                    last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs}/")
                elif self.trainer.interval_unit == 'step':
                    last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs * len(train_loader)}/")
                if os.path.exists(checkpoint_path):
                    # Reached this batch
                    if os.path.exists(last_checkpoint_path):
                        # Finished this batch
                        continue
                    else:
                        print(f"Training from partially trained at {checkpoint_path}")
                # Create initialization
                perturbation = jax.random.uniform(subkey, shape=center.shape, minval=-epsilon/2, maxval=epsilon/2)
                initialization = center + perturbation 
                # Train model on this initialization
                kwargs['checkpointer_hparams']['checkpoint_path'] = checkpoint_path
                kwargs['logger_hparams']['log_path'] = log_path
                init_dict = {
                    'params': self.trainer.unflatten_params(initialization),
                    'batch_stats': batch_stats,
                }
                train_classifier(*args, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, init_dict=init_dict, **kwargs)

    def calculate_fspace_uncertainty(self, fspace_folder, uncertainty_folder, epsilons, N, test_loader, test_size, num_classes, steps):
        # Helper function to get logits and probabilities for a given model
        if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
            @jax.jit
            def get_logits_probabilities(state, batch):
                inputs, labels = batch 
                logits = self.trainer.model(
                    inputs["input_ids"],
                    attention_mask = inputs.get("attention_mask", None),
                    params=state.params,
                    train=False,
                    dropout_rng=None).logits
                probabilities = jax.nn.softmax(logits)
                return logits, probabilities
        else:
            @jax.jit
            def get_logits_probabilities(state, batch):
                imgs, labels = batch
                variables = {'params': state.params} 
                if self.trainer.model.has_batchnorm:
                    variables['batch_stats'] = state.batch_stats
                logits = self.trainer.model.apply(variables, imgs, train=False, mutable=False, rngs=None)
                probabilities = jax.nn.softmax(logits)
                return logits, probabilities
        original_state = deepcopy(self.trainer.state) # Save original model state to restore later
        num_steps = len(steps)
        # Create save folder
        fspace_path = os.path.join(self.exp_path, fspace_folder)
        if not os.path.exists(fspace_path):
            os.makedirs(fspace_path)
        for epsilon_idx in range(len(epsilons)):
            # Check if already calculated
            result_path = os.path.join(fspace_path, f"epsilon_{epsilon_idx}.npz")
            if os.path.exists(result_path):
                print(f"Results for epsilon {epsilon_idx} already exist at {result_path}. Skipping calculation.")
                continue
            # Calculate for each epsilon 
            all_logits = np.zeros((2*N, test_size, num_classes, num_steps))
            all_probabilities = np.zeros((2*N, test_size, num_classes, num_steps))
            for init_idx in range(2*N):
                # Initialize checkpointer
                checkpoint_path = os.path.join(self.exp_path, uncertainty_folder, f"epsilon_{epsilon_idx}/checkpoints/{init_idx}/")
                if os.path.exists(checkpoint_path):
                    tmp_checkpointer = self.trainer.init_checkpointer({
                        "checkpoint_path": checkpoint_path,
                        "steps": [],
                        "checkpoint_interval": 12345
                    })
                else:
                    print(f"Checkpoint {checkpoint_path} not found. Skipping.")
                    continue
                for epoch_idx, epoch in enumerate(steps):
                    # Load model at epoch
                    if epoch not in tmp_checkpointer.all_steps():
                        print(f"Warning: Epoch {epoch} not found in checkpoints for {checkpoint_path}. Skipping.")
                        continue
                    tmp_state = tmp_checkpointer.restore(epoch, args=ocp.args.StandardRestore(self.trainer.state))
                    # Evaluate on test set to find logits and probabilities 
                    data_idx = 0
                    for batch in test_loader:
                        if hasattr(self.trainer.model_class, 'is_hf') and self.trainer.model_class.is_hf:
                            batch_size = batch[0]['input_ids'].shape[0]
                        else:
                            batch_size = batch[0].shape[0]
                        logits, probabilities = get_logits_probabilities(tmp_state, batch)
                        all_logits[init_idx, data_idx:data_idx+batch_size, :, epoch_idx] = logits
                        all_probabilities[init_idx, data_idx:data_idx+batch_size, :, epoch_idx] = probabilities
                        data_idx += batch_size
            # Save logits and probabilities for this epsilon
            np.savez(os.path.join(fspace_path, f"logits_{epsilon_idx}.npz"), logits=all_logits, probabilities=all_probabilities)
            y = np.concatenate([batch[1] for batch in test_loader], axis=0) # True labels for test set
            idxs = np.random.choice(2*N, size=(N, 2), replace=False)
            logit_cka = np.zeros((N, num_steps))
            prob_cka = np.zeros((N, num_steps))
            churn_vals = np.zeros((N, num_steps))
            min_max_normalized_churn_vals = np.zeros((N, num_steps))
            cohen_kappa_vals = np.zeros((N, num_steps))
            surrogate_churn_vals = np.zeros((N, num_steps))
            jsd_vals = np.zeros((N, num_steps))
            rsm_norm_vals = np.zeros((N, 4, num_steps))
            rsa_vals = np.zeros((N, num_steps))
            cka_vals = np.zeros((N, num_steps))
            distance_correlation_vals = np.zeros((N, num_steps))
            eos_vals = np.zeros((N, num_steps))
            gulp_vals = np.zeros((N, 4, num_steps))
            jaccard_similarity_vals = np.zeros((N, 2, 2, num_steps))
            hamilton_similarity_vals = np.zeros((N, 2, num_steps))
            rank_similarity_vals = np.zeros((N, 2, 2, num_steps))
            jac_rank_similarity_vals = np.zeros((N, 2, 2, num_steps))
            correlations = np.zeros((N, 2, num_steps)) # Store both correlation and p-value
            ensemble_changes = np.zeros((N, num_steps))
            logit_distances = np.zeros((N, num_steps))
            probability_distances = np.zeros((N, num_steps))
            procrustes_distances = np.zeros((N, num_steps))
            for epoch_idx in range(num_steps):
                for i, (idx1, idx2) in enumerate(idxs):
                    logits1 = all_logits[idx1, :, :, epoch_idx]
                    logits2 = all_logits[idx2, :, :, epoch_idx]
                    p1 = all_probabilities[idx1, :, :, epoch_idx]
                    p2 = all_probabilities[idx2, :, :, epoch_idx]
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
            np.savez(result_path, 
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
        # Restore original model state
        self.trainer.state = original_state
        
    def lr_sweep(self, *args, sweep_folder, lrs, train_loader, test_loader, num_epochs, num_trials, **kwargs):
        for lr in lrs:
            for init_idx in range(num_trials):
                # Check if already trained
                checkpoint_path = os.path.join(self.exp_path, sweep_folder, f"checkpoints/{lr}/{init_idx}/")
                log_path = os.path.join(self.exp_path, sweep_folder, f"logs/{lr}/{init_idx}/")
                if self.trainer.interval_unit == 'epoch':
                    last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs}/")
                elif self.trainer.interval_unit == 'step':
                    last_checkpoint_path = os.path.join(checkpoint_path, f"{num_epochs * len(train_loader)}/")
                if os.path.exists(checkpoint_path):
                    # Reached this batch
                    if os.path.exists(last_checkpoint_path):
                        # Finished this batch
                        continue
                    else:
                        print(f"Training from partially trained at {checkpoint_path}")
                # Train model on this learning rate
                kwargs['checkpointer_hparams']['checkpoint_path'] = checkpoint_path
                kwargs['logger_hparams']['log_path'] = log_path
                kwargs['optimizer_hparams']['lr'] = lr
                kwargs['seed'] = init_idx + 123 # Different seed for each trial
                train_classifier(*args, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, **kwargs)
                
                
    def lr_sweep_hpc(self, batch_size, dataset, label_noise, augment, train_size, test_size, walltime, mem, args_train, sweep_args):
        # Remove any data loaders
        if 'train_loader' in sweep_args:
            train_loader = args_train.pop('train_loader', None)
        if 'test_loader' in sweep_args:
            args_train.pop('test_loader', None)
        tmp_args_train = deepcopy(args_train)
        kwargss_all = []
        for lr in sweep_args["lrs"]:
            for init_idx in range(sweep_args["num_trials"]):
                # Check if already trained
                checkpoint_path = os.path.join(self.exp_path, sweep_args['sweep_folder'], f"checkpoints/{lr}/{init_idx}/")
                log_path = os.path.join(self.exp_path, sweep_args['sweep_folder'], f"logs/{lr}/{init_idx}/")
                if self.trainer.interval_unit == 'epoch':
                    last_checkpoint_path = os.path.join(checkpoint_path, f"{sweep_args['num_epochs']}/")
                elif self.trainer.interval_unit == 'step':
                    last_checkpoint_path = os.path.join(checkpoint_path, f"{sweep_args['num_epochs'] * len(train_loader)}/")
                if os.path.exists(checkpoint_path) and os.path.exists(last_checkpoint_path):
                    # Finished this batch
                    print(f"Learning rate {lr}, trial {init_idx} already trained. Skipping.")
                    continue
                tmp_args_train['optimizer_hparams']['lr'] = lr
                tmp_args_train['seed'] = init_idx + 123 # Different seed for each trial
                tmp_args_train['checkpointer_hparams']['checkpoint_path'] = checkpoint_path
                tmp_args_train['logger_hparams']['log_path'] = log_path
                all_args = {"args_train": tmp_args_train,
                            "batch_size": batch_size,
                            "dataset": dataset,
                            "label_noise": label_noise,
                            "augment": augment,
                            "train_size": train_size,
                            "test_size": test_size}
                # Check if arguments already pickled
                config_path = os.path.join(self.exp_path, sweep_args['sweep_folder'], f'configs/{lr}/{init_idx}/config.pkl')
                if os.path.exists(config_path):
                    print(f"Job already has pickled arguments. Skipping pickling.")
                else:
                    # Pickle all arguments 
                    if not os.path.exists(os.path.dirname(config_path)):
                        os.makedirs(os.path.dirname(config_path))
                    with open(config_path, "wb") as f:
                        pickle.dump(all_args, f)
                kwargss_all.append({'config_path': config_path})
        # Batch job on HPC
        script_name = "Code/helper_scripts/hpc_train.py"
        select = 1; ncpus = 1; ngpus = 0
        email = 'anly2178@uni.sydney.edu.au'
        job_path = njoin(os.path.abspath(os.getcwd()), 'PBSout')
        nstack = 1  
        CLUSTER = 'PHYSICS'
        commands, script_names, pbs_array_trues, kwargs_qsubs =\
                job_setup(script_name, kwargss_all,
                        ncpus=ncpus,
                        ngpus=ngpus,
                        select=select, 
                        walltime=walltime,
                        mem=mem,
                        email=email,
                        job_path=job_path,
                        nstack=nstack,
                        cluster=CLUSTER)    
        for i in range(len(commands)):
            qsub(f'{commands[i]} {script_names[i]}', pbs_array_trues[i], path=job_path, **kwargs_qsubs[i]) 
                
                
    def eos_analysis(self, *args, eos_folder, train_loader, test_loader, num_epochs, **kwargs):
        # Continue training, tracking leading Hessian eigenvalue and local Lyapunov exponents at each step
        checkpoint_path = os.path.join(self.exp_path, eos_folder, f"checkpoints/")
        log_path = os.path.join(self.exp_path, eos_folder, f"logs/")
        kwargs['checkpointer_hparams']['checkpoint_path'] = checkpoint_path
        kwargs['logger_hparams']['log_path'] = log_path
        init_dict = {
            'params': self.trainer.get_params(flat=False),
            'batch_stats': self.trainer.get_batch_stats(),
        }
        train_classifier(*args, train_loader=train_loader, test_loader=test_loader, num_epochs=num_epochs, eos_analysis=True, init_dict=init_dict, **kwargs)