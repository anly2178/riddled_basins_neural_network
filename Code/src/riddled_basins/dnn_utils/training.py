## Standard libraries
import os
import numpy as np
from typing import Any
from collections import defaultdict
from copy import deepcopy

# Progress bar
from tqdm.auto import tqdm

## JAX
import jax
import jax.numpy as jnp
from jax.tree_util import tree_flatten, tree_unflatten

## Flax (NN in JAX)
from flax import linen as nn
from flax.training import train_state

## Optax (Optimizers in JAX)
import optax

## Tensorflow
import tensorflow as tf
import tensorflow_datasets as tfds
tf.config.set_visible_devices([], 'GPU') # Ensure TF does not use GPU, which we want to reserve for JAX

## Orbax (Checkpointing in JAX)
import orbax.checkpoint as ocp
import orbax.checkpoint.checkpoint_managers as ocm

## Transformers
from transformers import AutoTokenizer

## Riddled basins library 
from .helpers import flatten_tree

class TrainState(train_state.TrainState):
    # A simple extension of TrainState to also include batch statistics
    batch_stats: Any
    key: Any
    
class TrainerModule:

    def __init__(self,
                model_class : nn.Module,
                model_hparams : dict,
                optimizer_name : str,
                optimizer_hparams : dict,
                logger_hparams: dict,
                checkpointer_hparams: dict,
                exmp_imgs : Any,
                seed=0,
                label_smoothing=0,
                regularisation='l2',
                model=None,
                interval_unit="epoch"):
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
            seed - Seed to use in the model initialization
            label_smoothing - Label smoothing value to use in the loss function
            regularisation - Regularisation type to use: 'l1' or 'l2'
            model - Optionally, a pre-initialized model can be passed in. If provided, model_hparams will be ignored.
            interval_unit - Whether to log at 'step' or 'epoch' intervals 
        """
        super().__init__()
        self.model_class = model_class
        self.model_hparams = model_hparams
        if 'dropout_rate' in model_hparams:
            self.dropout_rate = model_hparams['dropout_rate']
        else:
            self.dropout_rate = 0.0
        if model is not None:
            self.model = model
        else:
            # Create empty model. No parameters yet
            self.model = self.model_class(**self.model_hparams)
        self.optimizer_name = optimizer_name
        self.optimizer_hparams = optimizer_hparams
        self.seed = seed
        self.label_smoothing = label_smoothing
        self.regularisation = regularisation
        self.num_parallel = 1 # Number of models trained in parallel
        self.interval_unit = interval_unit 
        # Prepare logger
        self.log_dir = logger_hparams['log_path']
        self.logger = tf.summary.create_file_writer(self.log_dir)
        self.log_interval = logger_hparams['log_interval']
        # Initialize checkpointer
        self.checkpointer = self.init_checkpointer(checkpointer_hparams)
        # Create jitted training and eval functions
        self.create_functions()
        # Initialize model
        self.init_model(exmp_imgs)
        # Record layers in correct order
        self.layer_keys = self.get_layer_keys() 
        # Create EoS key for EoS analysis if needed
        self.eos_key = jax.random.PRNGKey(seed+123)

    def create_functions(self):
        if hasattr(self.model_class, 'is_hf') and self.model_class.is_hf: # If Huggingface model, use different loss function
            def calculate_loss(params, batch_stats, batch, dropout_train_key, train):
                # Batch stats not used in transformer
                inputs, labels = batch
                if train and self.dropout_rate > 0:
                    rngs = {'dropout': dropout_train_key} 
                else:
                    rngs = None
                logits = self.model(
                    inputs["input_ids"],
                    attention_mask = inputs.get("attention_mask", None),
                    params=params,
                    train=train,
                    dropout_rng=rngs["dropout"] if train else None).logits
                if self.label_smoothing == 0:
                    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
                    acc = (logits.argmax(axis=-1) == labels).mean()
                elif self.label_smoothing > 0:
                    num_classes = logits.shape[-1]
                    smoothed_labels = optax.smooth_labels(nn.activation.one_hot(labels, num_classes), self.label_smoothing)
                    loss = optax.softmax_cross_entropy(logits, smoothed_labels).mean()
                    acc = (logits.argmax(axis=-1) == labels).mean()
                else:
                    raise ValueError(f"Invalid label_smoothing value: {self.label_smoothing}")
                if self.regularisation == 'l1':
                    l1_penalty = self.optimizer_hparams['weight_decay'] * sum(jnp.sum(jnp.abs(p)) for p in jax.tree_util.tree_leaves(params))
                    loss += l1_penalty
                return loss, (acc, {'batch_stats': None})
        else:
            # Function to calculate the classification loss and accuracy for a model
            def calculate_loss(params, batch_stats, batch, dropout_train_key, train):
                imgs, labels = batch
                # Run model. During training, we need to update the BatchNorm statistics.
                if train and self.dropout_rate > 0:
                    rngs = {'dropout': dropout_train_key} 
                else:
                    rngs = None
                variables = {'params': params} 
                if self.model_class.has_batchnorm:
                    variables['batch_stats'] = batch_stats
                if self.model_class.has_batchnorm and train:
                    mutable = ['batch_stats']
                else:
                    mutable = False
                outs = self.model.apply(variables,
                                        imgs,
                                        train=train,
                                        mutable=mutable,
                                        rngs=rngs)
                logits, new_model_state = outs if self.model_class.has_batchnorm and train else (outs, {'batch_stats': None})
                if self.label_smoothing == 0:
                    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
                    acc = (logits.argmax(axis=-1) == labels).mean()
                elif self.label_smoothing > 0:
                    num_classes = logits.shape[-1]
                    smoothed_labels = optax.smooth_labels(nn.activation.one_hot(labels, num_classes), self.label_smoothing)
                    loss = optax.softmax_cross_entropy(logits, smoothed_labels).mean()
                    acc = (logits.argmax(axis=-1) == labels).mean()
                else:
                    raise ValueError(f"Invalid label_smoothing value: {self.label_smoothing}")
                if self.regularisation == 'l1':
                    l1_penalty = self.optimizer_hparams['weight_decay'] * sum(jnp.sum(jnp.abs(p)) for p in jax.tree_util.tree_leaves(params))
                    loss += l1_penalty
                return loss, (acc, new_model_state)
        # Train step function
        def train_step(state, batch, dropout_key):
            dropout_train_key = jax.random.fold_in(key=dropout_key, data=state.step) # Get new dropout key for this step
            def per_model_step(params, batch_stats, opt_state):
                (loss, (acc, new_model_state)), grads = \
                    jax.value_and_grad(calculate_loss, has_aux=True)(
                        params, batch_stats, batch, dropout_train_key, train=True
                    )
                updates, new_opt_state = state.tx.update(
                    grads, opt_state, params
                )
                new_params = optax.apply_updates(params, updates)
                return new_params, new_model_state['batch_stats'], new_opt_state, loss, acc
            if self.num_parallel > 1:
                new_params, new_batch_stats, new_opt_state, loss, acc = \
                    jax.vmap(per_model_step)(
                        state.params,
                        state.batch_stats,
                        state.opt_state
                    )
            else:
                new_params, new_batch_stats, new_opt_state, loss, acc = \
                    per_model_step(
                        state.params,
                        state.batch_stats,
                        state.opt_state
                    )
            new_state = state.replace(
                params=new_params,
                batch_stats=new_batch_stats,
                opt_state=new_opt_state
            ) 
            return new_state, loss, acc
        # EoS analysis function
        def eos_step(state, batch, dropout_key):
            dropout_train_key = jax.random.fold_in(key=dropout_key, data=state.step) 
            eos_train_key = jax.random.fold_in(key=self.eos_key, data=state.step) 
            def leading_eig(params, batch_stats, batch, dropout_train_key, num_iters=100):
                # Power iteration
                def hvp_fn(params, batch_stats, v, batch, dropout_train_key):
                    def loss_only(params):
                        loss, _ = calculate_loss(params, batch_stats, batch, dropout_train_key, train=True)
                        return loss
                    grad_fn = jax.grad(loss_only)
                    _, hv = jax.jvp(grad_fn, (params,), (v,))
                    return hv
                def tree_dot(a, b):
                    leaves_a = jax.tree_util.tree_leaves(a)
                    leaves_b = jax.tree_util.tree_leaves(b)
                    return sum(jnp.vdot(x, y) for x, y in zip(leaves_a, leaves_b))
                def tree_normalize(a):
                    norm = jnp.sqrt(tree_dot(a, a))
                    return jax.tree.map(lambda x: x / (norm + 1e-8), a)
                keys = jax.random.split(eos_train_key, len(jax.tree_util.tree_leaves(params)))
                v = jax.tree.map(
                    lambda p, k: jax.random.normal(k, p.shape),
                    params,
                    jax.tree_util.tree_unflatten(
                        jax.tree_util.tree_structure(params), keys
                    )
                )
                v = tree_normalize(v)
                for _ in range(num_iters):
                    hv = hvp_fn(params, batch_stats, v, batch, dropout_train_key)
                    v = tree_normalize(hv)
                hv = hvp_fn(params, batch_stats, v, batch, dropout_train_key)
                eigval = tree_dot(v, hv)
                return eigval
            def per_model_eos(params, batch_stats):
                eigval = leading_eig(params, batch_stats, batch, dropout_train_key)
                return eigval
            if self.num_parallel > 1:
                eigval = jax.vmap(per_model_eos)(state.params, state.batch_stats) 
            else:
                eigval = per_model_eos(state.params, state.batch_stats)
            return eigval
        # Eval function
        def eval_step(state, batch):
            def per_model_step(params, batch_stats):
                _, (acc, _) = calculate_loss(params, batch_stats, batch, dropout_train_key=None, train=False)
                return acc
            if self.num_parallel > 1:
                acc = jax.vmap(per_model_step)(state.params, state.batch_stats)
            else:
                acc = per_model_step(state.params, state.batch_stats)
            return acc
        # jit for efficiency
        self.train_step = jax.jit(train_step)
        self.eval_step = jax.jit(eval_step)
        self.eos_step = jax.jit(eos_step)

    def init_checkpointer(self, checkpointer_hparams):
        # Initialize checkpointer for saving and loading model
        options = ocp.CheckpointManagerOptions(
            save_decision_policy=ocm.save_decision_policy.AnySavePolicy([
                ocm.save_decision_policy.FixedIntervalPolicy(checkpointer_hparams['checkpoint_interval']),
                ocm.save_decision_policy.SpecificStepsPolicy(checkpointer_hparams['steps'])]
                                                    ),
            preservation_policy=ocm.preservation_policy.PreserveAll(),
            create=True)
        return ocp.CheckpointManager(checkpointer_hparams['checkpoint_path'], options=options)

    def init_model(self, exmp_imgs):
        # Create a deep copy of hparams
        opt_hparams = deepcopy(self.optimizer_hparams)
        # Initialize model
        init_rng = jax.random.PRNGKey(self.seed)
        _, dropout_key = jax.random.split(init_rng)
        if hasattr(self.model_class, 'is_hf') and self.model_class.is_hf: 
            # If Huggingface model, use pre-trained model
            self.init_params = self.model.params
            apply_fn = self.model.__call__
        else:
            variables = self.model.init(init_rng, exmp_imgs, train=True)
            self.init_params = variables['params']
            apply_fn = self.model.apply
        if self.model_class.has_batchnorm:
            self.init_batch_stats = variables['batch_stats']
        else:
            self.init_batch_stats = None
        # Initialize learning rate schedule and optimizer
        if self.optimizer_name.lower() == 'adam':
            opt_class = optax.adam
        elif self.optimizer_name.lower() == 'adamw':
            opt_class = optax.adamw
        elif self.optimizer_name.lower() == 'sgd':
            opt_class = optax.sgd
        else:
            assert False, f'Unknown optimizer "{opt_class}"'
        if 'accumulate_every' in opt_hparams:
            accumulate_every = opt_hparams.pop('accumulate_every')
        else:
            accumulate_every = 1
        if opt_class == optax.sgd and 'weight_decay' in opt_hparams and self.regularisation == 'l2':  # wd is integrated in adamw
            optimizer = optax.chain(optax.add_decayed_weights(opt_hparams.pop('weight_decay')), opt_class(opt_hparams.pop('lr'), **opt_hparams))
        else: 
            if self.regularisation == 'l1':
                opt_hparams.pop('weight_decay') # L1 automatically handled by loss function
            optimizer = opt_class(opt_hparams.pop('lr'), **opt_hparams)
        if accumulate_every > 1:
            optimizer = optax.MultiSteps(optimizer, every_k_schedule=accumulate_every)
        # Initialize training state
        self.state = TrainState.create(apply_fn=apply_fn,
                                    params=self.init_params,
                                    batch_stats=self.init_batch_stats,
                                    key=dropout_key,
                                    tx=optimizer)
            
        
    def init_multimodel(self, num_parallel, initializations=None, batch_stats=None):
        assert num_parallel > 1 and len(initializations) == num_parallel,\
            "num_parallel must be > 1 and match the number of initializations provided"
        self.num_parallel = num_parallel
        if initializations is None:
            initializations = [self.flatten_params(self.state.params) for _ in range(num_parallel)]
        if batch_stats is None:
            batch_stats = self.state.batch_stats
        # Initialize multiple models
        params_list = [
            self.unflatten_params(initializations[i])
            for i in range(len(initializations))
        ]
        # Stack trees across model axis
        stacked_params = jax.tree.map(lambda *xs: jnp.stack(xs), *params_list)
        # Duplicate batch stats across models
        stacked_batch_stats = jax.tree.map(
            lambda x: jnp.stack([x]*len(initializations)),
            batch_stats
        )
        # Duplicate optimizer state across models
        opt_state = jax.tree.map(
            lambda x: jnp.stack([x]*len(initializations)),
            self.state.opt_state
        )
        # Replace train state 
        self.state = self.state.replace(params=stacked_params, batch_stats=stacked_batch_stats, opt_state=opt_state)

    def train_model(self, train_loader, val_loader, latest_epoch=0, num_epochs=200, eos_analysis=False):
        # Track best eval accuracy
        if self.interval_unit == "step":
            eval_log_interval = 1 # Log every epoch
            step_factor = len(train_loader) # Conversion between epoch and step
        elif self.interval_unit == "epoch":
            eval_log_interval = self.log_interval
            step_factor = 1
        for epoch_idx in range(latest_epoch//step_factor + 1, num_epochs+1):
            self.train_epoch(train_loader, epoch=epoch_idx, eos_analysis=eos_analysis)
            if epoch_idx % eval_log_interval == 0:
                eval_acc = self.eval_model(val_loader)
                if eval_acc.ndim == 0: # If single model, make it iterable
                    eval_acc = [eval_acc]
                for model_idx, val in enumerate(eval_acc): 
                    with self.logger.as_default():
                        tf.summary.scalar(f'eval/acc/model_{model_idx}', val, step=epoch_idx * step_factor)
                tf.summary.flush()
            if self.interval_unit == "epoch": # Checkpointing inside train_epoch for step interval
                self.checkpointer.save(epoch_idx, args=ocp.args.StandardSave(self.state))
        # Save final model
        self.checkpointer.wait_until_finished()
        if num_epochs * step_factor not in self.checkpointer.all_steps():
            self.checkpointer.save(num_epochs * step_factor, args=ocp.args.StandardSave(self.state), force=True)
        
    def train_epoch(self, train_loader, epoch, eos_analysis=False):
        def log_fn(step, get_avg=True):
            for key in metrics:
                if get_avg:
                    avg_val = np.stack(jax.device_get(metrics[key])).mean(axis=0) # Mean across batches
                    if avg_val.ndim == 0: # If single model, make it iterable
                        avg_val = [avg_val]
                    for model_idx, val in enumerate(avg_val):
                        with self.logger.as_default():
                            tf.summary.scalar(f'train/{key}/model_{model_idx}', val, step=step)
                else: # Get latest value
                    latest_val = jax.device_get(metrics[key][-1])
                    if latest_val.ndim == 0: # If single model, make it iterable
                        latest_val = [latest_val]
                    for model_idx, val in enumerate(latest_val):
                        with self.logger.as_default():
                            tf.summary.scalar(f'train/{key}/model_{model_idx}', val, step=step)
        # Train model for one epoch, and log avg loss and accuracy
        metrics = defaultdict(list)
        # for batch in tqdm(train_loader, desc='Training', leave=False):
        step = (epoch-1) * len(train_loader)
        for batch in train_loader:
            self.state, loss, acc = self.train_step(self.state, batch, self.state.key)
            metrics['loss'].append(loss)
            metrics['acc'].append(acc)
            step += 1
            if self.interval_unit == "step":
                # Log training metrics
                log_fn(step, get_avg=False) 
                self.checkpointer.save(step, args=ocp.args.StandardSave(self.state))
        if self.interval_unit == "epoch":
            log_fn(epoch, get_avg=True)
        if eos_analysis: 
            # Eigval corresponds to next step (but with last batch) since state updated
            # In principle, should not affect result for fullbatch GD
            eigvals = self.eos_step(self.state, batch, self.state.key)
            if eigvals.ndim == 0: # If single model, make it iterable
                eigvals = [eigvals]
            for model_idx, eigval in enumerate(eigvals):
                with self.logger.as_default():
                    tf.summary.scalar(f'train/eigval/model_{model_idx}', eigval, step=epoch)

    def eval_model(self, data_loader):
        # Test model on all images of a data loader and return avg loss
        correct_class, count = None, 0
        for batch in data_loader:
            if hasattr(self.model_class, 'is_hf') and self.model_class.is_hf:
                batch_size = batch[0]["input_ids"].shape[0]
            else:
                batch_size = batch[0].shape[0]
            acc = self.eval_step(self.state, batch)
            if correct_class is None: # Ensure correct shape if num_parallel > 1
                correct_class = acc * batch_size
            else:
                correct_class += acc * batch_size
            count += batch_size
        eval_acc = correct_class / count
        return eval_acc
    
    def get_layer_keys(self):
        # Get the keys of the layers in the correct order
        params = self.get_params(flat=False)
        layer_keys = []
        for key in params.keys():
            layer_keys.append(key)
        return layer_keys
    
    def flatten_params(self, params):
        return flatten_tree(params)
    
    def get_params(self, flat=False):
        params = self.state.params
        if flat:
            return self.flatten_params(params)
        else:
            return params
        
    def get_batch_stats(self):
        return self.state.batch_stats
    
    def get_optimizer(self):
        return self.state.tx
    
    def get_neurons_in_layer(self, layer_key):
        layer_key_parts = layer_key.split('_')
        if len(layer_key_parts) == 2:
            layer_type, layer_num = layer_key_parts
        else:
            layer_type = layer_key_parts[0]
            layer_num = 0
        layer_num = int(layer_num)
        params = self.get_params(flat=False)
        # BERT model
        if hasattr(self.model_class, 'is_hf') and self.model_class.is_hf:
            # Attention query and key, use convention: QK_layer_num
            if layer_type == 'QK':
                params = params['bert']['encoder']['layer'][str(layer_num)]['attention']['self']
                neurons = jnp.concatenate([
                    params['query']['kernel'].T, 
                    params['key']['kernel'].T,
                    params['query']['bias'][:,np.newaxis],
                    params['key']['bias'][:,np.newaxis]]
                    , axis=1) 
            # Attention value, use convention: V_layer_num
            elif layer_type == 'V':
                params = params['bert']['encoder']['layer'][str(layer_num)]['attention']
                neurons = jnp.concatenate([
                    params['self']['value']['kernel'].T, 
                    params['self']['value']['bias'][:,np.newaxis],
                    params['output']['dense']['kernel']]
                    , axis=1) 
            # Attention output, use convention: O_layer_num
            elif layer_type == 'O':
                params = params
                neurons = jnp.concatenate([
                    params['bert']['encoder']['layer'][str(layer_num)]['attention']['output']['dense']['kernel'].T, 
                    params['bert']['encoder']['layer'][str(layer_num)]['attention']['output']['dense']['bias'][:,np.newaxis],
                    params['bert']['encoder']['layer'][str(layer_num)]['attention']['output']['LayerNorm']['scale'][:,np.newaxis],
                    params['bert']['encoder']['layer'][str(layer_num)]['attention']['output']['LayerNorm']['bias'][:,np.newaxis],
                    params['bert']['encoder']['layer'][str(layer_num)]['intermediate']['dense']['kernel']]
                    , axis=1) 
                # Concatenate residually connected layer
                if layer_num > 0: # FF in last layer
                    neurons = jnp.concatenate([
                        neurons,
                        params['bert']['encoder']['layer'][str(layer_num-1)]['output']['dense']['kernel'].T, 
                        params['bert']['encoder']['layer'][str(layer_num-1)]['output']['dense']['bias'][:,np.newaxis],
                        params['bert']['encoder']['layer'][str(layer_num-1)]['output']['LayerNorm']['scale'][:,np.newaxis],
                        params['bert']['encoder']['layer'][str(layer_num-1)]['output']['LayerNorm']['bias'][:,np.newaxis]]
                        , axis=1)
                else: # Embeddings
                    neurons = jnp.concatenate([
                        neurons,
                        params['bert']['embeddings']['word_embeddings']['embedding'].T,
                        params['bert']['embeddings']['position_embeddings']['embedding'].T,
                        params['bert']['embeddings']['token_type_embeddings']['embedding'].T,
                        params['bert']['embeddings']['LayerNorm']['scale'][:,np.newaxis],
                        params['bert']['embeddings']['LayerNorm']['bias'][:,np.newaxis]]
                        , axis=1)
            elif layer_type == 'FF1': # Feedforward 1, use convention FF1_layer_num
                params = params['bert']['encoder']['layer'][str(layer_num)]
                neurons = jnp.concatenate([
                    params['intermediate']['dense']['kernel'].T, 
                    params['intermediate']['dense']['bias'][:,np.newaxis],
                    params['output']['dense']['kernel']]
                    , axis=1)
            elif layer_type == 'FF2': # Feedforward 2, use convention FF2_layer_num
                params = params['bert']['encoder']['layer'][str(layer_num)]
                neurons = jnp.concatenate([
                    params['output']['dense']['kernel'].T, 
                    params['output']['dense']['bias'][:,np.newaxis],
                    params['output']['LayerNorm']['scale'][:,np.newaxis],
                    params['output']['LayerNorm']['bias'][:,np.newaxis]]
                    , axis=1)
            elif layer_type == 'pooler':
                neurons = jnp.concatenate([
                    params['bert']['pooler']['dense']['kernel'].T, 
                    params['bert']['pooler']['dense']['bias'][:,np.newaxis],
                    params['classifier']['kernel']]
                    , axis=1)
            elif layer_type == 'classifier':
                neurons = jnp.concatenate([
                    params['classifier']['kernel'].T, 
                    params['classifier']['bias'][:,np.newaxis]]
                    , axis=1)
        else: # Standard CNN or MLP, use convention: layer_type_layer_num, e.g. Dense_0, Conv_1
            params_in = params[layer_type + f"_{layer_num}"]
            params_out = params[layer_type + f"_{layer_num+1}"]
            if layer_type == 'Dense':
                win = params_in['kernel'].T # Incoming weights
                wout = params_out['kernel']
            elif layer_type == 'Conv':
                win = params_in['kernel']
                win = jnp.transpose(win, [3,2,0,1]) # Rearrange to [out_channels, in_channels, kernel_h, kernel_w]
                win = win.reshape(win.shape[0],-1) # Flatten to [out_channels, in_channels*kernel_h*kernel_w]
                wout = params_out['kernel']
                wout = jnp.transpose(wout, [2,3,0,1]) # Rearrange to [in_channels, out_channels, kernel_h, kernel_w]
                wout = wout.reshape(wout.shape[0], -1) # Flatten to [in_channels, out_channels*kernel_h*kernel_w]
            # Check if there are biases
            if 'bias' in params_in.keys(): 
                win = jnp.concatenate((win, params_in['bias'][:,np.newaxis]), axis=1)
            # Check if there are batchnorm
            next_is_bn, next_key = self.next_is_batchnorm(layer_key)
            if next_is_bn:
                win = jnp.concatenate((win, params[next_key]['scale'][:,np.newaxis]), axis=1)
                win = jnp.concatenate((win, params[next_key]['bias'][:,np.newaxis]), axis=1)
            neurons = jnp.concatenate((win, wout), axis=1)
            # If there is residual connection, connect to preceding neurons
            if hasattr(self.model_class, 'residuals'):
                l1_keys = [l1_key for l1_key, _ in self.model_class.residuals]
                l2_keys = [l2_key for _, l2_key in self.model_class.residuals]
                if layer_key in l2_keys:
                    idx = l2_keys.index(layer_key)
                    l1_key = l1_keys[idx]
                    l1_neurons = self.get_neurons_in_layer(l1_key)
                    neurons = jnp.concatenate((neurons, l1_neurons), axis=1)
        return neurons

    def unflatten_params(self, flat_params):
        leaves, treedef = tree_flatten(self.get_params(flat=False))
        start = 0
        new_leaves = []
        for leaf in leaves:
            size = leaf.size  
            new_leaves.append(flat_params[start:start + size].reshape(leaf.shape))
            start += size
        return tree_unflatten(treedef, new_leaves)

    def load_params(self, params, flat=False):
        if flat: # Unflatten
            params = self.unflatten_params(params)
        self.state = self.state.replace(params=params)
        
    def load_batch_stats(self, batch_stats):
        self.state = self.state.replace(batch_stats=batch_stats)
        
    def load_optimizer(self, optimizer):
        self.state = self.state.replace(tx=optimizer)
        
    def find_zero_neurons(self, threshold=1e-3, absolute_threshold=False):
        # Find zero neurons for sign symmetry
        # Considered vanishing if norm * threshold < mean norm of all neurons in the layer
        def helper_fn(layer_key, layer_keys, neuron_idxs, neuron_norms):
            try:
                neurons = self.get_neurons_in_layer(layer_key)
            except KeyError:
                raise KeyError(f"Layer {layer_key} not found in model parameters")
            norms = np.linalg.norm(neurons, axis=-1)
            for idx, norm in enumerate(norms):
                threshold_val = threshold if absolute_threshold else threshold * np.mean(norms)
                if norm < threshold_val:
                    layer_keys.append(layer_key)
                    neuron_idxs.append(idx)
                    neuron_norms.append(norm)
            return layer_keys, neuron_idxs, neuron_norms
        layer_keys = []
        neuron_idxs = []
        neuron_norms = []
        if hasattr(self.model_class, 'is_hf') and self.model_class.is_hf:
            for layer_num in range(12):
                for layer_type in ["QK", "V", "FF1"]:
                    layer_keys, neuron_idxs, neuron_norms = helper_fn(f"{layer_type}_{layer_num}", layer_keys, neuron_idxs, neuron_norms)
            layer_keys, neuron_idxs, neuron_norms = helper_fn("pooler", layer_keys, neuron_idxs, neuron_norms) 
            layer_keys, neuron_idxs, neuron_norms = helper_fn("classifier", layer_keys, neuron_idxs, neuron_norms) 
        else:
            for layer_type in ['Conv', 'Dense']:
                layer_num = 0
                while True:
                    try:
                        helper_fn(f"{layer_type}_{layer_num}", layer_keys, neuron_idxs, neuron_norms)
                        layer_num += 1
                    except KeyError:
                        break
        print(f"Found {len(layer_keys)} zero neurons")
        for layer_key, neuron_idx, neuron_norm in zip(layer_keys, neuron_idxs, neuron_norms):
            print(f"Layer {layer_key}, Neuron {neuron_idx}, Norm {neuron_norm}")
        return {"layer_keys": layer_keys, "neuron_idxs": neuron_idxs, "neuron_norms": neuron_norms}
    
    def find_matching_neurons(self, threshold=1e-3, max_neurons=128, normalize=False, absolute_threshold=False):
        # Find matching neurons for permutation symmetry
        # Considered matching if difference < threshold
        # Limited to layers with <= max_neurons neurons to avoid memory issues
        def helper_fn(layer_type, layer_num, layer_keys, neuron_idxs, neuron_differences, neuron_sign_differences):
            if layer_num is None:
                layer_key = layer_type
            else:
                layer_key = f"{layer_type}_{layer_num}"
            try:
                neurons = self.get_neurons_in_layer(layer_key)
            except KeyError:
                raise KeyError(f"Layer {layer_key} not found in model parameters")
            if neurons.shape[0] > max_neurons:
                print(f"To limit memory consumption, only layers with <= {max_neurons} neurons are plotted.")
                print(f"Layer {layer_key} has {neurons.shape[0]} neurons, skipping.")
                return layer_keys, neuron_idxs, neuron_sign_differences
            norms = np.sum(neurons**2, axis=-1)
            D_minus = np.sqrt(np.maximum(norms[:, None] + norms[None, :] - 2 * neurons @ neurons.T, 0))
            D_minus[np.diag_indices_from(D_minus)] = 0
            if normalize:
                D_minus = 2 * D_minus**2 / (norms[:, None] + norms[None, :])
            if (self.model_class.act_fn == nn.tanh and (not self.model_class.has_batchnorm)) or (layer_type in ['V', 'pooler']):
                # If activation is not odd, or batch normalization is present, P_- invariant subspace does not exist
                D_plus = np.sqrt(np.maximum(norms[:, None] + norms[None, :] + 2 * neurons @ neurons.T, 0))
                if normalize:
                    D_plus = 2 * D_plus**2 / (norms[:, None] + norms[None, :])
                Ds = [D_minus, D_plus]
                D_signs = ['-', '+']
                neuron_sign_diffs = [+1, -1]
            else:
                Ds = [D_minus]
                D_signs = ['-']
                neuron_sign_diffs = [+1]
            for D, D_sign, neuron_sign_diff in zip(Ds, D_signs, neuron_sign_diffs):
                threshold_val = threshold if absolute_threshold else threshold * np.mean(D[np.triu(np.ones_like(D), k=1).astype(bool)]) # Ignore diagonal
                idxs = np.where(D < threshold_val)
                for i in range(len(idxs[0])):
                    idx_i = idxs[0][i]
                    idx_j = idxs[1][i]
                    if idx_i >= idx_j:
                        continue
                    print(rf"{layer_type} layer {layer_num}: $P_{{{idx_i},{idx_j}}}$; $\Vert w_{{{idx_i}}} {D_sign} w_{{{idx_j}}} \Vert$ = {D[idx_i, idx_j]}")
                    layer_keys.append(layer_key)
                    neuron_idxs.append((idx_i, idx_j))
                    neuron_differences.append(D[idx_i, idx_j])
                    neuron_sign_differences.append(neuron_sign_diff)
            return layer_keys, neuron_idxs, neuron_differences, neuron_sign_differences

        layer_keys = []
        neuron_idxs = []
        neuron_differences = []
        neuron_sign_differences = []
        if hasattr(self.model_class, 'is_hf') and self.model_class.is_hf:
            for layer_num in range(12):
                for layer_type in ["QK", "V", "O", "FF1", "FF2"]:
                    helper_fn(layer_type=layer_type, 
                              layer_num=layer_num, 
                              layer_keys=layer_keys, 
                              neuron_idxs=neuron_idxs, 
                              neuron_differences=neuron_differences, 
                              neuron_sign_differences=neuron_sign_differences)
            for layer_type in ["pooler", "classifier"]:
                helper_fn(layer_type=layer_type, 
                            layer_num=None, 
                            layer_keys=layer_keys, 
                            neuron_idxs=neuron_idxs, 
                            neuron_differences=neuron_differences, 
                            neuron_sign_differences=neuron_sign_differences)
        else:
            for layer_type in ['Conv', 'Dense']:
                layer_num = 0
                while True:
                    try:
                        helper_fn(layer_type=layer_type, 
                                layer_num=layer_num, 
                                layer_keys=layer_keys, 
                                neuron_idxs=neuron_idxs, 
                                neuron_differences=neuron_differences, 
                                neuron_sign_differences=neuron_sign_differences)
                        layer_num += 1
                    except KeyError:
                        break
        return {"layer_keys": layer_keys, "neuron_idxs": neuron_idxs, "neuron_differences": neuron_differences, "neuron_sign_differences": neuron_sign_differences}
        
    def get_destination(self, symmetry, threshold=1e-3, absolute_threshold=True, max_neurons=128, normalize=False):
        # Return bool array representing the destination based on symmetry type: "sign" or "permutation"
        # For permutation, bool array calculated for neurons in layers with <= max_neurons neurons to avoid memory issues
        def helper_fn(symmetry, neurons):
            if symmetry == "sign":
                norms = np.linalg.norm(neurons, axis=-1)
                mean_norm = np.mean(norms)
                threshold_val = threshold if absolute_threshold else threshold * mean_norm
                return norms <= threshold_val
            elif symmetry == "permutation":
                if neurons.shape[0] > max_neurons:
                    print(f"Layer {layer_key} has {neurons.shape[0]} neurons, which is > max_neurons={max_neurons}, skipping.")
                    return None
                norms = np.sum(neurons**2, axis=-1)
                D_minus = np.sqrt(np.maximum(norms[:, None] + norms[None, :] - 2 * neurons @ neurons.T, 0))
                D_minus[np.diag_indices_from(D_minus)] = 0
                D_plus = np.sqrt(np.maximum(norms[:, None] + norms[None, :] + 2 * neurons @ neurons.T, 0))
                for D in [D_minus, D_plus]:
                    if normalize:
                        D = 2 * D**2 / (norms[:, None] + norms[None, :])
                    D = D[np.tril_indices(D.shape[0], k=-1)] # Flatten lower triangle
                    threshold_val = threshold if absolute_threshold else threshold * np.mean(D)
                    return D <= threshold_val
        destination = []
        if hasattr(self.model_class, 'is_hf') and self.model_class.is_hf:
            for layer_num in range(12):
                if symmetry == "sign":
                    layer_types = ["QK", "V", "FF1"]
                elif symmetry == "permutation":
                    layer_types = ["QK", "V", "O", "FF1", "FF2"]
                for layer_type in layer_types:
                    layer_key = f"{layer_type}_{layer_num}"
                    neurons = self.get_neurons_in_layer(layer_key)
                    destination.append(helper_fn(symmetry, neurons))
            for layer_type in ["pooler", "classifier"]:
                layer_key = layer_type
                neurons = self.get_neurons_in_layer(layer_key)
                destination.append(helper_fn(symmetry, neurons))
        else:
            for layer_type in ['Conv', 'Dense']:
                layer_num = 0
                while True:
                    try:
                        layer_key = f"{layer_type}_{layer_num}"
                        neurons = self.get_neurons_in_layer(layer_key)
                        destination.append(helper_fn(symmetry, neurons))
                        layer_num += 1
                    except KeyError:
                        break
        destination = [d for d in destination if d is not None] # Remove skipped layers
        return np.concatenate(destination).astype(bool)
        
    def next_is_batchnorm(self, layer_key):
        key_idx = self.layer_keys.index(layer_key)
        next_key = self.layer_keys[key_idx + 1]
        if 'BatchNorm' in next_key:
            return True, next_key
        else:
            return False, next_key
    
def load_dataset(batch_size, dataset="mnist", label_noise=0, augment=False, train_size=None, test_size=None, model_name_or_path=None, data_dir=None):
    # Data augmentation function
    def augment_function(image, label, cutout_dim=(8,8)):
        """Performs data augmentation."""
        image = tf.image.resize_with_crop_or_pad(image, 40, 40)
        image = tf.image.random_crop(image, [tf.shape(image)[0], 32, 32, 3])
        image = tf.image.random_flip_left_right(image)
        return image, label
    if dataset == "mnist":
        # Preprocessing functions
        def preprocess_train(image, label, label_noise=0):
            image = tf.cast(image, tf.float32) / 255.0
            image = (image - 0.1307) / 0.3081
            image = tf.pad(image, [[2, 2], [2, 2], [0, 0]])  # Pad to 32x32x1
            if label_noise > 0:
                if tf.random.uniform(shape=[], minval=0, maxval=1) < label_noise:
                    wrong_labels = tf.concat(
                        [tf.range(0, label), tf.range(label + 1, 10)],
                        axis=0
                    )
                    rand_idx = tf.random.uniform(shape=[], maxval=9, dtype=tf.int32)
                    label = tf.gather(wrong_labels, rand_idx)
            return image, label
        def preprocess_test(image, label):
            image = tf.cast(image, tf.float32) / 255.0
            image = (image - 0.1307) / 0.3081
            image = tf.pad(image, [[2, 2], [2, 2], [0, 0]])
            return image, label
        # Load data
        train_loader, test_loader = tfds.load(
            "mnist", split=["train", "test"], as_supervised=True, data_dir=data_dir
        )
        train_old_samples_per_class = 6000
        test_old_samples_per_class = 1000
        num_classes = 10
    elif dataset == "cifar10":
        CIFAR10_MEAN = tf.constant([0.4914, 0.4822, 0.4465], dtype=tf.float32)
        CIFAR10_STD  = tf.constant([0.2470, 0.2435, 0.2616], dtype=tf.float32)
        # Preprocessing functions
        def preprocess_train(image, label, label_noise=0):
            image = tf.cast(image, tf.float32) / 255.0
            image = (image - CIFAR10_MEAN) / CIFAR10_STD  # channel-wise normalize
            if label_noise > 0:
                if tf.random.uniform(shape=[], minval=0, maxval=1) < label_noise:
                    wrong_labels = tf.concat(
                        [tf.range(0, label), tf.range(label + 1, 10)],
                        axis=0
                    )
                    rand_idx = tf.random.uniform(shape=[], maxval=9, dtype=tf.int32)
                    label = tf.gather(wrong_labels, rand_idx)
            return image, label
        def preprocess_test(image, label):
            image = tf.cast(image, tf.float32) / 255.0
            image = (image - CIFAR10_MEAN) / CIFAR10_STD
            return image, label
        
        # Load data
        train_loader, test_loader= tfds.load(
            "cifar10", split=["train", "test"], as_supervised=True, data_dir=data_dir
        )
        train_old_samples_per_class = 5000
        test_old_samples_per_class = 1000
        num_classes = 10
    elif dataset == "imdb_reviews":
        # Preprocessing functions
        def tokenize(text, label):
            tokens = tokenizer(
                text.numpy().decode("utf-8"),
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )
            return tokens["input_ids"], tokens["attention_mask"], label
        def tf_tokenize(text, label):
            input_ids, attention_mask, label = tf.py_function(
                tokenize,
                [text, label],
                Tout=[tf.int32, tf.int32, tf.int64],
            )

            input_ids.set_shape([max_length])
            attention_mask.set_shape([max_length])
            label.set_shape([])

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }, label
        def preprocess_train(text, label, label_noise=0):
            assert label_noise == 0, "Label noise not implemented for text dataset"
            return tf_tokenize(text, label)
        def preprocess_test(text, label):
            return tf_tokenize(text, label)
        
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        max_length = tokenizer.model_max_length
        train_loader, test_loader = tfds.load(
            "imdb_reviews", split=["train", "test"], as_supervised=True, data_dir=data_dir
        )
        train_old_samples_per_class = 12500
        test_old_samples_per_class = 12500
        num_classes = 2
    # Subsample
    if train_size is not None:
        train_loader = balanced_subsample(
            train_loader,
            num_classes=num_classes,
            old_samples_per_class=train_old_samples_per_class,
            new_samples_per_class=train_size // num_classes,
            label_key="label",
            seed=42
        )
    if test_size is not None:
        test_loader = balanced_subsample(
            test_loader,
            num_classes=num_classes,
            old_samples_per_class=test_old_samples_per_class,
            new_samples_per_class=test_size // num_classes,
            label_key="label",
            seed=42
        )
    # Preprocess
    train_loader = train_loader.map(lambda input, label: preprocess_train(input, label, label_noise=label_noise))
    test_loader = test_loader.map(preprocess_test)
    
    # Batch and augment
    train_loader = (train_loader
                    .cache()
                    .shuffle(10_000, reshuffle_each_iteration=True)
                    .batch(batch_size, drop_remainder=True))
    if augment:
        train_loader = train_loader.map(augment_function, num_parallel_calls=tf.data.AUTOTUNE)
    train_loader = train_loader.prefetch(tf.data.AUTOTUNE)
    test_loader = test_loader.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    # Convert to NumPy
    train_loader = tfds.as_numpy(train_loader)
    test_loader = tfds.as_numpy(test_loader)
    return train_loader, test_loader 

# Subsampling with balanced classes
def balanced_subsample(ds, num_classes, old_samples_per_class, new_samples_per_class, label_key="label", seed=0):
    """Return a dataset with exactly samples_per_class per class."""
    subsets = []
    for c in range(num_classes):
        ds_c = (
            ds
            .filter(lambda image, label: tf.equal(label, c))
            .shuffle(old_samples_per_class, seed=seed, reshuffle_each_iteration=False)
            .take(new_samples_per_class)
        )
        subsets.append(ds_c)
    ds_balanced = subsets[0]
    for ds_c in subsets[1:]:
        ds_balanced = ds_balanced.concatenate(ds_c)
    return ds_balanced.shuffle(num_classes * new_samples_per_class, seed=seed, reshuffle_each_iteration=False)

def load_classifier(*args, epoch, **kwargs):
    # Create a trainer module with specified hyperparameters
    trainer = TrainerModule(*args, **kwargs)
    # Check if checkpoint for specified epoch exists, and if so, load model from that checkpoint
    all_epochs = trainer.checkpointer.all_steps()
    if epoch not in all_epochs:
        print(f"Checkpoint for epoch {epoch} does not exist.")
        if len(all_epochs) == 0:
            print("No checkpoints found, returning untrained model.")
            return trainer
        else:
            print("Available epochs with checkpoints:", all_epochs)
            last_epoch = all_epochs[-1]
            print(f"Loading latest checkpoint from epoch {last_epoch} instead.")
            trainer.state = trainer.checkpointer.restore(last_epoch, args=ocp.args.StandardRestore(trainer.state))
            return trainer
    else:
        print(f"Loading checkpoint from epoch {epoch}.")
        trainer.state = trainer.checkpointer.restore(epoch, args=ocp.args.StandardRestore(trainer.state))
    return trainer

def train_classifier(*args, train_loader, test_loader, num_epochs=20, init_dict=None, eos_analysis=False, **kwargs):
    print("Device:", jax.devices()[0])
    # Create a trainer module with specified hyperparameters
    trainer = TrainerModule(*args, **kwargs)
    # If initialization is provided, load it into the model
    if init_dict is not None:
        trainer.state = trainer.state.replace(
            **init_dict
        )
    # Check if checkpoint exists. If so, load model from checkpoint.
    latest_step = trainer.checkpointer.latest_step()
    if trainer.interval_unit == "epoch":
        last_step = num_epochs
    elif trainer.interval_unit == "step":
        last_step = num_epochs * len(train_loader)
    if latest_step is not None and latest_step < last_step:
        print(f"Checkpoint for step {latest_step} already exists, loading model from that checkpoint.")
        trainer.state = trainer.checkpointer.restore(latest_step, args=ocp.args.StandardRestore(trainer.state))
        trainer.train_model(train_loader, test_loader, latest_epoch=latest_step, num_epochs=num_epochs, eos_analysis=eos_analysis)
    else:
        trainer.train_model(train_loader, test_loader, latest_epoch=0, num_epochs=num_epochs, eos_analysis=eos_analysis)
    # Test trained model
    test_acc = trainer.eval_model(test_loader)
    return trainer, {'test': test_acc}

def train_multiclassifier(*args, initializations, batch_stats, train_loader, test_loader, num_epochs=20, **kwargs):
    # Create multiple models in one trainer
    trainer = TrainerModule(*args, **kwargs)
    # Init must be performed before loading checkpoint to prevent shape mismatch error thrown by orbax
    trainer.init_multimodel(len(initializations), initializations, batch_stats)
    # Check if checkpoint exists. If so, load model from checkpoint.
    latest_step = trainer.checkpointer.latest_step()
    if latest_step is not None and latest_step < num_epochs:
        print(f"Checkpoint for epoch {latest_step} already exists, loading model from that checkpoint.")
        trainer.state = trainer.checkpointer.restore(latest_step, args=ocp.args.StandardRestore(trainer.state))
    else:
        latest_step = 0
    trainer.train_model(train_loader, test_loader, latest_epoch=latest_step, num_epochs=num_epochs)
    # Test trained models
    test_acc = trainer.eval_model(test_loader)
    return trainer, {'test': test_acc}