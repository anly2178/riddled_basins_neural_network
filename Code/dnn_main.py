import hashlib
import os
import re 
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import numpy as np
import jax
import jax.numpy as jnp
from jax.tree_util import tree_flatten, tree_unflatten
import tensorflow_datasets as tfds
import tensorflow as tf
# import tensorflow_models as tfm
import flax.linen as nn
from flax.training.train_state import TrainState
from flax.core import unfreeze
import optax
from tqdm import tqdm
from functools import partial
import gc
from qsub_parser import *
from qsub_parser import job_setup
from constants import DROOT, CLUSTER, RT
from mutils import njoin
from typing import Callable

# For deterministic operations if using GPU
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=true' 

# # Custom TrainState to include dropout key
# class TrainState(TrainState):
#     batch_stats: dict = None

# Load the dataset
def load_dataset(batch_size, dataset="mnist", label_noise=0, augment=True, train_size=None, test_size=None):
    if dataset == "mnist":
        def preprocess_train(example, label_noise=0): # With one-hot
            image = tf.cast(example["image"], tf.float32) / 255.0
            image = (image - 0.1307) / 0.3081
            image = tf.pad(image, [[2, 2], [2, 2], [0, 0]])  # Pad to 32x32x1
            label = example["label"]
            if label_noise > 0:
                if tf.random.uniform(shape=[], minval=0, maxval=1) < label_noise:
                    # Sample a wrong label uniformly (excluding the current label)
                    wrong_labels = tf.concat([tf.range(0, label), tf.range(label + 1, 10)], axis=0)
                    rand_idx = tf.random.uniform(shape=[], maxval=9, dtype=tf.int32)
                    new_label = tf.gather(wrong_labels, rand_idx)
                    label = new_label
            return {"image": image, "label": label}
        def preprocess_test(example):
            image = tf.cast(example["image"], tf.float32) / 255.0
            image = (image - 0.1307) / 0.3081
            image = tf.pad(image, [[2, 2], [2, 2], [0, 0]])
            return {"image": image, "label": example["label"]}
        ds_builder = tfds.builder("mnist")
        ds_builder.download_and_prepare()
        read_config = tfds.ReadConfig(shuffle_seed=0)
        train_ds = ds_builder.as_dataset(split="train", shuffle_files=True, read_config=read_config)
        # test_ds = ds_builder.as_dataset(split="test", batch_size=-1)
        test_ds = ds_builder.as_dataset(split="test")
        # Preprocess 
        train_ds = train_ds.map(lambda x: preprocess_train(x, label_noise=label_noise))
        test_ds = test_ds.map(lambda x: preprocess_test(x))
        # # Preprocess test set
        # test_ds["image"] = (tf.cast(test_ds["image"], tf.float32) / 255.0 - 0.1307) / 0.3081
        # test_ds["image"] = tf.pad(test_ds["image"], [[0, 0], [2, 2], [2, 2], [0, 0]])
        # Subsample 
        if train_size is not None:
            train_ds = balanced_subsample(train_ds, num_classes=10, old_samples_per_class=6000, new_samples_per_class=train_size//10, label_key="label", seed=0)
        if test_size is not None:
            test_ds = balanced_subsample(test_ds, num_classes=10, old_samples_per_class=1000, new_samples_per_class=test_size//10, label_key="label", seed=0)
        # One-hot
        train_ds = train_ds.map(lambda x: {"image": x["image"], "label": tf.one_hot(x["label"], 10)})
        # Batch
        train_ds = train_ds.batch(batch_size)
        # To numpy
        train_ds = tfds.as_numpy(train_ds)
        test_ds = tfds.as_numpy(test_ds)
        # Convert test_ds to dictionary
        test_ds = list(test_ds)
        test_ds = {
            "image": np.array([example["image"] for example in test_ds]),
            "label": np.array([example["label"] for example in test_ds]),
        }
    elif dataset == "cifar10":
        CIFAR10_MEAN = tf.constant([0.4914, 0.4822, 0.4465], dtype=tf.float32)
        CIFAR10_STD  = tf.constant([0.2470, 0.2435, 0.2616], dtype=tf.float32)

        def preprocess_train(example, label_noise=0, augment=True):
            image = tf.cast(example["image"], tf.float32) / 255.0
            if augment:
                image = tf.pad(image, [[4, 4], [4, 4], [0, 0]], mode="REFLECT")
                image = tf.image.random_crop(image, size=[32, 32, 3])
                image = tf.image.random_flip_left_right(image)
                # image = tfm.vision.augment.cutout(image, pad_size=4, replace=0)
            image = (image - CIFAR10_MEAN) / CIFAR10_STD  # channel-wise normalize

            label = example["label"]

            if label_noise > 0:
                if tf.random.uniform(shape=[], minval=0, maxval=1) < label_noise:
                    wrong_labels = tf.concat(
                        [tf.range(0, label), tf.range(label + 1, 10)],
                        axis=0
                    )
                    rand_idx = tf.random.uniform(shape=[], maxval=9, dtype=tf.int32)
                    label = tf.gather(wrong_labels, rand_idx)

            return {"image": image, "label": label}

        def preprocess_test(example):
            image = tf.cast(example["image"], tf.float32) / 255.0
            image = (image - CIFAR10_MEAN) / CIFAR10_STD
            return {"image": image, "label": example["label"]}

        # Load dataset
        ds_builder = tfds.builder("cifar10")
        ds_builder.download_and_prepare()

        read_config = tfds.ReadConfig(shuffle_seed=0)

        train_ds = ds_builder.as_dataset(
            split="train",
            shuffle_files=True,
            read_config=read_config
        )

        test_ds = ds_builder.as_dataset(split="test")

        # Preprocess
        train_ds = train_ds.map(lambda x: preprocess_train(x, label_noise=label_noise, augment=augment))
        test_ds = test_ds.map(preprocess_test)

        # Subsample (CIFAR-10 has 5000 train + 1000 test per class)
        if train_size is not None:
            train_ds = balanced_subsample(
                train_ds,
                num_classes=10,
                old_samples_per_class=5000,
                new_samples_per_class=train_size // 10,
                label_key="label",
                seed=0
            )

        if test_size is not None:
            test_ds = balanced_subsample(
                test_ds,
                num_classes=10,
                old_samples_per_class=1000,
                new_samples_per_class=test_size // 10,
                label_key="label",
                seed=0
            )

        # One-hot encode train labels
        train_ds = train_ds.map(
            lambda x: {"image": x["image"], "label": tf.one_hot(x["label"], 10)}
        )

        # Batch
        train_ds = train_ds.batch(batch_size)

        # Convert to NumPy
        train_ds = tfds.as_numpy(train_ds)
        test_ds = tfds.as_numpy(test_ds)

        # Convert test_ds to dictionary (no one-hot, matching your MNIST code)
        test_ds = list(test_ds)
        test_ds = {
            "image": np.array([example["image"] for example in test_ds]),
            "label": np.array([example["label"] for example in test_ds]),
        }
    return train_ds, test_ds

# Subsampling with balanced classes
def balanced_subsample(ds, num_classes, old_samples_per_class, new_samples_per_class, label_key="label", seed=0):
    """Return a dataset with exactly samples_per_class per class."""
    subsets = []
    for c in range(num_classes):
        ds_c = (
            ds
            .filter(lambda x: tf.equal(x[label_key], c))
            .shuffle(old_samples_per_class, seed=seed)
            .take(new_samples_per_class)
        )
        subsets.append(ds_c)
    ds_balanced = subsets[0]
    for ds_c in subsets[1:]:
        ds_balanced = ds_balanced.concatenate(ds_c)
    return ds_balanced.shuffle(num_classes * new_samples_per_class, seed=seed)

# Network    
class VGG12(nn.Module): # 12-layer VGG network containing convolution blocks followed by dense layers
    bias: bool = False
    activation: Callable = nn.tanh
    batch_norm: bool = False
    dropout: float = 0.0
    
    @nn.compact
    def __call__(self, x, training: bool):
        kernel_init = nn.initializers.he_normal()
        # Block 1: (batch, 32, 32, N) -> (batch, 32, 32, 4)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 16, 16, 4)
        # Block 2: (batch, 16, 16, 4) -> (batch, 16, 16, 8)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 8, 8, 8)
        # Block 3: (batch, 8, 8, 8) -> (batch, 8, 8, 16)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 4, 4, 16)
        # Dense layers
        x = x.reshape((x.shape[0], -1))  # (batch, 4*4*16) = (batch, 256)
        x = nn.Dense(features=16, use_bias=self.bias, kernel_init=kernel_init)(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        if self.dropout > 0:
            x = nn.Dropout(rate=self.dropout, deterministic=not training)(x)
        x = nn.Dense(features=16, use_bias=self.bias, kernel_init=kernel_init)(x)
        # if self.batch_norm:
        #     x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)    
        if self.dropout > 0:
            x = nn.Dropout(rate=self.dropout, deterministic=not training)(x)
        x = nn.Dense(features=10, use_bias=self.bias, kernel_init=kernel_init)(x)
        return x

class VGG12_2X(nn.Module): # Width of each layer is doubled
    bias: bool = False
    activation: Callable = nn.tanh
    batch_norm: bool = False
    dropout: float = 0.0
    
    @nn.compact
    def __call__(self, x, training: bool):
        kernel_init = nn.initializers.he_normal()
        # Block 1: (batch, 32, 32, N) -> (batch, 32, 32, 8)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 16, 16, 8)
        # Block 2: (batch, 16, 16, 8) -> (batch, 16, 16, 16)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 8, 8, 16)
        # Block 3: (batch, 8, 8, 16) -> (batch, 8, 8, 32)
        x = nn.Conv(features=32, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=32, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=32, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 4, 4, 32)
        # Dense layers
        x = x.reshape((x.shape[0], -1))  # (batch, 4*4*32) = (batch, 512)
        x = nn.Dense(features=32, use_bias=self.bias, kernel_init=kernel_init)(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        if self.dropout > 0:
            x = nn.Dropout(rate=self.dropout, deterministic=not training)(x)
        x = nn.Dense(features=32, use_bias=self.bias, kernel_init=kernel_init)(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)    
        if self.dropout > 0:
            x = nn.Dropout(rate=self.dropout, deterministic=not training)(x)
        x = nn.Dense(features=10, use_bias=self.bias, kernel_init=kernel_init)(x)
        return x
    
class ResNet9(nn.Module):
    bias: bool = False
    activation: Callable = nn.tanh
    
    @nn.compact
    def __call__(self, x, training: bool):
        kernel_init = nn.initializers.he_normal()
        # Conv blocks
        x = nn.Conv(features=64, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x) # (batch, 32, 32, 64)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 16, 16, 128)
        # Residual block
        residual = x
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = x + residual
        # Conv blocks
        x = nn.Conv(features=256, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x) # (batch, 32, 32, 64)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 8, 8, 256)
        x = nn.Conv(features=512, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 4, 4, 512)
        # Residual block
        residual = x
        x = nn.Conv(features=512, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = nn.Conv(features=512, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = self.activation(x)
        x = x + residual # (batch, 4, 4, 512)
        # Dense layer
        x = jnp.max(x, axis=(1, 2)) # (batch, 512)
        # x = nn.Dropout(rate=0.2)(x, deterministic=not training)
        x = nn.Dense(features=10, use_bias=self.bias, kernel_init=kernel_init)(x)        
        return x
    
# Training state
def create_train_state(rng, model, learning_rate, dataset, momentum, weight_decay, accumulate_every=None, optimizer="sgd"):
    if dataset == "mnist":
        input = jnp.ones([1, 32, 32, 1])
    elif dataset == "cifar10":
        input = jnp.ones([1, 32, 32, 3])
    variables = model.init(rng, input, training=False)
    params = variables["params"]
    # batch_stats = variables.get("batch_stats", {})
    if optimizer == "sgd":
        tx = optax.sgd(learning_rate, momentum=momentum)
        if weight_decay > 0:
            tx = optax.chain(optax.add_decayed_weights(weight_decay), tx)
    elif optimizer == "adamw":
        tx = optax.adamw(learning_rate, weight_decay=weight_decay)
    if accumulate_every is not None:
        tx = optax.MultiSteps(tx, every_k_schedule=accumulate_every)
    # return TrainState.create(apply_fn=model.apply, params=params, tx=tx, batch_stats=batch_stats)
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)

# Cross-entropy loss function - assume labels are one-hot encoded
def cross_entropy(logits, labels):
    logprobs = jax.nn.log_softmax(logits)
    return -jnp.mean(jnp.sum(labels * logprobs, axis=-1))

# @partial(jax.jit, static_argnames=["apply_fn", "regularisation", "weight_decay"])
# def compute_loss_bn(params, batch_stats, apply_fn, x, y, regularisation, weight_decay):
#     variables = {'params': params}
#     variables['batch_stats'] = batch_stats
#     logits, updates = apply_fn(variables, x, training=True, mutable=['batch_stats'])
#     batch_stats = updates['batch_stats']
#     loss = jnp.mean(cross_entropy(logits, y))
#     if regularisation == 'l1':
#         l1_penalty = weight_decay * sum(jnp.sum(jnp.abs(p)) for p in jax.tree_util.tree_leaves(params))
#         loss += l1_penalty
#     return loss, batch_stats

@partial(jax.jit, static_argnames=["apply_fn", "regularisation", "weight_decay"])
# def compute_loss(params, batch_stats, apply_fn, x, y, regularisation, weight_decay):
def compute_loss(params, apply_fn, x, y, regularisation, weight_decay):
    variables = {'params': params}
    # variables['batch_stats'] = batch_stats
    logits = apply_fn(variables, x, training=True)
    loss = jnp.mean(cross_entropy(logits, y))
    if regularisation == 'l1':
        l1_penalty = weight_decay * sum(jnp.sum(jnp.abs(p)) for p in jax.tree_util.tree_leaves(params))
        loss += l1_penalty
    # return loss, batch_stats
    return loss

# Training step
@partial(jax.jit, static_argnames=["apply_fn", "compute_lyap", "lr", "regularisation", "weight_decay"])
def train_step(state, apply_fn, x, y, regularisation='l2', weight_decay=0, compute_lyap=False, long_vec=None, trans_vec=None, lr=None):
    # if state.batch_stats:
    #     def loss_fn(params):
    #         loss, batch_stats = compute_loss_bn(params, state.batch_stats, apply_fn, x, y, regularisation, weight_decay)
    #         return loss, batch_stats
    # else:
    #     def loss_fn(params):
    #         loss, batch_stats = compute_loss(params, state.batch_stats, apply_fn, x, y, regularisation, weight_decay)
    #         return loss, batch_stats
    def loss_fn(params):
        loss = compute_loss(params, apply_fn, x, y, regularisation, weight_decay)
        return loss
    if compute_lyap:
        assert lr is not None and long_vec is not None, "Learning rate and longitudinal vector must be provided for Lyapunov exponent computation."
        assert jax.tree_util.tree_structure(state.params) == jax.tree_util.tree_structure(long_vec), "Longitudinal vector must have the same structure as the model parameters."
        # Compute Hessian-vector product
        grads, hvp = jax.jvp(jax.grad(loss_fn), (state.params, ), (long_vec, ))
        # Compute Lyapunov exponent
        new_long_vec = jax.tree_util.tree_map(lambda v, h: v - lr * h, long_vec, hvp)
        # Ensure new vector still in subspace
        new_long_vec = jax.tree_util.tree_map(lambda x, y: jnp.where(x == 0, 0, y), long_vec, new_long_vec)
        component = jnp.sum(jnp.array([jnp.vdot(x,y) for x,y in zip(jax.tree_util.tree_leaves(new_long_vec), jax.tree_util.tree_leaves(long_vec))]))
        long_lle = jnp.log(jnp.abs(component))
        norm = jnp.sqrt(jnp.sum(jnp.array([jnp.linalg.norm(x)**2 for x in jax.tree_util.tree_leaves(new_long_vec)])))
        new_long_vec = jax.tree_util.tree_map(lambda x: x / norm, new_long_vec) # Normalize
        if trans_vec is not None:
            assert jax.tree_util.tree_structure(state.params) == jax.tree_util.tree_structure(trans_vec), "Transverse vector must have the same structure as the model parameters."
            _, hvp = jax.jvp(jax.grad(loss_fn), (state.params, ), (trans_vec, ))
            # Assuming zero subspace, find the originally non-zero components
            new_trans_vec = jax.tree_util.tree_map(lambda v, h: v - lr * h, trans_vec, hvp)
            # Ensure new vector is still transverse 
            new_trans_vec = jax.tree_util.tree_map(lambda x, y: jnp.where(x == 0, 0, y), trans_vec, new_trans_vec)
            component = jnp.sum(jnp.array([jnp.vdot(x,y) for x,y in zip(jax.tree_util.tree_leaves(new_trans_vec), jax.tree_util.tree_leaves(trans_vec))]))
            trans_lle = jnp.log(jnp.abs(component))
            norm = jnp.sqrt(jnp.sum(jnp.array([jnp.linalg.norm(x)**2 for x in jax.tree_util.tree_leaves(new_trans_vec)])))
            new_trans_vec = jax.tree_util.tree_map(lambda x: x / norm, new_trans_vec) # Normalize
            return state.apply_gradients(grads=grads), loss, long_lle, new_long_vec, trans_lle, new_trans_vec
        else:
            return state.apply_gradients(grads=grads), loss, long_lle, new_long_vec
    else:
        # (loss, batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        # state = state.replace(batch_stats=batch_stats)
        return state, loss

@partial(jax.jit, static_argnames=["apply_fn"])
def compute_accuracy(params, apply_fn, x, y):
    # predictions = jnp.argmax(apply_fn({"params": state.params, "batch_stats": state.batch_stats}, x, training=False), axis=-1)
    predictions = jnp.argmax(apply_fn({"params": params}, x, training=False), axis=-1)
    correct = jnp.sum(predictions == y)
    total = x.shape[0]
    return correct / total

# Flatten parameters into a vector
def flatten_params(params):
    flat_params, _ = tree_flatten(params)
    return jnp.concatenate([p.ravel() for p in flat_params])

# Unflatten parameters into network
def unflatten_params(flat_params, net='vgg12', bias=False, batch_norm=False, dataset="mnist"):
    # Flatten proxy params for treedef
    if net == 'vgg12':
        model = VGG12(bias=bias, batch_norm=batch_norm)
    elif net == 'vgg12_2x':
        model = VGG12_2X(bias=bias, batch_norm=batch_norm)
    elif net == 'resnet9':
        model = ResNet9(bias=bias)
    else:
        raise ValueError("Network not recognized.")
    if dataset == "mnist":
        input = jnp.ones([1, 32, 32, 1])
    elif dataset == "cifar10":
        input = jnp.ones([1, 32, 32, 3])
    params = model.init(jax.random.PRNGKey(0), input, training=False)["params"]
    leaves, treedef = tree_flatten(params)
    # Unflatten
    start = 0
    new_leaves = []
    for leaf in leaves:
        size = leaf.size  # Number of elements in this leaf
        new_leaves.append(flat_params[start:start + size].reshape(leaf.shape))
        start += size
    return tree_unflatten(treedef, new_leaves)

# # Unflatten batch normalisation initialisation 
# def unflatten_bn(flat_bn, net='vgg12', bias=False, dataset="mnist"):
#     # Flatten proxy params for treedef
#     if net == 'vgg12':
#         model = VGG12(bias=bias, batch_norm=True)
#     elif net == 'vgg12_2x':
#         model = VGG12_2X(bias=bias, batch_norm=True)
#     elif net == 'resnet9':
#         model = ResNet9(bias=bias)
#     else:
#         raise ValueError("Network not recognized.")
#     if dataset == "mnist":
#         input = jnp.ones([1, 32, 32, 1])
#     elif dataset == "cifar10":
#         input = jnp.ones([1, 32, 32, 3])
#     batch_stats = model.init(jax.random.PRNGKey(0), input, training=False)["batch_stats"]
#     leaves, treedef = tree_flatten(batch_stats)
#     # Unflatten
#     start = 0
#     new_leaves = []
#     for leaf in leaves:
#         size = leaf.size  # Number of elements in this leaf
#         new_leaves.append(flat_bn[start:start + size].reshape(leaf.shape))
#         start += size
#     return tree_unflatten(treedef, new_leaves)

# Train
# def train(net="vgg12", optimizer="sgd", activation=nn.tanh, dataset="mnist", batch_size=-1, lr=1, epochs=100, 
#           accumulate_every=None, initialization=None, bn_initialization=None, init_tag='', save=True, save_final=False, 
#           save_folder=None, eval_every=None, label_noise=0, momentum=0, regularisation='l2', weight_decay=0, 
#           bias=False, batch_norm=False, dropout=0, save_trajectory=False, 
#           save_every=None, save_params=False, save_tag='', compute_lyap=False, long_vec=None, trans_vec=None,
#           project=False, project_file=None, seed=0, train_size=None, test_size=None): 
def train(net="vgg12", optimizer="sgd", activation=nn.tanh, dataset="mnist", batch_size=-1, lr=1, epochs=100, 
          accumulate_every=None, initialization=None, init_tag='', save=True, save_final=False, 
          save_folder=None, eval_every=None, label_noise=0, momentum=0, regularisation='l2', weight_decay=0, 
          bias=False, batch_norm=False, dropout=0, save_trajectory=False, 
          save_every=None, save_params=False, save_tag='', compute_lyap=False, long_vec=None, trans_vec=None,
          project=False, project_file=None, seed=0, train_size=None, test_size=None): 
    """Train network."""
    # For reproducibility
    tf.random.set_seed(seed)
    np.random.seed(seed)
    # Effective batch size with gradient accumulation
    if accumulate_every is not None:
        eff_batch_size = batch_size // accumulate_every
    else:
        eff_batch_size = batch_size
    # Set up
    key = jax.random.PRNGKey(seed)
    train_ds, test_ds = load_dataset(batch_size=eff_batch_size, dataset=dataset, label_noise=label_noise)
    test_images = jnp.array(test_ds["image"])
    test_labels = jnp.array(test_ds["label"])
    if batch_size == -1: # Full batch
        train_ds = [train_ds, ]
    if net == 'vgg12':
        model = VGG12(bias=bias, activation=activation, batch_norm=batch_norm, dropout=dropout)
    elif net == 'vgg12_2x':
        model = VGG12_2X(bias=bias, activation=activation, batch_norm=batch_norm, dropout=dropout)
    elif net == 'resnet9':
        model = ResNet9(bias=bias, activation=activation)
        
    # If project, then get projection vectors
    if project:
        data = np.load(project_file)
        long_vecs = data['long_vecs']
        trans_vecs = data['trans_vecs']
    
    # Random initialization
    if regularisation == 'l2':
        state = create_train_state(key, model, learning_rate=lr, dataset=dataset, momentum=momentum, 
                                weight_decay=weight_decay, accumulate_every=accumulate_every, optimizer=optimizer)
    elif regularisation == 'l1': # As L1 is not directly supported by optax, we implement in the loss function
        state = create_train_state(key, model, learning_rate=lr, dataset=dataset, momentum=momentum, 
                                weight_decay=0, accumulate_every=accumulate_every, optimizer=optimizer)
    
    # Custom initialization
    if (initialization is not None) and save:
        assert init_tag != '' or save_tag != '', "A tag is enforced to prevent overwriting."
        if jax.tree_util.tree_structure(initialization) != jax.tree_util.tree_structure(state.params):
            initialization = unflatten_params(initialization, net=net, bias=bias, batch_norm=batch_norm, dataset=dataset)
        # if bn_initialization is not None:
        #     if jax.tree_util.tree_structure(bn_initialization) != jax.tree_util.tree_structure(state.batch_stats):
        #         bn_initialization = unflatten_bn(bn_initialization, net=net, bias=bias, dataset=dataset)
        # else:
        #     bn_initialization = {}
        # state = state.replace(params=initialization, batch_stats=bn_initialization)
        state = state.replace(params=initialization)
    
    # Create results directory
    if save:
        if save_folder is None:
            save_folder = "Results/dnn/" + str(net) 
            save_folder += "_bn" if batch_norm else ""
            save_folder += "_" + str(dataset) + "_" + str(optimizer) + "_" + str(regularisation) + "_" + str(activation.__name__) + "_batch_size_" + str(batch_size) + "_lr_" + str(lr) + "_epochs_" + str(epochs) + "_momentum_" + str(momentum) + "_weight_decay_" + str(weight_decay) + "_bias_" + str(bias) + "_seed_" + str(seed) 
            if label_noise > 0:
                save_folder += "_label_noise_" + str(label_noise)
            save_folder += init_tag + "/"
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
    
    # Store results
    train_losses = np.zeros((epochs,))
    if eval_every is not None:
        test_accuracies = np.zeros((epochs // eval_every,))
    dim = flatten_params(state.params).shape[0]
    if save_trajectory:
        if save_every is None:
            save_every = epochs
        if project:
            trajectory = np.zeros((save_every*len(train_ds), long_vecs.shape[0] + trans_vecs.shape[0])) # Currently does not save first point
        else:
            trajectory = np.zeros((save_every*len(train_ds), dim)) # Currently does not save first point
        if not os.path.exists(save_folder + "trajectory" + save_tag + "/"):
            os.makedirs(save_folder + "trajectory" + save_tag + "/")
    if compute_lyap:
        long_lles = np.zeros((epochs*len(train_ds),))
        if jax.tree_util.tree_structure(long_vec) != jax.tree_util.tree_structure(state.params):
            long_vec = unflatten_params(long_vec, net=net, bias=bias, batch_norm=batch_norm)
        if trans_vec is not None:
            trans_lles = np.zeros((epochs*len(train_ds),))
            if jax.tree_util.tree_structure(trans_vec) != jax.tree_util.tree_structure(state.params):
                trans_vec = unflatten_params(trans_vec, net=net, bias=bias, batch_norm=batch_norm)
    
    # Save initialization
    if save:
        if save_params:
            np.save(save_folder + f"state_0.npy", np.array(flatten_params(state.params)))
        else:
            np.save(save_folder + f"initialization.npy", np.array(flatten_params(state.params)))
    
    # Training loop
    print("Start training...")
    step = 0
    for epoch in tqdm(range(epochs)):
        epoch_loss = 0
        batch_count = 0
        for batch in train_ds:
            # Step 
            x, y = batch["image"], batch["label"]
            if compute_lyap:
                if trans_vec is not None:
                    state, batch_loss, long_lle, long_vec, trans_lle, trans_vec = train_step(state, model.apply, x, y, regularisation=regularisation, weight_decay=weight_decay, compute_lyap=compute_lyap, long_vec=long_vec, trans_vec=trans_vec, lr=lr)
                    long_lles[step] = long_lle
                    trans_lles[step] = trans_lle
                else:
                    state, batch_loss, long_lle, long_vec = train_step(state, model.apply, x, y, regularisation=regularisation, weight_decay=weight_decay, compute_lyap=compute_lyap, long_vec=long_vec, lr=lr)
                    long_lles[step] = long_lle
            else:
                state, batch_loss = train_step(state, model.apply, x, y, regularisation=regularisation, weight_decay=weight_decay, compute_lyap=compute_lyap)
            # Save trajectory
            if save_trajectory:
                if project: # Ensure batch normalisation parameters are zero in long and trans vecs
                    params = np.array(flatten_params(state.params))
                    for vec_idx in range(long_vecs.shape[0] + trans_vecs.shape[0]):
                        if vec_idx < long_vecs.shape[0]:
                            vec = long_vecs[vec_idx]
                        else:
                            vec = trans_vecs[vec_idx - long_vecs.shape[0]]
                        trajectory[step % (save_every*len(train_ds)), vec_idx] = np.dot(vec, params)
                else:
                    trajectory[step % (save_every*len(train_ds)), :] = np.array(flatten_params(state.params))
            epoch_loss += batch_loss
            batch_count += 1
            step += 1
        avg_epoch_loss = epoch_loss / batch_count
        train_losses[epoch] = avg_epoch_loss
        # Evaluate the model
        if eval_every is not None and (epoch + 1) % eval_every == 0:
            test_accuracy = compute_accuracy(state.params, model.apply, test_images, test_labels)
            test_accuracies[(epoch+1) // eval_every - 1] = test_accuracy
            print(f"Epoch {epoch + 1}, Training Loss: {avg_epoch_loss:.4f}, Test Accuracy: {test_accuracy * 100:.2f}%")
        else:
            print(f"Epoch {epoch + 1}, Training Loss: {avg_epoch_loss:.4f}")
        # Save trajectory in epoch
        if save_trajectory and step % (save_every*len(train_ds)) == 0:
            np.save(save_folder + "trajectory" + save_tag + f"/epoch_{epoch+1}.npy", trajectory)
            del trajectory
            gc.collect()
            trajectory = np.zeros((save_every*len(train_ds), dim))
        # Save parameters
        if save_params and save:
            # np.savez(save_folder + f"state_{epoch+1}.npz", params=np.array(flatten_params(state.params)), batch_stats=np.array(flatten_params(state.batch_stats)))
            np.savez(save_folder + f"state_{epoch+1}.npz", params=np.array(flatten_params(state.params)))
            
    # Save
    if save:
        if save_final:
            # Save final state
            # np.savez(save_folder + "final_state" + save_tag + ".npz", params=np.array(flatten_params(state.params)), batch_stats=np.array(flatten_params(state.batch_stats)))
            np.savez(save_folder + "final_state" + save_tag + ".npz", params=np.array(flatten_params(state.params)))
        if eval_every is not None:
            # Save training losses and test accuracies
            np.savez(save_folder + "learning_curves" + save_tag + ".npz", train_losses=train_losses, test_accuracies=test_accuracies)
        else:
            np.save(save_folder + "learning_curves" + save_tag + ".npy", train_losses=train_losses)
        if compute_lyap:
            if trans_vec is not None:
                np.savez(save_folder + "lyapunov" + save_tag + ".npz", long_lles=long_lles, trans_lles=trans_lles, long_vec=np.array(flatten_params(long_vec)), trans_vec=np.array(flatten_params(trans_vec)))
            else:
                np.savez(save_folder + "lyapunov" + save_tag + ".npz", long_lles=long_lles, long_vec=np.array(flatten_params(long_vec)),)
    return np.array(flatten_params(state.params))

def zero_out_neurons(net, layer_type, layer_num, zero_neurons, bias=False): # NOT USED???
    key1 = layer_type + f"_{layer_num}"
    key2 = layer_type + f"_{layer_num+1}"
    for idx in zero_neurons:
        net[key1]['kernel'][:, idx] = 0
        net[key2]['kernel'][idx, :] = 0
        if bias:
            net[key1]['bias'][idx] = 0
    return net

# def create_ltvecs(net, bias, layer_type, layer_num, zero_neurons, nl, nt):
#     key = jax.random.PRNGKey(0)
#     if net == 'vgg12':
#         model = VGG12(bias=bias)
#     state = create_train_state(key, model, learning_rate=1, dataset='mnist', momentum=0, weight_decay=0)    
#     params = unfreeze(state.params)
#     # Zero out neurons
#     key1 = layer_type + f"_{layer_num}"
#     key2 = layer_type + f"_{layer_num+1}"
#     for idx in zero_neurons:
#         params[key1]['kernel'] = params[key1]['kernel'].at[:, idx].set(0)
#         params[key2]['kernel'] = params[key2]['kernel'].at[idx, :].set(0)
#     key = jax.random.PRNGKey(123)
#     flat_params = flatten_params(params)
#     # Create random longitudinal vectors
#     assert nl <= flat_params.shape[0] - len(zero_neurons)
#     n = 0
#     long_vecs = []
#     while n < nl: 
#         key, subkey = jax.random.split(key)
#         long_vec = jax.random.normal(subkey, shape=flat_params.shape)
#         long_vec = jnp.where(flat_params == 0, 0, long_vec)
#         # Orthonormalize
#         for lv in long_vecs:
#             long_vec = long_vec - jnp.dot(lv, long_vec) * lv
#         if jnp.linalg.norm(long_vec) == 0:
#             continue
#         long_vec = long_vec / jnp.linalg.norm(long_vec)
#         long_vecs.append(long_vec)
#         n += 1
#     # Create random transverse vectors
#     assert nt <= len(zero_neurons)
#     n = 0
#     trans_vecs = []
#     while n < nt:
#         key, subkey = jax.random.split(key)
#         trans_vec = jax.random.normal(subkey, shape=flat_params.shape)
#         trans_vec = jnp.where(flat_params == 0, trans_vec, 0)
#         # Orthonormalize
#         for tv in trans_vecs:
#             trans_vec = trans_vec - jnp.dot(tv, trans_vec) * tv
#         if jnp.linalg.norm(trans_vec) == 0:
#             continue 
#         trans_vec = trans_vec / jnp.linalg.norm(trans_vec)
#         trans_vecs.append(trans_vec)
#         n += 1
#     return long_vecs, trans_vecs

def create_ltvecs_sign(net, bias, conv_num, conv_zero_neurons, dense_num, dense_zero_neurons, nl, nt, dataset="mnist", seed=0):
    """Creates longitudinal and transverse vectors with respect to a sign-invariant subspace.
    Args:
        net: The neural network parameters.
        bias: Whether the network uses bias terms.
        conv_num: List of convolution layer numbers to consider.
        conv_zero_neurons: List of lists containing indices of neurons that are zeroed out in convolution layers.
        dense_num: List of dense layer numbers to consider.
        dense_zero_neurons: List of lists containing indices of neurons that are zeroed out in dense layers.
        nl: Number of longitudinal vectors to create.
        nt: Number of transverse vectors to create.
    """
    key = jax.random.PRNGKey(seed)
    if net == 'vgg12':
        model = VGG12(bias=bias)
    elif net == 'vgg12_2x':
        model = VGG12_2X(bias=bias)
    elif net == 'resnet9':
        model = ResNet9(bias=bias)
    state = create_train_state(key, model, learning_rate=1, dataset=dataset, momentum=0, weight_decay=0)    
    params = unfreeze(state.params)
    # Zero out Conv neurons
    for layer_idx, layer_num in enumerate(conv_num):
        layer_type = 'Conv'
        key1 = layer_type + f"_{layer_num}"
        key2 = layer_type + f"_{layer_num+1}"
        for idx in conv_zero_neurons[layer_idx]:
            params[key1]['kernel'] = params[key1]['kernel'].at[:, idx].set(0)
            params[key2]['kernel'] = params[key2]['kernel'].at[idx, :].set(0)
            if bias:
                params[key1]['bias'] = params[key1]['bias'].at[idx].set(0)
    # Zero out Dense neurons
    for layer_idx, layer_num in enumerate(dense_num):
        layer_type = 'Dense'
        key1 = layer_type + f"_{layer_num}"
        key2 = layer_type + f"_{layer_num+1}"
        for idx in dense_zero_neurons[layer_idx]:
            params[key1]['kernel'] = params[key1]['kernel'].at[:, idx].set(0)
            params[key2]['kernel'] = params[key2]['kernel'].at[idx, :].set(0)
            if bias:
                params[key1]['bias'] = params[key1]['bias'].at[idx].set(0)
    # Flatten params
    key = jax.random.PRNGKey(123)
    flat_params = flatten_params(params)
    # Create random longitudinal vectors
    total_zero_neurons = sum(len(sublist) for sublist in conv_zero_neurons) + sum(len(sublist) for sublist in dense_zero_neurons)
    assert nl <= flat_params.shape[0] - total_zero_neurons
    n = 0
    long_vecs = []
    while n < nl: 
        key, subkey = jax.random.split(key)
        long_vec = jax.random.normal(subkey, shape=flat_params.shape)
        long_vec = jnp.where(flat_params == 0, 0, long_vec)
        # Orthonormalize
        for lv in long_vecs:
            long_vec = long_vec - jnp.dot(lv, long_vec) * lv
        if jnp.linalg.norm(long_vec) == 0:
            continue
        long_vec = long_vec / jnp.linalg.norm(long_vec)
        long_vecs.append(long_vec)
        n += 1
    # Create random transverse vectors
    assert nt <= total_zero_neurons
    n = 0
    trans_vecs = []
    while n < nt:
        key, subkey = jax.random.split(key)
        trans_vec = jax.random.normal(subkey, shape=flat_params.shape)
        trans_vec = jnp.where(flat_params == 0, trans_vec, 0)
        # Orthonormalize
        for tv in trans_vecs:
            trans_vec = trans_vec - jnp.dot(tv, trans_vec) * tv
        if jnp.linalg.norm(trans_vec) == 0:
            continue 
        trans_vec = trans_vec / jnp.linalg.norm(trans_vec)
        trans_vecs.append(trans_vec)
        n += 1
    return long_vecs, trans_vecs

def create_ltvecs_perm(net, bias, conv_signs, conv_num, conv_equal_neurons, dense_signs, dense_num, dense_equal_neurons, nl, nt, batch_norm=False, dataset="mnist"):
    """Creates longitudinal and transverse vectors with respect to a permutation-invariant subspace.
    Args:
        net: The neural network parameters.
        bias: Whether the network uses bias terms.
        batch_norm: Whether the network uses batch normalization.
        conv_signs: List of signs (+1,-1) for the permutation. For equal layers, +1 should be entered before -1.
        conv_num: List of convolution layer numbers to consider. Must be identical in length to signs.
        conv_equal_neurons: List of lists containing tuples of indices of neurons that are equal in convolution layers.
            E.g., If conv_num = [1, 2] and conv_equal_neurons = [[(0, 1)], [(2,3,4)]], it means in layer 1, neurons 0 and 1 are equal, and in layer 2, neurons 2, 3, and 4 are equal.
            Note if (1,2,4) are same, and 10 is negative of them, then [(1,10)], [(2,10)], [(4,10)] all give the same result.
        dense_signs: List of signs for the permutation.
        dense_num: List of dense layer numbers to consider.
        dense_equal_neurons: List of lists containing tuples of indices of neurons that are equal in dense layers.
        nl: Number of longitudinal vectors to create.
        nt: Number of transverse vectors to create.
    """
    assert len(conv_signs) == len(conv_num), "Length of conv_signs must match length of conv_num."
    assert len(dense_signs) == len(dense_num), "Length of dense_signs must match length of dense_num."
    key = jax.random.PRNGKey(0)
    if net == 'vgg12':
        model = VGG12(bias=bias)
    elif net == 'vgg12_2x':
        model = VGG12_2X(bias=bias)
    elif net == 'resnet9':
        model = ResNet9(bias=bias)
    state = create_train_state(key, model, learning_rate=1, dataset=dataset, momentum=0, weight_decay=0)    
    params = unfreeze(state.params)
    # Flatten params
    flat_params = flatten_params(params)
    # Create random longitudinal vectors
    key = jax.random.PRNGKey(123)
    n = 0
    long_vecs = []
    while n < nl: 
        key, subkey = jax.random.split(key)
        long_vec = jax.random.normal(subkey, shape=flat_params.shape)
        # Unflatten long_vec to match params structure
        long_vec = unflatten_params(long_vec, net=net, bias=bias, batch_norm=batch_norm, dataset=dataset)
        long_vec = unfreeze(long_vec)
        # Match Conv neurons
        for layer_idx, (layer_num, sign) in enumerate(zip(conv_num, conv_signs)):
            layer_type = 'Conv'
            key1 = layer_type + f"_{layer_num}"
            key2 = layer_type + f"_{layer_num+1}"
            for idx_pair in conv_equal_neurons[layer_idx]:
                idx1 = idx_pair[0]
                for ii in range(1, len(idx_pair)):
                    idx2 = idx_pair[ii]
                    long_vec[key1]['kernel'] = long_vec[key1]['kernel'].at[:, :, :, idx2].set(sign * long_vec[key1]['kernel'][:, :, :, idx1])
                    long_vec[key2]['kernel'] = long_vec[key2]['kernel'].at[:, :, idx2, :].set(sign * long_vec[key2]['kernel'][:, :, idx1, :])
                    if bias:
                        long_vec[key1]['bias'] = long_vec[key1]['bias'].at[idx2].set(sign * long_vec[key1]['bias'][idx1])
        # Match Dense neurons
        for layer_idx, (layer_num, sign) in enumerate(zip(dense_num, dense_signs)):
            layer_type = 'Dense'
            key1 = layer_type + f"_{layer_num}"
            key2 = layer_type + f"_{layer_num+1}"
            for idx_pair in dense_equal_neurons[layer_idx]:
                idx1 = idx_pair[0]
                for ii in range(1, len(idx_pair)):
                    idx2 = idx_pair[ii]
                    long_vec[key1]['kernel'] = long_vec[key1]['kernel'].at[:, idx2].set(sign * long_vec[key1]['kernel'][:, idx1])
                    long_vec[key2]['kernel'] = long_vec[key2]['kernel'].at[idx2, :].set(sign * long_vec[key2]['kernel'][idx1, :])
                    if bias:
                        long_vec[key1]['bias'] = long_vec[key1]['bias'].at[idx2].set(sign * long_vec[key1]['bias'][idx1])
        # Flatten long_vec back
        long_vec = flatten_params(long_vec)
        # Orthonormalize
        for lv in long_vecs:
            long_vec = long_vec - jnp.dot(lv, long_vec) * lv
        if jnp.linalg.norm(long_vec) == 0:
            continue
        long_vec = long_vec / jnp.linalg.norm(long_vec)
        long_vecs.append(long_vec)
        n += 1
    # Create random transverse vectors
    # The simplest way is to just take the first pair of matching neurons
    # Need keep weights in key2 zero, otherwise it affects other neurons.
    n = 0
    trans_vecs = []
    while n < nt:
        trans_vec = jnp.zeros(flat_params.shape)
        # Unflatten trans_vec to match params structure
        trans_vec = unflatten_params(trans_vec, net=net, bias=bias, batch_norm=batch_norm, dataset=dataset)
        trans_vec = unfreeze(trans_vec)
        if len(conv_num) > 0: # Flip Conv neurons
            layer_num = conv_num[0]
            sign = conv_signs[0]
            idx_pair = conv_equal_neurons[0][0]
            idx1 = idx_pair[0]
            idx2 = idx_pair[1]
            layer_type = 'Conv'
            key1 = layer_type + f"_{layer_num}"
            # key2 = layer_type + f"_{layer_num+1}"
            key, subkey1, subkey2, subkey3 = jax.random.split(key, 4)
            trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, :, :, idx1].set(jax.random.normal(subkey1, shape=trans_vec[key1]['kernel'][:, :, :, idx1].shape))
            # trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[:, :, idx1, :].set(jax.random.normal(subkey2, shape=trans_vec[key2]['kernel'][:, :, idx1, :].shape))
            trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, :, :, idx2].set(-sign * trans_vec[key1]['kernel'][:, :, :, idx1])
            # trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[:, :, idx2, :].set(-sign * trans_vec[key2]['kernel'][:, :, idx1, :])
            if bias:
                trans_vec[key1]['bias'] = trans_vec[key1]['bias'].at[idx1].set(jax.random.normal(subkey3, shape=trans_vec[key1]['bias'][idx1].shape))
                trans_vec[key1]['bias'] = trans_vec[key1]['bias'].at[idx2].set(-sign * trans_vec[key1]['bias'][idx1])
        elif len(dense_num) > 0:
            layer_num = dense_num[0]
            sign = dense_signs[0]
            idx_pair = dense_equal_neurons[0][0]
            idx1 = idx_pair[0]
            idx2 = idx_pair[1]
            layer_type = 'Dense'
            key1 = layer_type + f"_{layer_num}"
            # key2 = layer_type + f"_{layer_num+1}"
            key, subkey1, subkey2, subkey3 = jax.random.split(key, 4)
            trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, idx1].set(jax.random.normal(subkey1, shape=trans_vec[key1]['kernel'][:, idx1].shape))
            # trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[idx1, :].set(jax.random.normal(subkey2, shape=trans_vec[key2]['kernel'][idx1, :].shape))
            trans_vec[key1]['kernel'] = trans_vec[key1]['kernel'].at[:, idx2].set(-sign * trans_vec[key1]['kernel'][:, idx1])
            # trans_vec[key2]['kernel'] = trans_vec[key2]['kernel'].at[idx2, :].set(-sign * trans_vec[key2]['kernel'][idx1, :])
            if bias:
                trans_vec[key1]['bias'] = trans_vec[key1]['bias'].at[idx1].set(jax.random.normal(subkey3, shape=trans_vec[key1]['bias'][idx1].shape))
                trans_vec[key1]['bias'] = trans_vec[key1]['bias'].at[idx2].set(-sign * trans_vec[key1]['bias'][idx1])
        # Flatten trans_vec back
        trans_vec = flatten_params(trans_vec)
        # Orthonormalize
        for tv in trans_vecs:
            trans_vec = trans_vec - jnp.dot(tv, trans_vec) * tv
        if jnp.linalg.norm(trans_vec) == 0:
            continue 
        trans_vec = trans_vec / jnp.linalg.norm(trans_vec)
        trans_vecs.append(trans_vec)
        n += 1
    return long_vecs, trans_vecs

def load_wcat(net, layer_type, layer_num):
    key1 = layer_type + f"_{layer_num}"
    key2 = layer_type + f"_{layer_num+1}"
    if layer_type == 'Dense':
        win = net[key1]['kernel'].T
        try: # Check if bias
            win = jnp.concatenate((win, net[key1]['bias'][:,np.newaxis]), axis=1)
        except KeyError:
            pass
        wout = net[key2]['kernel']
    elif layer_type == 'Conv':
        win = net[key1]['kernel']
        win = jnp.transpose(win, [3,2,0,1])
        win = win.reshape(win.shape[0],-1)
        try: # Check if bias
            win = jnp.concatenate((win, net[key1]['bias'][:,np.newaxis]), axis=1)
        except KeyError:
            pass
        wout = net[key2]['kernel']
        wout = jnp.transpose(wout, [2,3,0,1])
        wout = wout.reshape(wout.shape[0], -1)
    w_cat = jnp.concatenate((win, wout), axis=1)
    return w_cat

def find_zero_neurons(weights, net='vgg12', threshold=1e-2, bias=False, batch_norm=False, dataset="mnist"):
    net = unflatten_params(weights, net=net, bias=bias, batch_norm=batch_norm, dataset=dataset)
    zero_neurons = []
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                zero_neurons += list(jnp.linalg.norm(w_cat, axis=1) <= threshold)
                layer_num += 1
            except KeyError:
                break
    return jnp.array(zero_neurons, dtype=bool)

def find_matching_neurons(weights, net='vgg12', threshold=1e-2, bias=False, batch_norm=False, dataset="mnist"):
    net = unflatten_params(weights, net=net, bias=bias, batch_norm=batch_norm, dataset=dataset)
    id_vec = []
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                wi = w_cat[:, None, :]
                wj = w_cat[None, :, :]
                D_plus = jnp.linalg.norm(wi - wj, axis=-1)
                D_plus = jnp.where(D_plus <= threshold, 1, 0)
                id_vec += list(D_plus.flatten())
                D_minus = jnp.linalg.norm(wi + wj, axis=-1)
                D_minus = jnp.where(D_minus <= threshold, 1, 0)
                id_vec += list(D_minus.flatten())
                layer_num += 1
            except KeyError:
                break
    return jnp.array(id_vec, dtype=bool)

# def find_vanishing_count(path, idxs):
#     # Loop through all files in the directory to get results
#     vanishing_count = np.zeros(100) 
#     layer_widths = [4,4,4,8,8,8,16,16,16,16] # For VGG12
#     bounds = np.cumsum(layer_widths)
#     same_layer = 0
#     total_converging = 0
#     for idx in idxs:
#         # Find all checkpoints
#         checkpoints = [f for f in os.listdir(path) if f.startswith(f"final_states_{idx}_checkpoint_")]
#         checkpoints = [int(f.split('_')[-1].split('.')[0]) for f in checkpoints]
#         checkpoints.sort()
#         for checkpoint_idx, checkpoint in tqdm(enumerate(checkpoints)):
#             file = f"final_states_{idx}_checkpoint_{checkpoint}.npz"
#             # Load the data from the file
#             try:
#                 data = np.load(path + file)
#             except FileNotFoundError:
#                 continue
#             # Extract the accuracies
#             accs = data["accs"]
#             # Extract the final states
#             final_states = data["final_states"]
#             # Find destination
#             for i in range(final_states.shape[0]):
#                 weights = final_states[i]
#                 bool_array = find_zero_neurons(weights, net='vgg12', threshold=1e-2)
#                 if accs[i] > 0.5:
#                     bool_array = bool_array.astype(int)
#                     vanishing_count += bool_array
#                     total_converging += 1
#                     # Check if all zero neurons are in the same layer
#                     neurons = np.argwhere(bool_array == 1)
#                     layers = np.searchsorted(bounds, neurons, side='right')
#                     if len(layers) > 0: # Check if all in the same layer
#                         if np.all(layers == layers[0]): 
#                             same_layer += 1
#     print(f"Total converging: {total_converging}, All in same layer: {same_layer}, Percentage: {same_layer/total_converging:.2f}")
#     np.save(path + 'vanishing_count.npy', vanishing_count)
#     return vanishing_count

# def process_imaging(path, idxs, lvals, resolution, target_destination, bias=False, symmetry='sign'):
#     """Visualize imaging results."""
#     # Loop through all files in the directory to get results
#     lres = np.sum(lvals)
#     in_target = np.full((lres, resolution), np.nan)
#     all_losses = np.full((lres, resolution), np.nan)
#     all_accs = np.full((lres, resolution), np.nan)
#     destinations = np.empty((lres, resolution), dtype=object)
#     # all_results = np.full((lres, resolution, 4), np.nan)
#     for idx in idxs:
#         # Find all checkpoints
#         checkpoints = [f for f in os.listdir(path) if f.startswith(f"final_states_{idx}_checkpoint_")]
#         checkpoints = [int(f.split('_')[-1].split('.')[0]) for f in checkpoints]
#         checkpoints.sort()
#         sub_in_target = np.full((lvals[idx] * resolution,), np.nan)
#         sub_losses = np.full((lvals[idx] * resolution,), np.nan)
#         sub_accs = np.full((lvals[idx] * resolution,), np.nan)
#         sub_destinations = np.empty((lvals[idx] * resolution,), dtype=object)
#         for checkpoint_idx, checkpoint in tqdm(enumerate(checkpoints)):
#             file = f"final_states_{idx}_checkpoint_{checkpoint}.npz"
#             # Load the data from the file
#             try:
#                 data = np.load(path + file)
#             except FileNotFoundError:
#                 continue
#             # Extract the losses
#             losses = data["losses"]
#             # Extract the accuracies
#             accs = data["accs"]
#             # Extract the final states
#             final_states = data["final_states"]
#             # Add results
#             if checkpoint_idx == 0:
#                 prev_checkpoint = 0
#             else:
#                 prev_checkpoint = checkpoints[checkpoint_idx-1]
#             # Find destination
#             for i in range(final_states.shape[0]):
#                 weights = final_states[i]
#                 if symmetry == 'sign':
#                     bool_array = find_zero_neurons(weights, net='vgg12', threshold=1e-2, bias=bias)
#                 elif symmetry == 'permutation':
#                     bool_array = find_matching_neurons(weights, net='vgg12', threshold=1e-2, bias=bias)
#                 # destination = bool_array.dot(1 << np.arange(bool_array.size - 1, -1, -1))
#                 destination = bool_array_to_id(bool_array) # Destination as hash string
#                 sub_destinations[prev_checkpoint+i] = destination
#                 if destination == target_destination:
#                     sub_in_target[prev_checkpoint+i] = 1
#                 else:
#                     sub_in_target[prev_checkpoint+i] = 0
#             # Add results
#             sub_losses[prev_checkpoint:checkpoint] = losses.flatten()
#             sub_accs[prev_checkpoint:checkpoint] = accs.flatten()
#         for all_result, sub_result in zip([in_target, all_losses, all_accs, destinations], [sub_in_target, sub_losses, sub_accs, sub_destinations]):
#             sub_result = sub_result.reshape((resolution,lvals[idx]))
#             sub_result = np.transpose(sub_result, (1,0))
#             all_result[int(np.sum(lvals[:idx])):int(np.sum(lvals[:idx+1])), :] = sub_result
#     np.savez(path + 'all_results.npz', in_target=in_target, all_losses=all_losses, all_accs=all_accs, destinations=destinations)
#     return in_target, all_losses, all_accs, destinations

def process_imaging(path, idxs, lvals, resolution, target_destination, bias=False, symmetry='sign', epoch=None, threshold=0.01, dataset="mnist", tag=''):
    """Visualize imaging results."""
    # Determine number of epochs 
    idx = idxs[0]
    pattern = re.compile(rf"final_states_{idx}_checkpoint_(\d+)")
    files = os.listdir(path)
    checkpoints = []
    for fname in files:
        match = pattern.search(fname)
        if match:
            checkpoints.append(int(match.group(1)))
    checkpoints.sort()
    checkpoint = checkpoints[0]
    if epoch is not None:
        file = f"final_states_{idx}_checkpoint_{checkpoint}_epoch_{epoch}.npz"
    else:
        file = f"final_states_{idx}_checkpoint_{checkpoint}.npz"
    data = np.load(path + file)
    if "epochs" in data.keys():
        nepochs = len(data["epochs"])
        epochs = data["epochs"]
    else:
        nepochs = 1
        epochs = []
    # Loop through all files in the directory to get results
    lres = np.sum(lvals)
    in_target = np.full((lres, resolution, nepochs), np.nan)
    all_losses = np.full((lres, resolution, nepochs), np.nan)
    all_accs = np.full((lres, resolution, nepochs), np.nan)
    # destinations = np.empty((lres, resolution), dtype=object)
    destinations = []
    # all_results = np.full((lres, resolution, 4), np.nan)
    for idx in idxs:
        # Find all checkpoints
        pattern = re.compile(rf"final_states_{idx}_checkpoint_(\d+)")
        files = os.listdir(path)
        checkpoints = []
        for fname in files:
            match = pattern.search(fname)
            if match:
                checkpoints.append(int(match.group(1)))
        checkpoints.sort()
        # Initialize sub-results for this idx
        sub_in_target = np.full((lvals[idx] * resolution, nepochs), np.nan)
        sub_losses = np.full((lvals[idx] * resolution, nepochs), np.nan)
        sub_accs = np.full((lvals[idx] * resolution, nepochs), np.nan)
        # sub_destinations = np.empty((lvals[idx] * resolution,), dtype=object)
        sub_destinations = []
        for checkpoint_idx, checkpoint in tqdm(enumerate(checkpoints)):
            if epoch is not None:
                file = f"final_states_{idx}_checkpoint_{checkpoint}_epoch_{epoch}.npz"
            else:
                file = f"final_states_{idx}_checkpoint_{checkpoint}.npz"
            # Load the data from the file
            try:
                data = np.load(path + file)
                # Extract the losses
                losses = data["losses"]
                # Extract the accuracies
                accs = data["accs"]
                # Extract the final states
                final_states = data["final_states"]
                # Add results
                if checkpoint_idx == 0:
                    prev_checkpoint = 0
                else:
                    prev_checkpoint = checkpoints[checkpoint_idx-1]
                # If only one epoch, add an epoch dimension
                if nepochs == 1:
                    losses = losses[:, np.newaxis]
                    accs = accs[:, np.newaxis]
                    final_states = final_states[:, :, np.newaxis]
                # Process results at each epoch
                destinations_across_epochs = []
                for epoch_idx in range(nepochs):
                    # Find destination
                    destinations_across_inits = []
                    for i in range(final_states.shape[0]):
                        weights = final_states[i, :, epoch_idx]
                        if symmetry == 'sign':
                            bool_array = find_zero_neurons(weights, net='vgg12', threshold=threshold, bias=bias, dataset=dataset)
                        elif symmetry == 'permutation':
                            bool_array = find_matching_neurons(weights, net='vgg12', threshold=threshold, bias=bias, dataset=dataset)
                        # destination = bool_array.dot(1 << np.arange(bool_array.size - 1, -1, -1))
                        # destination = bool_array_to_id(bool_array) # Destination as hash string
                        # sub_destinations[prev_checkpoint+i] = destination
                        # sub_destinations.append(bool_array)
                        # destinations_across_epochs.append(bool_array)
                        if np.all(bool_array[target_destination]): # All neurons that zero in target also zero in destination
                            sub_in_target[prev_checkpoint+i, epoch_idx] = 1
                        else:
                            sub_in_target[prev_checkpoint+i, epoch_idx] = 0
                        # if destination == target_destination:
                        #     sub_in_target[prev_checkpoint+i] = 1
                        # else:
                        #     sub_in_target[prev_checkpoint+i] = 0
                        destinations_across_inits.append(bool_array)
                    # Add results
                    sub_losses[prev_checkpoint:checkpoint, epoch_idx] = losses[:, epoch_idx].flatten()
                    sub_accs[prev_checkpoint:checkpoint, epoch_idx] = accs[:, epoch_idx].flatten()
                    destinations_across_inits = np.stack(destinations_across_inits, axis=0)
                    destinations_across_epochs.append(destinations_across_inits) # (num_inits, bool_array_size) 
                destinations_across_epochs = np.stack(destinations_across_epochs, axis=-1)
                sub_destinations.append(destinations_across_epochs) # (num_inits, bool_array_size, num_epochs)
            except FileNotFoundError:
                continue
        for all_result, sub_result in zip([in_target, all_losses, all_accs], [sub_in_target, sub_losses, sub_accs]):
            sub_result = sub_result.reshape((resolution,lvals[idx],-1))
            sub_result = np.transpose(sub_result, (1,0,2))
            all_result[int(np.sum(lvals[:idx])):int(np.sum(lvals[:idx+1])), :, :] = sub_result
        # Fill in missing checkpoints with np.nan
        num_missing = int(lvals[idx] * resolution - np.sum([sd.shape[0] for sd in sub_destinations]))
        for i in range(num_missing):
            sub_destinations.append(np.full([1, len(target_destination), nepochs], np.nan)) 
        sub_destinations = np.concatenate(sub_destinations, axis=0) # (total_num_inits, bool_array_size, num_epochs)
        sub_destinations = sub_destinations.reshape((resolution,lvals[idx], len(target_destination), nepochs))
        sub_destinations = np.transpose(sub_destinations, (1,0,2,3))
        destinations.append(sub_destinations)
    destinations = np.concatenate(destinations, axis=0)
    np.savez(path + f'all_results{tag}.npz', in_target=in_target, all_losses=all_losses, all_accs=all_accs, destinations=destinations, epochs=epochs)
    return in_target, all_losses, all_accs, destinations

def find_vanishing_count(path, idxs):
    # Loop through all files in the directory to get results
    vanishing_count = np.zeros(100) 
    layer_widths = [4,4,4,8,8,8,16,16,16,16] # For VGG12
    bounds = np.cumsum(layer_widths)
    same_layer = 0
    total_converging = 0
    for idx in idxs:
        # Find all checkpoints
        checkpoints = [f for f in os.listdir(path) if f.startswith(f"final_states_{idx}_checkpoint_")]
        checkpoints = [int(f.split('_')[-1].split('.')[0]) for f in checkpoints]
        checkpoints.sort()
        for checkpoint_idx, checkpoint in tqdm(enumerate(checkpoints)):
            file = f"final_states_{idx}_checkpoint_{checkpoint}.npz"
            # Load the data from the file
            try:
                data = np.load(path + file)
            except FileNotFoundError:
                continue
            # Extract the accuracies
            accs = data["accs"]
            # Extract the final states
            final_states = data["final_states"]
            # Find destination
            for i in range(final_states.shape[0]):
                weights = final_states[i]
                bool_array = find_zero_neurons(weights, net='vgg12', threshold=1e-2)
                if accs[i] > 0.5:
                    bool_array = bool_array.astype(int)
                    vanishing_count += bool_array
                    total_converging += 1
                    # Check if all zero neurons are in the same layer
                    neurons = np.argwhere(bool_array == 1)
                    layers = np.searchsorted(bounds, neurons, side='right')
                    if len(layers) > 0: # Check if all in the same layer
                        if np.all(layers == layers[0]): 
                            same_layer += 1
    print(f"Total converging: {total_converging}, All in same layer: {same_layer}, Percentage: {same_layer/total_converging:.2f}")
    np.save(path + 'vanishing_count.npy', vanishing_count)
    return vanishing_count

def submit_exponent(path, folder, epochs=30, momentum=0.9, weight_decay=0.0005, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0.5, bias=False, lref=17, tref=0.01, umins=None, 
                    umaxs=None, uress=None, N=5, split_idxs=None, is_gpu=False,
                    symmetry='sign', save_at='', lr=0.1):
    """Submit imaging jobs with default settings."""
    # Construct kwargs
    if is_gpu:
        parallel = True
        ngpus = 1
        mem = '16GB'
        walltime = '12:00:00'
    else:
        parallel = False
        ngpus = 0
        mem = '4GB'
        # walltime = '24:00:00'
        walltime = '72:00:00'
    if bias:
        bias = 'True'
    else:            
        bias = 'False'
    if accumulate_every is None:
        accumulate_every = 1
    kwargss_all = []
    for split_idx, umin, umax, ures in zip(split_idxs, umins, umaxs, uress):
        # Check if job is complete already
        if os.path.exists(path + folder + f"destinations_{split_idx}_checkpoint_{N*2}.npz"):
            continue
        kwargss_all.append({
            'net': "vgg12",
            'dataset': "mnist",
            'activation': activation,
            'batch_size': batch_size,
            'accumulate_every': accumulate_every,
            'lr': lr,
            'epochs': epochs, 
            'label_noise': label_noise,
            'momentum': momentum,
            'weight_decay': weight_decay,
            'bias': bias,
            'path': path,
            'folder': folder,
            'lref': lref,
            "tref": tref,
            "umin": umin,
            "umax": umax,
            "ures": ures,
            "N": N,
            "idx": split_idx,
            "parallel": parallel,
            "checkpoint": 10,
            "symmetry": symmetry,
            "save_at": save_at
            })
    
    print(f'Total jobs: {len(kwargss_all)} \n')
    
    script_name = "Code/dnn_exponent.py"
    select = 1; ncpus = 1
    email = 'anly2178@uni.sydney.edu.au'
    job_path = njoin(RT, 'PBSout')
    nstack = 1  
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

def submit_imaging(path, folder, epochs=30, lr=0.1, momentum=0.9, weight_decay=0.0005, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0.5, bias=False, lmins=None, lmaxs=None, lress=None, 
                    tmins=None, tmaxs=None, tress=None, split_idxs=None, is_gpu=False,
                    save_at=''):
    """Submit imaging jobs with default settings."""
    # Construct kwargs
    if is_gpu:
        parallel = True
        ngpus = 1
        mem = '16GB'
        walltime = '12:00:00'
    else:
        parallel = False
        ngpus = 0
        mem = '3GB'
        walltime = '24:00:00'
    kwargss_all = []
    if bias:
        bias = 'True'
    else:            
        bias = 'False'
    for split_idx, lmin, lmax, lres, tmin, tmax, tres in zip(split_idxs, lmins, lmaxs, lress, tmins, tmaxs, tress):
        kwargss_all.append({
            'net': "vgg12",
            'dataset': "mnist",
            'activation': activation,
            'batch_size': batch_size,
            'accumulate_every': accumulate_every,
            'lr': lr,
            'epochs': epochs, 
            'label_noise': label_noise,
            'momentum': momentum,
            'weight_decay': weight_decay,
            'bias': bias,
            'path': path,
            'folder': folder,
            'lmin': lmin,
            'lmax': lmax,
            'lres': lres,
            "tmin": tmin,
            "tmax": tmax,
            "tres": tres,
            "idx": split_idx,
            "parallel": parallel,
            "save_at": save_at
            })
    
    print(f'Total jobs: {len(kwargss_all)} \n')
    
    script_name = "Code/dnn_imaging.py"
    select = 1; ncpus = 1
    email = 'anly2178@uni.sydney.edu.au'
    job_path = njoin(RT, 'PBSout')
    nstack = 1  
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
        
def submit_one_bit(path, folder, label_noise, lref, tref, split_idxs):
    """Submit jobs for experiment with one-bit perturbations."""
    # Construct kwargs
    parallel = False
    ngpus = 0
    mem = '12GB'
    walltime = '8:00:00'
    kwargss_all = []
    N = int(12036 / len(split_idxs)) + (12036 % len(split_idxs) > 0)  # Number of networks per split
    for split_idx in split_idxs:
        # Check if job is complete already
        if os.path.exists(path + folder + f"destinations_{split_idx}_checkpoint_{N}.npz"):
            continue
        kwargss_all.append({
            'net': "vgg12",
            'dataset': "mnist",
            'batch_size': 128,
            'lr': 0.1,
            'epochs': 30, 
            'label_noise': label_noise,
            'momentum': 0.9,
            'weight_decay': 0.0005,
            'bias': 'n',
            'path': path,
            'folder': folder,
            'lref': lref,
            "tref": tref,
            "idx": split_idx,
            "N": N,
            "parallel": parallel,
            "checkpoint": 10
            })
    
    print(f'Total jobs: {len(kwargss_all)} \n')
    
    script_name = "Code/dnn_one_bit.py"
    select = 1; ncpus = 1
    email = 'anly2178@uni.sydney.edu.au'
    job_path = njoin(RT, 'PBSout')
    nstack = 1  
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
        
def submit_sweep(lrs, seeds, net='vgg12', optimizer='sgd', dataset='mnist', 
                 epochs=30, momentum=0.9, weight_decay=0.0005, 
                 activation='tanh', batch_size=128, accumulate_every=None, 
                 label_noise=0.5, bias=False, regularisation='l2'):
    """Submit imaging jobs with default settings."""
    # Construct kwargs
    parallel = False
    ngpus = 0
    mem = '4GB'
    walltime = '6:00:00'
    if bias:
        bias = 'True'
    else:            
        bias = 'False'
    if accumulate_every is None:
        accumulate_every = 1
    kwargss_all = []
    for lr in lrs:
        for seed in range(123, 123 + seeds):
            folder = "Results/dnn/" + str(net) 
            folder += "_" + str(dataset) + "_" + str(optimizer) + "_" + str(regularisation) + "_" + str(activation) + "_batch_size_" + str(batch_size) + "_lr_" + str(lr) + "_epochs_" + str(epochs) + "_momentum_" + str(momentum) + "_weight_decay_" + str(weight_decay) + "_bias_" + str(bias) + "_seed_" + str(seed) 
            if label_noise > 0:
                folder += "_label_noise_" + str(label_noise)
            folder += "/"
            if os.path.exists(os.path.join(folder, "learning_curves.npz")):
                print(f"Skipping already completed job: {folder}")
                continue
            kwargss_all.append({
                'net': net,
                'optimizer': optimizer,
                'dataset': dataset,
                'activation': activation,
                'batch_size': batch_size,
                'lr': lr,
                'epochs': epochs, 
                'accumulate_every': accumulate_every,
                'label_noise': label_noise,
                'momentum': momentum,
                'weight_decay': weight_decay,
                'regularisation': regularisation,
                'bias': bias,
                'seed': seed,
                })
    
    print(f'Total jobs: {len(kwargss_all)} \n')
    
    script_name = "Code/dnn_train_one.py"
    select = 1; ncpus = 1
    email = 'anly2178@uni.sydney.edu.au'
    job_path = njoin(RT, 'PBSout')
    nstack = 1  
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

if __name__ == "__main__":
    #-----------------------------------VGG-main-----------------------------------#
    ##### Training #####
    train(net="vgg12", save_final=True, dataset="mnist", lr=0.1, batch_size=128, epochs=250, save_every=None, eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005) 
    
    ##### Create longitudinal and transverse vectors #####
    # Due to intrinsic sensitivity, as established in the paper, care has to be taken when specifying the vanishing neurons.
    # To check the vanishing neurons, see dnn_analysis.ipynb.
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" 
    long_vecs, trans_vecs = create_ltvecs_sign(net="vgg12", bias=False, conv_num=[], conv_zero_neurons=[], dense_num=[1], dense_zero_neurons=[[0,4,5,9,11,15]], nl=2, nt=1)
    np.savez(path + "ltvecs.npz", long_vecs=np.array(long_vecs), trans_vecs=np.array(trans_vecs))
    
    ##### Visualize training trajectory #####
    final_state = np.load("Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/final_state.npy") 
    train(net="vgg12", dataset="mnist", batch_size=128, lr=0.1, epochs=250, initialization=None, 
          init_tag=None, save=True, save_final=True, save_folder="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/", 
          eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005, bias=False, save_trajectory=True, 
          save_every=None, save_tag='', compute_lyap=False, long_vec=None, trans_vec=None,
          project=True, project_file="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/ltvecs.npz")

    ##### Riddled basins imaging #####
    # Run dnn_imaging.py with the following parameters:
    # 1. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=9.763779527559056 --label_noise=0.5 --idx=0 --parallel=True
    # 2. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=10.078740157480315 --lmax=19.84251968503937 --label_noise=0.5 --idx=1 --parallel=True
    # 3. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=20.15748031496063 --lmax=29.921259842519685 --label_noise=0.5 --idx=2 --parallel=True
    # 4. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=30.236220472440944 --lmax=40 --label_noise=0.5 --idx=3 --parallel=True
    # 5. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16 --lmax=16.00024409448819 --label_noise=0.5 --idx=0 --parallel=True
    # 6. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.00025196850394 --lmax=16.000496062992127 --label_noise=0.5 --idx=1 --parallel=True
    # 7. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.000503937007874 --lmax=16.000748031496062 --label_noise=0.5 --idx=2 --parallel=True
    # 8. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.000755905511813 --lmax=16.001 --label_noise=0.5 --idx=3 --parallel=True
    # If a PBS system is available, you can use dnn_image.sh to submit jobs.

    ##### Aggregating results of imaging #####
    # Large-scale 
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/ltvecs.npz"
    target_destination = find_matching_neurons(np.load(path)["long_vecs"][0,:], bias=False, threshold=0)
    gpu_idxs = [0,1,2,3]
    ngpu_lvals = [32,32,32,32]
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image/"
    resolution = 128
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination)
    
    # Zoom-in
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/final_state.npy"
    final_state = np.load(path)
    target_destination = find_zero_neurons(final_state)
    gpu_idxs = [0,1,2,3]
    ngpu_lvals = [32,32,32,32]
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image_zoom/"
    resolution = 128
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination)

    # Lower learning rate
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/final_state.npy"
    final_state = np.load(path)
    target_destination = find_zero_neurons(final_state)
    gpu_idxs = [0,1,2,3]
    ngpu_lvals = [32,32,32,32]
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image_lr_0.05/"
    resolution = 128
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination)
    
    # Different seed
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" 
    long_vecs, trans_vecs = create_ltvecs_sign(net="vgg12", bias=False, conv_num=[], conv_zero_neurons=[], dense_num=[1], dense_zero_neurons=[[0,4,5,9,11,15]], nl=2, nt=1, seed=1)
    np.savez(path + "ltvecs_2.npz", long_vecs=np.array(long_vecs), trans_vecs=np.array(trans_vecs))
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/ltvecs_2.npz"
    target_destination = find_zero_neurons(np.load(path)["long_vecs"][0,:], bias=False, threshold=0)
    gpu_idxs = [0,1]
    ngpu_lvals = [32,32]
    resolution = 64
    epoch = 40
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image_2/"
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination, symmetry='sign', epoch=epoch)
    
    # Different thresholds
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/ltvecs_2.npz"
    target_destination = find_zero_neurons(np.load(path)["long_vecs"][0,:], bias=False, threshold=0)
    gpu_idxs = [0,1]
    ngpu_lvals = [32,32]
    resolution = 64
    epoch = 40
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image_2/"
    thresholds = [0.01, 0.1, 1]
    for threshold in thresholds:
        process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination, symmetry='sign', epoch=epoch, threshold=threshold, tag='_' + str(threshold))
    
    ##### Count vanishing neurons #####
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image/"
    idxs = [0,1,2,3]
    find_vanishing_count(path, idxs)
    
    #### Calculate uncertainty exponent #####
    # Run dnn_exponent.py with the following parameters to get GPU results:
    # 1. --epochs=30 --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=0 --parallel=True
    # 2. --epochs=30 --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=1 --parallel=True
    # 3. --epochs=30 --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=2 --parallel=True
    # 4. --epochs=30 --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=3 --parallel=True
    # 5. --epochs=30 --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=4 --parallel=True
    # If you have a PBS system, you can use dnn_exponent.sh to submit jobs.
    
    # To get CPU results, one could run again with --parallel=False. The code to process results must be changed accordingly. 
    # Alternatively, to avoid changing this, submit jobs through PBS using the following code - first adapt qsub_parser.py and constants.py to your system:
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 10) # Stack 10 times 
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=40, momentum=0.9, weight_decay=0.0005, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0.5, bias=False, lref=16.0005, tref=0.0355, umins=umins, 
                    umaxs=umaxs, uress=uress, N=50, split_idxs=split_idxs, is_gpu=False, save_at='20,25,30,35,40')
    
    # Learning rate 0.001 - no riddling
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 10) # Stack 10 times 
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu_0.001/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=40, momentum=0.9, weight_decay=0.0005, lr=0.001,
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0.5, bias=False, lref=16.0005, tref=0.0355, umins=umins, 
                    umaxs=umaxs, uress=uress, N=25, split_idxs=split_idxs, is_gpu=False, save_at='20,25,30,35,40')
    
    # Different seed 
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 10) # Stack 10 times 
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu_2/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=40, momentum=0.9, weight_decay=0.0005, lr=0.1,
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0.5, bias=False, lref=30, tref=0.08, ltfile='ltvecs_2.npz', umins=umins, 
                    umaxs=umaxs, uress=uress, N=25, split_idxs=split_idxs, is_gpu=False, save_at='20,25,30,35,40')
    
    ##### Uncertain fraction for 1-bit change to each parameter #####
    # Run dnn_one_bit.py with the following parameters to get results:
    # 1. --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="one_bit/" --N=12036 --checkpoint=10 --parallel=False
    # This method would require minor changes to the code for processing results in dnn_analysis.
    # Alternatively, to speed this up, we split this into 120 jobs using PBS below - first adapt qsub_parser.py and constants.py to your system.
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" 
    folder = "one_bit/"
    label_noise = 0.5
    lref = 16.0005
    tref = 0.0355
    split_idxs = np.arange(120, dtype=int) 
    submit_one_bit(path, folder, label_noise, lref, tref, split_idxs)
    
    #### Comparing accuracy for 1-bit vs different seeds (initialization + mini-batch ordering) #####
    # Run dnn_compare_accuracy.py with the following parameters to get results:
    # 1. --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="compare_accuracy/" --lref=16.0005 --tref=0.0355 --N=100 --checkpoint=10 --mode="bit"
    # 2. --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="compare_accuracy/" --lref=16.0005 --tref=0.0355 --N=100 --checkpoint=10 --mode="init_seed"
    # 3. --path="Results/dnn/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="compare_accuracy/" --lref=16.0005 --tref=0.0355 --N=100 --checkpoint=10 --mode="random" --magnitude=-14
    # 4-12. Same as 3. replacing --magnitude with -13, -12, -11, -10, -9, -8, -7, -6, -5.
    # If you have a PBS system, you can use compare_accuracy.sh to submit jobs.

    ##### Learning rate sweep #####
    lrs = np.logspace(-3, 0, 10)
    seeds = 5
    for lr in lrs:
        for seed in range(seeds):
            train(net="vgg12", save_final=True, dataset="mnist", lr=lr, batch_size=128, epochs=100, save_every=None, eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005, seed=seed) 
                
    #### Calculate local Lyapunov exponents by continuing trajectory from final state #####
    # Start from projection of final state onto the subspace
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/"
    final_state = np.load(path + 'final_state.npy')
    net = unflatten_params(final_state, net="vgg12")
    net = zero_out_neurons(net, layer_type='Dense', layer_num=1, zero_neurons=[0,4,5,9,11,15], bias=False)
    # Random longitudinal and transverse vectors for calculating local Lyapunov exponents
    vecs = np.load(path + "ltvecs.npz")
    long_vec = vecs['long_vecs'][0,:]
    trans_vec = vecs['trans_vecs'][0,:]
    # Calculate local Lyapunov exponents across 50 epochs
    train(net="vgg12", dataset="mnist", batch_size=128, lr=0.1, epochs=50, 
          initialization=net, init_tag='_lles', save_final=True, save_folder=None, 
          eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005, 
          bias=False, save_trajectory=True, save_every=1, 
          compute_lyap=True, long_vec=long_vec, trans_vec=trans_vec)
    
    #-----------------------------------VGG-nln-----------------------------------#
    train(net="vgg12", save_final=True, dataset="mnist", lr=0.1, batch_size=128, epochs=30, save_every=None, eval_every=1, label_noise=0, momentum=0.9, weight_decay=0.01, seed=0) 
    
    ##### Create longitudinal and transverse vectors #####
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" 
    long_vecs, trans_vecs = create_ltvecs_perm(net="vgg12", bias=False, conv_signs=[+1,], conv_num=[3,], 
                                               conv_equal_neurons=[[(6,7)],], 
                                               dense_signs=[+1], dense_num=[1], dense_equal_neurons=[[(4,14)]], nl=2, nt=1)
    np.savez(path + "ltvecs.npz", long_vecs=np.array(long_vecs), trans_vecs=np.array(trans_vecs))
    
    ##### Riddled basins imaging #####
    # Run dnn_imaging.py with the following parameters:
    # 1. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=19.68253968 --label_noise=0 --idx=0 --parallel=True --bias=False --weight_decay=0.01
    # 2. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=20.31746032 --lmax=40 --label_noise=0 --idx=1 --parallel=True --bias=False --weight_decay=0.01
    # If a PBS system is available, you can use dnn_image.sh to submit jobs.
    
    ##### Aggregating results of imaging #####
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/ltvecs.npz" 
    target_destination = find_matching_neurons(np.load(path)["long_vecs"][0,:], bias=False, threshold=0)
    gpu_idxs = [0,1]
    ngpu_lvals = [32,32]
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/image/"
    resolution = 64
    epoch = 30
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination, symmetry='permutation', bias=False, epoch=epoch)
    
    ##### Calculate uncertainty exponent #####
    # Run dnn_exponent.py with the following parameters to get GPU results:
    # 1. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent/" --lref=26 --tref=0.1 --label_noise=0 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.1
    # 2. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent/" --lref=26 --tref=0.1 --label_noise=0 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.1
    # 3. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent_0.001/" --lref=26 --tref=0.1 --label_noise=0 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.001
    # 4. --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent_0.001/" --lref=26 --tref=0.1 --label_noise=0 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.001
    # If you have a PBS system, you can use dnn_exponent.sh to submit jobs.
    
    # To get CPU results, submit jobs through PBS using the following code - first adapt qsub_parser.py and constants.py to your system:
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 10) # Stack 10 times (100 CPUs)
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=30, momentum=0.9, weight_decay=0.01, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0, bias=False, lref=26, tref=0.1, umins=umins, 
                    umaxs=umaxs, uress=uress, N=25, split_idxs=split_idxs, is_gpu=False,
                    symmetry='perm', save_at='20,25,30')
    
    # Outside riddling regime
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 10) # Stack 10 times (100 CPUs)
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu_0.001/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=30, momentum=0.9, weight_decay=0.01, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0, bias=False, lref=26, tref=0.1, umins=umins, 
                    umaxs=umaxs, uress=uress, N=25, split_idxs=split_idxs, is_gpu=False,
                    symmetry='perm', save_at='20,25,30', lr=0.001)
    
    # Point of optimal performance - no riddling!
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 10) # Stack 10 times (100 CPUs)
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu_0.01/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=30, momentum=0.9, weight_decay=0.01, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0, bias=False, lref=26, tref=0.1, umins=umins, 
                    umaxs=umaxs, uress=uress, N=25, split_idxs=split_idxs, is_gpu=False,
                    symmetry='perm', save_at='20,25,30', lr=0.01)
    
    ##### LR sweep #####
    lrs = np.logspace(-3, 0, 10)
    seeds = 5
    for lr in lrs:
        for seed in range(123, seeds+123):
            train(net="vgg12", save_final=True, dataset="mnist", lr=lr, batch_size=128, epochs=30, save_every=None, eval_every=1, label_noise=0, momentum=0.9, weight_decay=0.01, seed=seed) 
    
    #-----------------------------------VGG-bias-----------------------------------#
    train(net="vgg12", save_final=True, dataset="mnist", lr=0.1, batch_size=128, epochs=250, save_every=None, eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005, bias=True) 
    
    ##### Create longitudinal and transverse vectors #####
    # Due to intrinsic sensitivity, as established in the paper, care has to be taken when specifying the vanishing neurons.
    # To check the vanishing neurons, see dnn_analysis.ipynb.
    path = "Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" 
    long_vecs, trans_vecs = create_ltvecs_sign(net="vgg12", bias=True, conv_num=[], conv_zero_neurons=[], dense_num=[1], dense_zero_neurons=[[1,2,5,8,9,10,13]], nl=2, nt=1)
    np.savez(path + "ltvecs.npz", long_vecs=np.array(long_vecs), trans_vecs=np.array(trans_vecs))
    
    ##### Riddled basins imaging #####
    # Run dnn_imaging.py with the following parameters:
    # 1. --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=19.68253968 --label_noise=0.5 --idx=0 --parallel=True --bias=True
    # 2. --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=20.31746032 --lmax=40 --label_noise=0.5 --idx=1 --parallel=True --bias=True
    # If a PBS system is available, you can use dnn_image.sh to submit jobs.
    
    ##### Aggregating results of imaging #####
    path = "Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/ltvecs.npz"
    target_destination = find_zero_neurons(np.load(path)["long_vecs"][0,:], bias=True, threshold=0)
    gpu_idxs = [0,1]
    ngpu_lvals = [32,32]
    path = "Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/image/"
    resolution = 64
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination, symmetry='sign', bias=True, epoch=30)
    
    ##### Calculate uncertainty exponent #####
    # Run dnn_exponent.py with the following parameters to get GPU results:
    # 1. --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True
    # 2. --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True
    # 3. --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu_0.001/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True --lr=0.001
    # 4. --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu_0.001/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True --lr=0.001
    # If you have a PBS system, you can use dnn_exponent.sh to submit jobs.
    
    # To get CPU results, submit jobs through PBS using the following code - first adapt qsub_parser.py and constants.py to your system:
    path = "Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 10) # Stack 10 times (100 CPUs)
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=30, momentum=0.9, weight_decay=0.0005, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0.5, bias=True, lref=17, tref=0.11, umins=umins, 
                    umaxs=umaxs, uress=uress, N=25, split_idxs=split_idxs, is_gpu=False)
    
    # No riddling
    path = "Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" 
    umins = np.linspace(-14,-5,10) 
    umins = np.tile(umins, 3) # Stack 10 times (100 CPUs)
    umins = np.sort(umins)
    umaxs = umins
    uress = np.ones(len(umins), dtype=int)
    # Create save folder
    folder = "exponent_cpu_0.001/"
    if not os.path.exists(path + folder):
        os.makedirs(path + folder)
    split_idxs = np.arange(len(umins), dtype=int)
    submit_exponent(path, folder, epochs=30, momentum=0.9, weight_decay=0.0005, 
                    activation='tanh', batch_size=128, accumulate_every=None, 
                    label_noise=0.5, bias=True, lref=17, tref=0.11, umins=umins, 
                    umaxs=umaxs, uress=uress, N=75, split_idxs=split_idxs, is_gpu=False,
                    lr=0.001) 
    
    ##### LR sweep #####
    submit_sweep(
        lrs=np.logspace(-3, 0, 10),
        seeds=5,
        net="vgg12",
        optimizer="sgd",
        dataset="mnist",
        epochs=250,
        momentum=0.9,
        weight_decay=0.0005,
        activation='tanh',
        batch_size=128,
        label_noise=0.5,
        bias=True,
        regularisation='l2'
    )
    
    #-----------------------------------VGG-ReLU-----------------------------------#
    train(net="vgg12", activation=nn.relu, save_final=True, dataset="mnist", lr=0.1, batch_size=128, epochs=250, save_every=None, eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005, seed=1) 
    
    ##### Create longitudinal and transverse vectors #####
    path = "Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" 
    long_vecs, trans_vecs = create_ltvecs_sign(net="vgg12", bias=False, conv_num=[], conv_zero_neurons=[], dense_num=[1,], dense_zero_neurons=[[5,]], nl=2, nt=1)
    np.savez(path + "ltvecs.npz", long_vecs=np.array(long_vecs), trans_vecs=np.array(trans_vecs))
    
    ##### Riddled basins imaging #####
    # Run dnn_imaging.py with the following parameters:
    # 1. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=5 --lmin=12 --lmax=17.904761904761905 --label_noise=0.5 --idx=0 --parallel=True --activation="relu" --lr=0.1 
    # 2. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=5 --lmin=18.095238095238095 --lmax=24 --label_noise=0.5 --idx=1 --parallel=True --activation="relu" --lr=0.1
    # If a PBS system is available, you can use dnn_image.sh to submit jobs.
    
    ##### Aggregating results of imaging #####
    # Large-scale 
    path = "Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/ltvecs.npz"
    target_destination = find_zero_neurons(np.load(path)["long_vecs"][0,:], bias=False, threshold=0)
    gpu_idxs = [0,1]
    ngpu_lvals = [32,32]
    resolution = 64
    epoch = 30
    path = "Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/image/"
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination, symmetry='sign', epoch=epoch)
    
    ##### Calculate uncertainty exponent #####
    # Run dnn_exponent.py with the following parameters to get GPU results:
    # 1. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=0 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=25 --save_at='20,25,30' 
    # 2. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=1 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=75 --save_at='20,25,30'
    # 3. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=2 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=75 --save_at='20,25,30'
    # 4. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=3 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=75 --save_at='20,25,30'
    # 5. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent_0.001/" --lref=18 --tref=1 --label_noise=0.5 --idx=0 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --lr=0.001
    # 6. --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent_0.001/" --lref=18 --tref=1 --label_noise=0.5 --idx=1 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --lr=0.001
    # If you have a PBS system, you can use dnn_exponent.sh to submit jobs.
    
    ##### LR sweep #####
    submit_sweep(
        lrs=np.logspace(-3, 0, 10),
        seeds=5,
        net="vgg12",
        optimizer="sgd",
        dataset="mnist",
        epochs=250,
        momentum=0.9,
        weight_decay=0.0005,
        activation='relu',
        batch_size=128,
        label_noise=0.5,
        bias=False,
        regularisation='l2'
    )
    
    #-----------------------------------EXTRA-----------------------------------#
    # Run dnn_fspace_uncertainty.py with the following arguments to get functional analysis results:
    # For VGG-main
    # 1. --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --load_folder="exponent_cpu_new/" --save_folder="fspace/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=500 --ncpus_per_unc=10
    # 2. --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --load_folder="exponent_cpu_0.001/" --save_folder="fspace_0.001/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10
    # For VGG-nln
    # 1. --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --load_folder="exponent_cpu/" --save_folder="fspace/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10
    # 2. --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --load_folder="exponent_cpu_0.001/" --save_folder="fspace_0.001/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10
    # For VGG-bias
    # 1. --net=vgg12 --dataset=mnist --activation=tanh --bias=True --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --load_folder="exponent_cpu/" --save_folder="fspace_cpu/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10
    # 2. --net=vgg12 --dataset=mnist --activation=tanh --bias=True --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --load_folder="exponent_cpu_0.001/" --save_folder="fspace_cpu_0.001/" --uncertainty="np.logspace(-14,-5,10)" --ncpus_per_unc=3 --N=225 --gpu=False
    # For VGG-ReLU
    # 1. --net=vgg12 --dataset=mnist --activation=relu --bias=False --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --load_folder="exponent/" --save_folder="fspace/" --uncertainty="np.logspace(-14,-5,10)" --gpu=True --N=250 --keys="[0,1,2,3]"
    # 2. --net=vgg12 --dataset=mnist --activation=relu --bias=False --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --load_folder="exponent_0.001/" --save_folder="fspace_0.001/" --uncertainty="np.logspace(-14,-5,10)" --gpu=True --N=250 --keys="[0,1]"
    # Run dnn_fspace_metrics.py with the following arguments to get functional similarity of networks with identical generalization:
    # --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --resolution=128 --nsplit=4
    # These can also be run through dnn_fpsace.sh if you have a PBS system.

    # Run dnn_plot_uncertainty.py to plot uncertainty analysis
    # Run dnn_plot_sweep.py to plot LR sweeps.
    # Run dnn_plot_sim_acc.py (once all experiments are done, including those in Code/experiments/) to plot similarity vs accuracy trends.
    