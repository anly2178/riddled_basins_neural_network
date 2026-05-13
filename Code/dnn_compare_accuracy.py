import os 
import argparse
from mutils import str2bool

# Determine whether to use GPUs
parser = argparse.ArgumentParser()
parser.add_argument('--parallel', type=str2bool, nargs='?', const=False, default=False, help="Whether to use parallel training")
args, remaining_argv = parser.parse_known_args()

# Set JAX platform before import
if not args.parallel:
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ["JAX_PLATFORM_NAME"] = "cpu"

import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
from flax.training.train_state import TrainState
import numpy as np
from dnn_main import load_dataset, compute_accuracy, compute_loss, unflatten_params
from dnn_main import VGG12
from functools import partial
import os 
import gc
import re

def custom_create_train_state(param_idx, net, apply_fn, bias, learning_rate, momentum, weight_decay, mode, reference=None, magnitude=None):
    if mode == 'bit':
        params = reference
        # View the float array as int64 (bit-level reinterpretation)
        params_int = params.view(np.int32).copy()
        # Flip the least significant bit 
        params_int[param_idx] ^= 1
        # View back as float64
        params = params_int.view(np.float32)
        # Initialize network
        params = unflatten_params(params, net=net, bias=bias)
        tx = optax.sgd(learning_rate, momentum=momentum)
        if weight_decay > 0:
            tx = optax.chain(optax.add_decayed_weights(weight_decay), tx)
    elif mode == 'random':
        key = jax.random.PRNGKey(param_idx)
        perturbation = jax.random.uniform(key, shape=reference.shape, minval=-10**magnitude, maxval=10**magnitude)
        params = reference + perturbation
        params = unflatten_params(params, net=net, bias=bias)
        tx = optax.sgd(learning_rate, momentum=momentum)
        if weight_decay > 0:
            tx = optax.chain(optax.add_decayed_weights(weight_decay), tx)
    elif mode == 'init_seed':
        input = jnp.ones([1, 32, 32, 1])
        key = jax.random.PRNGKey(param_idx)
        params = model.init(key, input)["params"]
        tx = optax.sgd(learning_rate, momentum=momentum)
        if weight_decay > 0:
            tx = optax.chain(optax.add_decayed_weights(weight_decay), tx)
    return TrainState.create(apply_fn=apply_fn, params=params, tx=tx)

loss_and_grad_fn = jax.value_and_grad(compute_loss)

@partial(jax.jit, static_argnames=["apply_fn"])
def train_step(state, apply_fn, x, y):
    loss, grad = loss_and_grad_fn(state.params, apply_fn, x, y)
    state = state.apply_gradients(grads=grad)
    return state, loss
    
def find_highest_checkpoint(path, folder, mode):
    """Find the highest checkpoint number in a directory."""
    files = os.listdir(path+folder)
    checkpoints = []
    for file in files:
        if f"{mode}_accuracies_" in file:
            match = re.search(r"accuracies_(\d+)", file)
            if match:
                checkpoints.append(int(match.group(1)))
    if len(checkpoints) == 0:
        return 0
    else:
        return max(checkpoints)

if __name__ == '__main__':
    print(jax.devices())
    parser = argparse.ArgumentParser(description='Compare accuracy of DNNs with different perturbations.')
    parser.add_argument('--net', type=str, default='vgg12', help='Networks available: vgg12')
    parser.add_argument('--dataset', type=str, default='mnist', help='Datasets available: mnist')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--label_noise', type=float, default=0.5, help='Amount of label noise, 0 to 1')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='Weight_decay')
    parser.add_argument('--bias', type=str2bool, nargs='?', const=False, default=False, help="Whether to use bias parameters")
    parser.add_argument('--path', type=str, help='Path to directory')
    parser.add_argument('--folder', type=str, help='Folder to save results')
    parser.add_argument('--lref', type=float, default=16.0005, help='Longitudinal coordinate of reference point')
    parser.add_argument('--tref', type=float, default=0.0355, help='Transverse coordinate of reference point')
    parser.add_argument('--N', type=int, default=100, help='Total number of networks to train')
    parser.add_argument('--checkpoint', type=int, default=None, help='Save every checkpoint')
    parser.add_argument('--mode', type=str, default='bit', help='Mode of perturbation: bit, random, init_seed')
    parser.add_argument('--magnitude', type=int, default=-14, help='Magnitude of perturbation for random mode')
    args = parser.parse_args()
    
    # Directory to save results 
    if args.mode == 'random':
        args.folder = f"compare_accuracy/random_magnitude_{args.magnitude}/"
    os.makedirs(args.path + args.folder, exist_ok=True)
    
    # Load dataset
    train_ds, test_ds = load_dataset(batch_size=args.batch_size, dataset=args.dataset, label_noise=args.label_noise)
    
    # Get activation function
    if args.activation == 'tanh':
        activation = nn.tanh
    elif args.activation == 'relu':
        activation = nn.relu
    else:
        raise ValueError("Invalid activation function")
    
    # Get apply function
    if args.net == 'vgg12':
        model = VGG12(bias=args.bias, activation=activation)
    apply_fn = model.apply
    
    if args.mode == 'bit' or args.mode == 'random':
        # Create reference point 
        data = np.load(args.path + "ltvecs.npz")
        long_vec = data['long_vecs'][0,:]
        trans_vec = data['trans_vecs'][0,:]
        reference = args.lref * long_vec + args.tref * trans_vec
        assert reference.dtype == np.float32, "Reference vector must be float32"
    elif args.mode == 'init_seed':
        reference = None
    
    # Index of parameters to perturb (random numbers between 0 and 12036)
    np.random.seed(0)
    param_idxs = np.random.choice(np.arange(0, 12036), size=args.N, replace=False)

    # Start from last checkpoint
    skip = find_highest_checkpoint(args.path, args.folder, args.mode)
    ntrained = skip
    # For saving
    if ntrained > 0:
        path = args.path + args.folder + f"{args.mode}_accuracies_{ntrained}.npz"
        data = np.load(path)
        accuracies = data['accuracies']
        to_train = len(accuracies)
    else:
        accuracies = np.zeros(args.N)
        to_train = args.N
    while ntrained < to_train:
        ntrained += 1
        param_idx = param_idxs[ntrained-1]
        # If state can be loaded from uncertainty results then skip training
        state = custom_create_train_state(param_idx, args.net, apply_fn, args.bias, args.lr, args.momentum, args.weight_decay, args.mode, reference=reference, magnitude=args.magnitude)
        # Training loop
        for epoch in range(args.epochs):
            for batch in train_ds:
                x, y = batch["image"], batch["label"]
                state, loss = train_step(state, apply_fn, x, y)
        gc.collect()
        jax.clear_caches()
        accuracy = compute_accuracy(state.params, apply_fn, jnp.array(test_ds["image"]), jnp.array(test_ds["label"]))
        accuracies[ntrained-1] = accuracy
        if ntrained % args.checkpoint == 0:
            path = args.path + args.folder + f"{args.mode}_accuracies_{ntrained}.npz"
            np.savez(path, accuracies=accuracies)
    path = args.path + args.folder + f"{args.mode}_accuracies_{ntrained}.npz"
    np.savez(path, accuracies=accuracies)