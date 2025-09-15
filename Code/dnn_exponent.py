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
from flax.training.train_state import TrainState
import numpy as np
from dnn_main import load_dataset, compute_loss, flatten_params, unflatten_params
from dnn_main import VGG12
from functools import partial
import os 
import gc
import re

def custom_create_train_state(key, net, apply_fn, bias, learning_rate, momentum, weight_decay, reference, uncertainty):
    perturbation = jax.random.uniform(key, shape=reference.shape, minval=-uncertainty/2, maxval=uncertainty/2)
    params = reference + perturbation
    params = unflatten_params(params, net=net, bias=bias)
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

# Batch training function
def batch_train(batched_state, apply_fn, train_ds, epochs): 
    """Train a fully connected neural network on MNIST."""
    parallel_train_step = jax.vmap(train_step, in_axes=(0, None, None, None)) 
    for epoch in range(epochs):
        for batch in train_ds:
            x, y = batch["image"], batch["label"]
            batched_state, losses = parallel_train_step(batched_state, apply_fn, x, y)
    return batched_state, losses
    
def find_highest_checkpoint(path, folder, idx):
    """Find the highest checkpoint number in a directory."""
    files = os.listdir(path+folder)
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
    
def load_wcat(net, layer_type, layer_num):
    key1 = layer_type + f"_{layer_num}"
    key2 = layer_type + f"_{layer_num+1}"
    if layer_type == 'Dense':
        win = net[key1]['kernel'].T
        try: # Check if bias
            win = jnp.concatenate((win, jnp.expand_dims(net[key1]['bias'], axis=1)), axis=1)
        except KeyError:
            pass
        wout = net[key2]['kernel']
    elif layer_type == 'Conv':
        win = net[key1]['kernel']
        win = jnp.transpose(win, [3,2,0,1])
        win = win.reshape(win.shape[0],-1)
        try: # Check if bias
            win = jnp.concatenate((win, jnp.expand_dims(net[key1]['bias'], axis=1)), axis=1)
        except KeyError:
            pass
        wout = net[key2]['kernel']
        wout = jnp.transpose(wout, [2,3,0,1])
        wout = wout.reshape(wout.shape[0], -1)
    w_cat = jnp.concatenate((win, wout), axis=1)
    return w_cat
    
def find_zero_neurons(weights, net='vgg12', threshold=1e-2):
    net = unflatten_params(weights, net='vgg12')
    zero_neurons = []
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                zero_neurons += list(jnp.linalg.norm(w_cat, axis=1) < threshold)
                layer_num += 1
            except KeyError:
                break
    return jnp.array(zero_neurons)

def find_destination(params):
    bool_array = find_zero_neurons(params, net='vgg12', threshold=1e-2)
    bool_array = bool_array.astype(jnp.uint32)  # ensure numeric type
    weights = jnp.left_shift(jnp.uint32(1), jnp.arange(bool_array.size - 1, -1, -1, dtype=jnp.uint32))
    destination = jnp.dot(bool_array, weights)
    return destination

# Main function
if __name__ == '__main__':
    print(jax.devices())
    parser = argparse.ArgumentParser(description='Calculate the uncertainty exponent.')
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
    parser.add_argument('--umin', type=float, default=-14, help='Minimum log10(uncertainty)')
    parser.add_argument('--umax', type=float, default=-5, help='Maximum log10(uncertainty)')
    parser.add_argument('--ures', type=int, default=10, help='Resolution of uncertainty values')
    parser.add_argument('--N', type=int, default=100, help='Number of networks for each uncertainty')
    parser.add_argument('--idx', type=int, default=0, help='Index of job')
    parser.add_argument('--checkpoint', type=int, default=None, help='Save every checkpoint')
    parser.add_argument('--parallel', type=str2bool, nargs='?', const=False, default=False, help="Whether to use parallel training")
    args = parser.parse_args()
    
    # Directory to save results 
    os.makedirs(args.path + args.folder, exist_ok=True)
    
    key = jax.random.PRNGKey(args.idx)
    
    # Load dataset
    train_ds, test_ds = load_dataset(batch_size=args.batch_size, dataset=args.dataset, label_noise=args.label_noise)
    
    # Get apply function
    if args.net == 'vgg12':
        model = VGG12(bias=args.bias)
    apply_fn = model.apply
    
    # Create reference point
    data = np.load(args.path + "ltvecs.npz")
    long_vec = data['long_vecs'][0,:]
    trans_vec = data['trans_vecs'][0,:]
    reference = args.lref * long_vec + args.tref * trans_vec
    
    # Create uncertainties
    unc_exps = np.linspace(args.umin, args.umax, args.ures)
    
    if args.parallel: # Parallel training (for GPUs)
        # Create parallel functions
        parallel_create = jax.vmap(custom_create_train_state, in_axes=(0, None, None, None, None, None, None, None, None))
        parallel_flatten = jax.vmap(flatten_params, in_axes=(0,))
        parallel_destination = jax.vmap(find_destination, in_axes=(0,))
        # Start from last checkpoint
        skip = find_highest_checkpoint(args.path, args.folder, args.idx)
        nunc = skip
        while nunc < len(unc_exps):
            unc_exp = unc_exps[nunc]
            uncertainty = 10**unc_exp
            # Create keys
            keys = jax.random.split(key, 2*args.N)
            # For saving
            destinations = np.zeros((2 * args.N))
            # Train in bataches of 8
            ntrained = 0
            while ntrained < 2 * args.N:
                if ntrained + 8 < len(keys):
                    batch_keys = keys[ntrained:ntrained + 8]
                    batch_keys = keys[ntrained:ntrained + 8]
                else:
                    batch_keys = keys[ntrained:]
                    batch_keys = keys[ntrained:]
                ntrained += batch_keys.shape[0]
                states = parallel_create(batch_keys, args.net, apply_fn, args.bias, args.lr, args.momentum, args.weight_decay, reference, uncertainty)
                states, losses = batch_train(states, apply_fn, train_ds, args.epochs)
                gc.collect()
                jax.clear_caches()
                states = parallel_flatten(states.params)
                destinations[ntrained-batch_keys.shape[0]:ntrained] = parallel_destination(states)
            path = args.path + args.folder + f"destinations_{args.idx}_checkpoint_{nunc+1}.npz"            
            np.savez(path, destinations=destinations)
            nunc += 1
        
    else: # Serial training (for CPUs)
        assert len(unc_exps) == 1, "Serial training only works for one uncertainty value for now"
        nunc = 0
        while nunc < len(unc_exps):
            unc_exp = unc_exps[nunc]
            uncertainty = 10**unc_exp
            # Create keys
            keys = jax.random.split(key, 2*args.N)
            # Start from last checkpoint
            skip = find_highest_checkpoint(args.path, args.folder, args.idx)
            ntrained = skip
            # For saving
            if ntrained > 0:
                path = args.path + args.folder + f"destinations_{args.idx}_checkpoint_{ntrained}.npz"
                data = np.load(path)
                destinations = data['destinations']
            else:
                destinations = np.zeros((2 * args.N))
            while ntrained < 2 * args.N:
                ntrained += 1
                state = custom_create_train_state(keys[ntrained-1], args.net, apply_fn, args.bias, args.lr, args.momentum, args.weight_decay, reference, uncertainty)
                # Training loop
                for epoch in range(args.epochs):
                    for batch in train_ds:
                        x, y = batch["image"], batch["label"]
                        state, loss = train_step(state, apply_fn, x, y)
                gc.collect()
                jax.clear_caches()
                state = flatten_params(state.params)
                destinations[ntrained-1] = find_destination(state)
                if ntrained % args.checkpoint == 0:
                    path = args.path + args.folder + f"destinations_{args.idx}_checkpoint_{ntrained}.npz"
                    np.savez(path, destinations=destinations)
            path = args.path + args.folder + f"destinations_{args.idx}_checkpoint_{ntrained}.npz"            
            np.savez(path, destinations=destinations)
            nunc += 1