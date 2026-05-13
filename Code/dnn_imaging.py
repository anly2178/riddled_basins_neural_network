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
from dnn_main import load_dataset, compute_accuracy, compute_loss, flatten_params, unflatten_params
from dnn_main import VGG12
from functools import partial
import os 
import gc
import re

def custom_create_train_state(net, apply_fn, bias, learning_rate, momentum, weight_decay, long_vec, trans_vec, coordinates, accumulate_every=None, optimizer="sgd", dataset="mnist"):
    lval, tval = coordinates
    params = lval * long_vec + tval * trans_vec
    params = unflatten_params(params, net=net, bias=bias, dataset=dataset)
    if optimizer == "sgd":
        tx = optax.sgd(learning_rate, momentum=momentum)
        if weight_decay > 0:
            tx = optax.chain(optax.add_decayed_weights(weight_decay), tx)
    elif optimizer == "adamw":
        tx = optax.adamw(learning_rate, weight_decay=weight_decay)
    if accumulate_every is not None:
        tx = optax.MultiSteps(tx, every_k_schedule=accumulate_every)
    return TrainState.create(apply_fn=apply_fn, params=params, tx=tx)

loss_and_grad_fn = jax.value_and_grad(compute_loss)

@partial(jax.jit, static_argnames=["apply_fn", "regularisation", "weight_decay"])
def train_step(state, apply_fn, x, y, regularisation, weight_decay):
    loss, grad = loss_and_grad_fn(state.params, apply_fn, x, y, regularisation, weight_decay)
    state = state.apply_gradients(grads=grad)
    return state, loss

# Batch training function
def batch_train(batched_state, apply_fn, train_ds, epochs, regularisation, weight_decay): 
    """Train a fully connected neural network on MNIST."""
    parallel_train_step = jax.vmap(train_step, in_axes=(0, None, None, None, None, None)) 
    for epoch in range(epochs):
        # for batch in tqdm(train_ds):
        for batch in train_ds:
            x, y = batch["image"], batch["label"]
            batched_state, losses = parallel_train_step(batched_state, apply_fn, x, y, regularisation, weight_decay)
    return batched_state, losses

# Compute accuracy across batched states
def batch_compute_accuracy(batched_state, apply_fn, test_ds):
    """Compute accuracy of a fully connected neural network on MNIST."""
    compute_accuracy_vmap = jax.vmap(compute_accuracy, in_axes=(0, None, None, None))
    accs = compute_accuracy_vmap(batched_state.params, apply_fn, jnp.array(test_ds["image"]), jnp.array(test_ds["label"]))
    return accs
    
def find_highest_checkpoint(path, folder, idx):
    """Find the highest checkpoint number in a directory."""
    files = os.listdir(path+folder)
    checkpoints = []
    for file in files:
        if f"final_states_{idx}_checkpoint_" in file:
            match = re.search(r"checkpoint_(\d+)", file)
            if match:
                checkpoints.append(int(match.group(1)))
    if len(checkpoints) == 0:
        return 0
    else:
        return max(checkpoints)

# Main function
if __name__ == '__main__':
    print(jax.devices())
    parser = argparse.ArgumentParser(description='Riddled basins of real network')
    parser.add_argument('--net', type=str, default='vgg12', help='Networks available: vgg12')
    parser.add_argument('--optimizer', type=str, default='sgd', help='Optimizers available: sgd, adamw')
    parser.add_argument('--activation', type=str, default='tanh', help='Activations available: tanh, relu, gelu')
    parser.add_argument('--dataset', type=str, default='mnist', help='Datasets available: mnist')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--accumulate_every', type=int, default=None, help='Accumulate gradient every ... steps')
    parser.add_argument('--label_noise', type=float, default=0.5, help='Amount of label noise, 0 to 1')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='Weight_decay')
    parser.add_argument('--regularisation', type=str, default='l2', help='Regularisation available: l1, l2')
    parser.add_argument('--bias', type=str2bool, nargs='?', const=False, default=False, help="Whether to use bias parameters")
    parser.add_argument('--path', type=str, help='Path to directory')
    parser.add_argument('--folder', type=str, help='Folder to save results')
    parser.add_argument('--ltfile', type=str, help='File of longitudinal and transverse vectors')
    parser.add_argument('--lmin', type=float, default=0, help='Minimum longitudinal coordinate')
    parser.add_argument('--lmax', type=float, default=40, help='Maximum longitudinal coordinate')
    parser.add_argument('--lres', type=int, default=2, help='Resolution of longitudinal coordinate')
    parser.add_argument('--tmin', type=float, default=0, help='Minimum transverse coordinate')
    parser.add_argument('--tmax', type=float, default=1, help='Maximum transverse coordinate')
    parser.add_argument('--tres', type=int, default=2, help='Resolution of transverse coordinate')
    parser.add_argument('--idx', type=int, default=0, help='Index of job')
    parser.add_argument('--checkpoint', type=int, default=None, help='Save every checkpoint')
    parser.add_argument('--parallel', type=str2bool, nargs='?', const=False, default=False, help="Whether to use parallel training")
    parser.add_argument('--save_at', type=str, default='', help='Save final states at epochs given by string')
    args = parser.parse_args()
    
    assert args.net in ['vgg12',], "Network not available"
    assert args.activation in ['tanh', 'relu', 'gelu'], "Activation not available"
    assert args.dataset in ['mnist', 'cifar10'], "Dataset not available"
    assert args.batch_size > 0, "Batch size must be greater than 0"
    assert args.lr > 0, "Learning rate must be greater than 0"
    assert args.epochs > 0, "Number of epochs must be greater than 0"
    assert args.label_noise >= 0 and args.label_noise <= 1, "Label noise must be between 0 and 1"
    assert args.momentum >= 0 and args.momentum <= 1, "Momentum must be between 0 and 1"
    assert args.weight_decay >= 0, "Weight decay must be greater than or equal to 0"
    assert args.lres > 0, "lres must be greater than 0"
    assert args.tres > 0, "tres must be greater than 0"
    assert args.idx >= 0, "Index must be greater than or equal to 0"
    assert args.path is not None, "Path must be specified"
    assert args.path[-1] == '/', "Path must end with '/'"
    
    parallel_create = jax.vmap(custom_create_train_state, in_axes=(None, None, None, None, None, None, None, None, 0, None, None, None))
    parallel_flatten = jax.vmap(flatten_params, in_axes=(0,))
    
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, args.lres * args.tres)
    
    # Directory to save results 
    if not os.path.exists(args.path + args.folder):
        os.makedirs(args.path + args.folder)
    
    # Load dataset
    if args.accumulate_every is not None:
        eff_batch_size = args.batch_size // args.accumulate_every
    else:
        eff_batch_size = args.batch_size
    train_ds, test_ds = load_dataset(batch_size=eff_batch_size, dataset=args.dataset, label_noise=args.label_noise)
    
    # Get apply function
    if args.activation == 'tanh':
        activation = nn.tanh
    elif args.activation == 'relu':
        activation = nn.relu
    elif args.activation == 'gelu':
        activation = nn.gelu
    if args.net == 'vgg12':
        model = VGG12(bias=args.bias, activation=activation)
    apply_fn = model.apply
    
    # Load grid of initialization, taking first longitudinal and transverse vector as axes
    if args.ltfile is not None:
        data = np.load(args.path + args.ltfile)
    else:
        data = np.load(args.path + "ltvecs.npz")
    long_vec = data['long_vecs'][0,:]
    trans_vec = data['trans_vecs'][0,:]
    lvals = np.linspace(args.lmin, args.lmax, args.lres)
    tvals = np.linspace(args.tmin, args.tmax, args.tres)
    
    # Convert args.save_at to list of integers representing epochs to save at
    if args.save_at != '':
        save_at_epochs = [int(x) for x in args.save_at.split(",")]
        if save_at_epochs[-1] != args.epochs:
            save_at_epochs.append(args.epochs)
    else:        
        save_at_epochs = [args.epochs]
    
    if args.parallel: # Parallel training (for GPUs)
        skip = find_highest_checkpoint(args.path, args.folder, args.idx)
        ll, tt = np.meshgrid(lvals, tvals)
        coordinates = jnp.stack([ll.flatten(), tt.flatten()]).T
        # Train in batches of 8
        ntrained = skip
        while ntrained < coordinates.shape[0]:
            if ntrained + 8 < coordinates.shape[0]:
                batch_coords = coordinates[ntrained:ntrained + 8]
            else:
                batch_coords = coordinates[ntrained:]
            ntrained += batch_coords.shape[0]
            states = parallel_create(args.net, apply_fn, args.bias, args.lr, args.momentum, args.weight_decay, long_vec, trans_vec, batch_coords, args.accumulate_every, args.optimizer, args.dataset)
            all_states = np.zeros((batch_coords.shape[0], len(long_vec), len(save_at_epochs)))
            all_losses = np.zeros((batch_coords.shape[0], len(save_at_epochs)))
            all_accs = np.zeros((batch_coords.shape[0], len(save_at_epochs)))
            epoch = 0
            for save_at_epoch in save_at_epochs:
                states, losses = batch_train(states, apply_fn, train_ds, save_at_epoch - epoch, args.regularisation, args.weight_decay)
                gc.collect()
                jax.clear_caches()
                accs = batch_compute_accuracy(states, apply_fn, test_ds)
                path = args.path + args.folder + f"final_states_{args.idx}_checkpoint_{ntrained}_epoch_{save_at_epoch}.npz"
                params = parallel_flatten(states.params)
                all_states[:, :, save_at_epochs.index(save_at_epoch)] = params
                all_losses[:, save_at_epochs.index(save_at_epoch)] = losses
                all_accs[:, save_at_epochs.index(save_at_epoch)] = accs
                epoch = save_at_epoch
            np.savez(path, final_states=all_states, losses=all_losses, accs=all_accs, epochs=save_at_epochs)
        
    else: # Serial training (for CPUs)
        # Interpret checkpoint as number of networks
        ntrained = 0
        n_save = len(save_at_epochs)
        if args.checkpoint is not None and args.checkpoint < args.lres * args.tres:
            final_states = np.zeros((args.checkpoint, len(long_vec), n_save))
            losses = np.zeros((args.checkpoint, n_save))
            accs = np.zeros((args.checkpoint, n_save))
        else:
            args.checkpoint = len(lvals) * len(tvals)
            final_states = np.zeros((len(lvals) * len(tvals), len(long_vec), n_save))
            losses = np.zeros((len(lvals) * len(tvals), n_save))
            accs = np.zeros((len(lvals) * len(tvals), n_save))
        # Skip past previously saved checkpoints
        skip = find_highest_checkpoint(args.path, args.folder, args.idx)
        ntrained = skip
        for l, lval in enumerate(lvals):
            for t, tval in enumerate(tvals):
                if skip > 0:
                    skip -= 1
                    continue
                state = custom_create_train_state(args.net, apply_fn, args.bias, args.lr, args.momentum, args.weight_decay, 
                                                  long_vec, trans_vec, (lval, tval), accumulate_every=args.accumulate_every)
                for epoch in range(args.epochs):
                    for batch in train_ds:
                        x, y = batch["image"], batch["label"]
                        state, loss = train_step(state, apply_fn, x, y, args.regularisation, args.weight_decay)
                    if (epoch + 1) in save_at_epochs:
                        save_at_idx = save_at_epochs.index(epoch + 1)
                        acc = compute_accuracy(state.params, apply_fn, jnp.array(test_ds["image"]), jnp.array(test_ds["label"]))        
                        if args.checkpoint is None:
                            save_idx = ntrained
                        else:
                            save_idx = ntrained % args.checkpoint
                        final_states[save_idx, :, save_at_idx] = flatten_params(state.params)
                        losses[save_idx, save_at_idx] = loss
                        accs[save_idx, save_at_idx] = acc
                if ntrained % args.checkpoint == 0:
                    path = args.path + args.folder + f"final_states_{args.idx}_checkpoint_{ntrained}.npz"
                    np.savez(path, final_states=final_states, losses=losses, accs=accs, epochs=save_at_epochs)
                    remaining = args.lres * args.tres - ntrained
                    if remaining > args.checkpoint:
                        final_states = np.zeros((args.checkpoint, len(long_vec), n_save))
                        losses = np.zeros((args.checkpoint, n_save))
                        accs = np.zeros((args.checkpoint, n_save))
                    else:
                        final_states = np.zeros((remaining, len(long_vec), n_save))
                        losses = np.zeros((remaining, n_save))
                        accs = np.zeros((remaining, n_save))
                elif ntrained == args.lres * args.tres:
                    path = args.path + args.folder + f"final_states_{args.idx}_checkpoint_{ntrained}.npz"
                    np.savez(path, final_states=final_states, losses=losses, accs=accs, epochs=save_at_epochs)