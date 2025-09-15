import os 
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import numpy as np
import jax
import jax.numpy as jnp
from jax.tree_util import tree_flatten, tree_unflatten
import tensorflow_datasets as tfds
import tensorflow as tf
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

# For deterministic operations if using GPU
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=true' 

# Load the dataset
def load_dataset(batch_size, dataset="mnist", label_noise=0):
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
            label = tf.one_hot(label, depth=10)
            return {"image": image, "label": label}
        ds_builder = tfds.builder("mnist")
        ds_builder.download_and_prepare()
        read_config = tfds.ReadConfig(shuffle_seed=0)
        train_ds = ds_builder.as_dataset(split="train", shuffle_files=True, read_config=read_config)
        test_ds = ds_builder.as_dataset(split="test", batch_size=-1)
        # Preprocess train set
        train_ds = train_ds.map(lambda x: preprocess_train(x, label_noise=label_noise))
        # Preprocess test set
        test_ds["image"] = (tf.cast(test_ds["image"], tf.float32) / 255.0 - 0.1307) / 0.3081
        test_ds["image"] = tf.pad(test_ds["image"], [[0, 0], [2, 2], [2, 2], [0, 0]])
        # Batch
        train_ds = train_ds.batch(batch_size)
        # To numpy
        train_ds = tfds.as_numpy(train_ds)
        test_ds = tfds.as_numpy(test_ds)
    return train_ds, test_ds

# Network    
class VGG12(nn.Module): # 12-layer VGG network containing convolution blocks followed by dense layers
    bias: bool = False
    
    @nn.compact
    def __call__(self, x):
        kernel_init = nn.initializers.he_normal()
        # Block 1: (batch, 32, 32, N) -> (batch, 32, 32, 4)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 16, 16, 4)
        # Block 2: (batch, 16, 16, 4) -> (batch, 16, 16, 8)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 8, 8, 8)
        # Block 3: (batch, 8, 8, 8) -> (batch, 8, 8, 16)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = nn.tanh(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 4, 4, 16)
        # Dense layers
        x = x.reshape((x.shape[0], -1))  # (batch, 4*4*16) = (batch, 256)
        x = nn.Dense(features=16, use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.tanh(x)
        x = nn.Dense(features=16, use_bias=self.bias, kernel_init=kernel_init)(x)
        x = nn.tanh(x)
        x = nn.Dense(features=10, use_bias=self.bias, kernel_init=kernel_init)(x)
        return x
    
# Training state
def create_train_state(rng, model, learning_rate, dataset, momentum, weight_decay):
    if dataset == "mnist":
        input = jnp.ones([1, 32, 32, 1])
    params = model.init(rng, input)["params"]
    tx = optax.sgd(learning_rate, momentum=momentum)
    if weight_decay > 0:
        tx = optax.chain(optax.add_decayed_weights(weight_decay), tx)
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)

# Cross-entropy loss function - assume labels are one-hot encoded
def cross_entropy(logits, labels):
    logprobs = jax.nn.log_softmax(logits)
    return -jnp.mean(jnp.sum(labels * logprobs, axis=-1))

@partial(jax.jit, static_argnames=["apply_fn"])
def compute_loss(params, apply_fn, x, y):
    logits = apply_fn({'params': params}, x)
    loss = jnp.mean(cross_entropy(logits, y))
    return loss

# Training step
@partial(jax.jit, static_argnames=["apply_fn", "compute_lyap", "lr"])
def train_step(state, apply_fn, x, y, compute_lyap=False, long_vec=None, trans_vec=None, lr=None):
    def loss_fn(params):
        return compute_loss(params, apply_fn, x, y)
    loss = loss_fn(state.params) # For logging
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
        grads = jax.grad(loss_fn)(state.params)
        return state.apply_gradients(grads=grads), loss

@partial(jax.jit, static_argnames=["apply_fn"])
def compute_accuracy(params, apply_fn, x, y):
    predictions = jnp.argmax(apply_fn({"params": params}, x), axis=-1)
    correct = jnp.sum(predictions == y)
    total = x.shape[0]
    return correct / total

# Flatten parameters into a vector
def flatten_params(params):
    flat_params, _ = tree_flatten(params)
    return jnp.concatenate([p.ravel() for p in flat_params])

# Unflatten parameters into network
def unflatten_params(flat_params, net='vgg12', bias=False):
    # Flatten proxy params for treedef
    if net == 'vgg12':
        model = VGG12(bias=bias)
    else:
        raise ValueError("Network not recognized.")
    input = jnp.ones([1, 32, 32, 1])
    params = model.init(jax.random.PRNGKey(0), input)["params"]
    leaves, treedef = tree_flatten(params)
    # Unflatten
    start = 0
    new_leaves = []
    for leaf in leaves:
        size = leaf.size  # Number of elements in this leaf
        new_leaves.append(flat_params[start:start + size].reshape(leaf.shape))
        start += size
    return tree_unflatten(treedef, new_leaves)

# Train
def train(net="vgg12", dataset="mnist", batch_size=-1, lr=1, epochs=100, initialization=None, 
          init_tag='', save=True, save_final=False, save_folder=None, eval_every=None, 
          label_noise=0, momentum=0, weight_decay=0, bias=False, save_trajectory=False, 
          save_every=None, save_params=False, save_tag='', compute_lyap=False, long_vec=None, trans_vec=None,
          project=False, project_file=None, seed=0): 
    """Train a fully connected neural network on MNIST."""
    # For reproducibility
    tf.random.set_seed(seed)
    np.random.seed(seed)
    # Set up
    key = jax.random.PRNGKey(seed)
    train_ds, test_ds = load_dataset(batch_size=batch_size, dataset=dataset, label_noise=label_noise)
    if batch_size == -1: # Full batch
        train_ds = [train_ds, ]
    if net == 'vgg12':
        model = VGG12(bias=bias)
        
    # If project, then get projection vectors
    if project:
        data = np.load(project_file)
        long_vecs = data['long_vecs']
        trans_vecs = data['trans_vecs']
    
    # Random initialization
    state = create_train_state(key, model, learning_rate=lr, dataset=dataset, momentum=momentum, weight_decay=weight_decay)
    
    # Custom initialization
    if (initialization is not None) and save:
        assert init_tag != '' or save_tag != '', "A tag is enforced to prevent overwriting."
        if jax.tree_util.tree_structure(initialization) == jax.tree_util.tree_structure(state.params):
            # Initialization is already in the correct format
            state = state.replace(params=initialization)
        else:
            # Initialization is a flat vector
            state = state.replace(params=unflatten_params(initialization, net=net, bias=bias))
    
    # Create results directory
    if save:
        if save_folder is None:
            save_folder = "Results/dnn/" + str(net) + "_batch_size_" + str(batch_size) + "_lr_" + str(lr) + "_epochs_" + str(epochs) + "_momentum_" + str(momentum) + "_weight_decay_" + str(weight_decay) + "_bias_" + str(bias) + "_seed_" + str(seed) 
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
            long_vec = unflatten_params(long_vec, net=net, bias=bias)
        if trans_vec is not None:
            trans_lles = np.zeros((epochs*len(train_ds),))
            if jax.tree_util.tree_structure(trans_vec) != jax.tree_util.tree_structure(state.params):
                trans_vec = unflatten_params(trans_vec, net=net, bias=bias)
    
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
                    state, batch_loss, long_lle, long_vec, trans_lle, trans_vec = train_step(state, model.apply, x, y, compute_lyap=compute_lyap, long_vec=long_vec, trans_vec=trans_vec, lr=lr)
                    long_lles[step] = long_lle
                    trans_lles[step] = trans_lle
                else:
                    state, batch_loss, long_lle, long_vec = train_step(state, model.apply, x, y, compute_lyap=compute_lyap, long_vec=long_vec, lr=lr)
                    long_lles[step] = long_lle
            else:
                state, batch_loss = train_step(state, model.apply, x, y, compute_lyap=compute_lyap)
            # Save trajectory
            if save_trajectory:
                if project:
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
            test_accuracy = compute_accuracy(state.params, model.apply, jnp.array(test_ds["image"]), jnp.array(test_ds["label"]))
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
            np.save(save_folder + f"state_{epoch+1}.npy", np.array(flatten_params(state.params)))
            
    # Save
    if save:
        if save_final:
            # Save final state
            np.save(save_folder + "final_state" + save_tag + ".npy", np.array(flatten_params(state.params)))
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

def create_ltvecs(net, bias, layer_type, layer_num, zero_neurons, nl, nt):
    key = jax.random.PRNGKey(0)
    if net == 'vgg12':
        model = VGG12(bias=bias)
    state = create_train_state(key, model, learning_rate=1, dataset='mnist', momentum=0, weight_decay=0)    
    params = unfreeze(state.params)
    # Zero out neurons
    key1 = layer_type + f"_{layer_num}"
    key2 = layer_type + f"_{layer_num+1}"
    for idx in zero_neurons:
        params[key1]['kernel'] = params[key1]['kernel'].at[:, idx].set(0)
        params[key2]['kernel'] = params[key2]['kernel'].at[idx, :].set(0)
    key = jax.random.PRNGKey(123)
    flat_params = flatten_params(params)
    # Create random longitudinal vectors
    assert nl <= flat_params.shape[0] - len(zero_neurons)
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
    assert nt <= len(zero_neurons)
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

def load_wcat(net, layer_type, layer_num):
    key1 = layer_type + f"_{layer_num}"
    key2 = layer_type + f"_{layer_num+1}"
    if layer_type == 'Dense':
        win = net[key1]['kernel'].T
        try: # Check if bias
            win = np.concatenate((win, net[key1]['bias'][:,np.newaxis]), axis=1)
        except KeyError:
            pass
        wout = net[key2]['kernel']
    elif layer_type == 'Conv':
        win = net[key1]['kernel']
        win = np.transpose(win, [3,2,0,1])
        win = win.reshape(win.shape[0],-1)
        try: # Check if bias
            win = np.concatenate((win, net[key1]['bias'][:,np.newaxis]), axis=1)
        except KeyError:
            pass
        wout = net[key2]['kernel']
        wout = np.transpose(wout, [2,3,0,1])
        wout = wout.reshape(wout.shape[0], -1)
    w_cat = np.concatenate((win, wout), axis=1)
    return w_cat

def find_zero_neurons(weights, net='vgg12', threshold=1e-2):
    net = unflatten_params(weights, net='vgg12')
    zero_neurons = []
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                zero_neurons += list(np.linalg.norm(w_cat, axis=1) < threshold)
                layer_num += 1
            except KeyError:
                break
    return np.array(zero_neurons)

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

def process_imaging(path, idxs, lvals, resolution, target_destination):
    """Visualize imaging results."""
    # Loop through all files in the directory to get results
    lres = np.sum(lvals)
    all_results = np.full((lres, resolution, 4), np.nan)
    for idx in idxs:
        # Find all checkpoints
        checkpoints = [f for f in os.listdir(path) if f.startswith(f"final_states_{idx}_checkpoint_")]
        checkpoints = [int(f.split('_')[-1].split('.')[0]) for f in checkpoints]
        checkpoints.sort()
        sub_results = np.full((lvals[idx] * resolution, 4), np.nan)
        for checkpoint_idx, checkpoint in tqdm(enumerate(checkpoints)):
            file = f"final_states_{idx}_checkpoint_{checkpoint}.npz"
            # Load the data from the file
            try:
                data = np.load(path + file)
            except FileNotFoundError:
                continue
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
            # Find destination
            for i in range(final_states.shape[0]):
                weights = final_states[i]
                bool_array = find_zero_neurons(weights, net='vgg12', threshold=1e-2)
                destination = bool_array.dot(1 << np.arange(bool_array.size - 1, -1, -1))
                sub_results[prev_checkpoint+i, 0] = destination
                if destination == target_destination:
                    sub_results[prev_checkpoint+i, 1] = 1
                else:
                    sub_results[prev_checkpoint+i, 1] = 0
            # Add results
            sub_results[prev_checkpoint:checkpoint, 2] = losses.flatten()
            sub_results[prev_checkpoint:checkpoint, 3] = accs.flatten()
        sub_results = sub_results.reshape((resolution,lvals[idx],4))
        sub_results = np.transpose(sub_results, (1,0,2))
        all_results[int(np.sum(lvals[:idx])):int(np.sum(lvals[:idx+1])), :, :] = sub_results
    np.save(path + 'all_results.npy', all_results)
    return all_results

def submit_exponent(path, folder, label_noise, lref, tref, umins, umaxs, uress, N, split_idxs, is_gpu=False):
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
        mem = '12GB'
        walltime = '8:00:00'
    kwargss_all = []
    for split_idx, umin, umax, ures in zip(split_idxs, umins, umaxs, uress):
        # Check if job is complete already
        if os.path.exists(path + folder + f"destinations_{split_idx}_checkpoint_{N*2}.npz"):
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
            "umin": umin,
            "umax": umax,
            "ures": ures,
            "N": N,
            "idx": split_idx,
            "parallel": parallel,
            "checkpoint": 10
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

if __name__ == "__main__":
    ##### Training #####
    train(net="vgg12", save_final=True, dataset="mnist", lr=0.1, batch_size=128, epochs=250, save_every=None, eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005) 
    
    ##### Create longitudinal and transverse vectors #####
    # Due to intrinsic sensitivty, as established in the paper, care has to be taken when specifgying the vanishing neurons.
    # To check the vanishing neurons, see dnn_analysis.ipynb.
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" 
    long_vecs, trans_vecs = create_ltvecs(net="vgg12", bias=False, layer_type='Dense', layer_num=1, zero_neurons=[0,4,5,9,11,15], nl=2, nt=1)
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
    # If a PBS system is available, you can use imaging.sh to submit jobs.

    ##### Aggregating results of imaging #####
    # Large-scale 
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/final_state.npy"
    final_state = np.load(path)
    target = find_zero_neurons(final_state)
    target_destination = target.dot(1 << np.arange(target.size - 1, -1, -1))
    gpu_idxs = [0,1,2,3]
    ngpu_lvals = [32,32,32,32]
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image/"
    resolution = 128
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination)
    
    # Zoom-in
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/final_state.npy"
    final_state = np.load(path)
    target = find_zero_neurons(final_state)
    target_destination = target.dot(1 << np.arange(target.size - 1, -1, -1))
    gpu_idxs = [0,1,2,3]
    ngpu_lvals = [32,32,32,32]
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image_zoom/"
    resolution = 128
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination)

    # Lower learning rate
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/final_state.npy"
    final_state = np.load(path)
    target = find_zero_neurons(final_state)
    target_destination = target.dot(1 << np.arange(target.size - 1, -1, -1))
    gpu_idxs = [0,1,2,3]
    ngpu_lvals = [32,32,32,32]
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/image_lower_lr/"
    resolution = 128
    process_imaging(path, gpu_idxs, ngpu_lvals, resolution, target_destination)
    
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
    # If you have a PBS system, you can use exponent.sh to submit jobs.
    
    # To get CPU results, one could run again with --parallel=False. The code to process results must be changed accordingly. 
    # Alternatively, to avoid changing this, submit jobs through PBS using the following code - first adapt qsub_parser.py and constants.py to your system:
    path = "Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" 
    label_noise = 0.5
    lref = 16.0005
    tref = 0.0355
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
    N = 50
    submit_exponent(path, folder, label_noise, lref, tref, umins, umaxs, uress, N, split_idxs, is_gpu=False)
    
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
            if seed == 0:
                continue
            else:
                train(net="vgg12", save_final=True, dataset="mnist", lr=lr, batch_size=128, epochs=100, save_every=None, eval_every=1, label_noise=0.5, momentum=0.9, weight_decay=0.0005, seed=seed) 
                
    ##### Calculate local Lyapunov exponents by continuing trajectory from final state #####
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