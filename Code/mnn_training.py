import os 
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ["JAX_PLATFORM_NAME"] = "cpu"
import numpy as np
import jax
import jax.numpy as jnp
import importlib
import uuid
from mnn_helper import flat_to_mat, mat_to_flat
import gc

from tqdm import tqdm

import warnings 
warnings.filterwarnings("ignore", message="Some donated buffers were not usable")

jax.config.update("jax_enable_x64", True)    

def fcn(theta, X, nonlinearity):
    """Fully connected network - mean field rescaling"""
    for i, W in enumerate(theta):
        Z = jnp.dot(X, W)/jnp.sqrt(W.shape[0])
        if i < len(theta)-1:
            if nonlinearity == 'tanh':
                X = jax.nn.tanh(Z*jnp.sqrt(2))
            elif nonlinearity == 'relu':
                X = jax.nn.relu(Z)*jnp.sqrt(2)
            elif nonlinearity == 'identity':
                X = Z
            elif nonlinearity == 'gelu':
                X = jax.nn.gelu(Z*jnp.sqrt(2))
            else:
                assert False, f"Invalid nonlinearity {nonlinearity}"
    return Z /jnp.sqrt(W.shape[0])

def init(rng, widths, init_type, init_vector=None):
    """Initialise fully connected network"""
    depth = len(widths) - 1
    rng = jax.random.split(rng, depth)
    theta = []
    for i in range(depth):
        width = widths[i]
        out_width = widths[i+1]
        if init_type == 'origin':
            W = jnp.zeros((width,out_width))
        elif init_type == 'gaussian':
            W = jax.random.normal(rng[i], (width, out_width))
        elif init_type == 'vector':
            assert init_vector is not None, "If init_type is vector, init_vector must be given"
            start_idx = int(np.sum([widths[j] * widths[j+1] for j in range(i)]))
            end_idx = int(np.sum([widths[j] * widths[j+1] for j in range(i+1)]))
            W = init_vector[start_idx:end_idx].reshape((width,out_width))
        else:
            assert False, f"Invalid default_init {init_type}"
        theta.append(W)
    return theta

def loss(theta, X, Y, nonlinearity):
    """Mean squared error loss"""
    Z = fcn(theta, X, nonlinearity)
    return jnp.mean((Z - Y)**2)

def hparams_f(hparams, theta):
    """Convert hyperparameters into a learning rate for each layer in the network"""
    lr = []
    for i, t in enumerate(theta):
        lr.append(hparams[i%len(hparams)])
    return lr

def thetas_f(hparams, theta, config):
    """Convert hyperparameters into new theta values"""
    new_theta = []
    if len(config.mnmx) == 2:
        parallel_pos = hparams
        for i, t in enumerate(theta):
            start_idx = int(np.sum([config.widths[j] * config.widths[j+1] for j in range(i)]))
            end_idx = int(np.sum([config.widths[j] * config.widths[j+1] for j in range(i+1)]))
            t += (parallel_pos * config.parallel_vec[start_idx:end_idx]).reshape(t.shape)
            new_theta += [t]
    elif len(config.mnmx) == 4:
        parallel_pos = hparams[0]; transverse_pos = hparams[1]
        for i, t in enumerate(theta):
            start_idx = int(np.sum([config.widths[j] * config.widths[j+1] for j in range(i)]))
            end_idx = int(np.sum([config.widths[j] * config.widths[j+1] for j in range(i+1)]))
            t += (parallel_pos * config.parallel_vec[start_idx:end_idx] + transverse_pos * config.transverse_vec[start_idx:end_idx]).reshape(t.shape)
            new_theta += [t]
    return new_theta

def train_step(rng, theta, hparams, X, Y, iteration, config):
    """Single training step"""
    assert config.experiment in ['trajectory', 'convergence']
    if config.phase_space == 'hyperparameter':
        learning_rates = hparams_f(hparams, config)
    elif config.phase_space == 'parameter':
        learning_rates = config.learning_rates
        if iteration == 0 and config.continue_from is None:
            theta = thetas_f(hparams, theta, config) 
    else:
        assert False, f'Invalid phase space {config.phase_space}'
    if config.minibatch_size is None:
        _loss, _grad = jax.value_and_grad(loss)(theta, X, Y, config.nonlinearity)
    else:
        # idx = jax.random.randint(rng, (config.minibatch_size,), 0, X.shape[0]) # With replacement
        idx = jax.random.choice(rng, X.shape[0], replace=False, shape=(config.minibatch_size,)) # Without replacement
        _X = X[idx]
        _Y = Y[idx]
        # evaluate loss on full batch for smooth visualization
        _loss = loss(theta, X, Y, config.nonlinearity)
        _grad = jax.grad(loss)(theta, _X, _Y, config.nonlinearity)
    if isinstance(learning_rates, (int, float)):
        return jax.tree_util.tree_map(lambda t, g: t - learning_rates*g, theta, _grad), _loss
    else:
        step = flat_to_mat(jnp.sum(jnp.diag(learning_rates * config.basis @ mat_to_flat(_grad)) @ config.basis, axis=0), config.widths) 
        return jax.tree_util.tree_map(lambda t, s: t - s, theta, step), _loss

def train_trajectory(theta, hparams, X, Y, config, outer_batch_size=float('inf')): 
    """Training for trajectory experiment"""
    # Compile dynamically to enable use of loops
    train_step_vmap = jax.jit(
        jax.vmap(train_step, in_axes=(None, 0, 0, None, None, None, None), out_axes=(0,0)),
        donate_argnums=(0,1), static_argnums=(5,6))
    
    rng = jax.random.PRNGKey(42)
    rng = jax.random.split(rng, config.opt_steps)
    
    filename, file_extension = os.path.splitext(config.save_file)
    
    bs = hparams.shape[0]
    if bs > outer_batch_size: # Split up to reduce memory usage
        losses1, trajectory1 = train_trajectory(theta, hparams[:bs//2], X, Y, config)
        losses2, trajectory2 = train_trajectory(theta, hparams[bs//2:], X, Y, config)
        losses, trajectory, _, _, _, _ = concat(losses=[losses1, losses2], trajectory=[trajectory1, trajectory2])
        return losses, trajectory
    _theta = jax.tree_util.tree_map(lambda u: jnp.tile(u, (bs,) + (1,)*len(u.shape)), theta)
    # Pre-allocate memory
    if config.iter_checkpoint < config.opt_steps:
        nsteps = config.iter_checkpoint
    else:
        nsteps = config.opt_steps
    if len(config.mnmx) == 2:
        shape = (config.default_resolution,)
    elif len(config.mnmx) == 4:
        shape = (config.default_resolution, config.default_resolution,)
    losses = np.zeros((nsteps,) + shape)
    ndim = 0
    for i in range(len(_theta)):
        ndim += _theta[i].shape[-1] * _theta[i].shape[-2]
    trajectory = np.zeros((nsteps,) + shape + (ndim,))
    idx = 0
    for i, _rng in tqdm(enumerate(rng)):
        _theta, _loss = train_step_vmap(_rng, _theta, hparams, X, Y, i, config)
        # Storing results
        if len(config.mnmx) == 2:
            losses[idx] = np.array(_loss)
            trajectory[idx] = np.array(jnp.concatenate([_theta[i].reshape(config.default_resolution,-1) for i in range(len(_theta))], axis=1))
        elif len(config.mnmx) == 4:
            losses[idx] = np.array(_loss.reshape(config.default_resolution,config.default_resolution))
            trajectory[idx] = np.array(jnp.concatenate([_theta[i].reshape(config.default_resolution,config.default_resolution,-1) for i in range(len(_theta))], axis=-1))
        idx += 1
        # Checkpoint/saving results
        if ((i+1) % config.iter_checkpoint == 0) or (i == config.opt_steps - 1):
            # Save
            with open(filename + str(f'_iters_{ int(i+1 - config.iter_checkpoint + 1) }_to_{ int(i+1) }') + file_extension, 'wb') as f:
                np.savez(f, losses=losses, trajectory=trajectory)
            del trajectory
            del losses
            gc.collect()
            jax.clear_caches()
            # Pre-allocate memory again based on steps to next checkpoint
            if config.opt_steps - i - 1 < config.iter_checkpoint:
                nsteps = config.opt_steps - i - 1
            else:
                nsteps = config.iter_checkpoint
            if len(config.mnmx) == 2:
                shape = (config.default_resolution,)
            elif len(config.mnmx) == 4:
                shape = (config.default_resolution, config.default_resolution,)
            losses = np.zeros((nsteps,) + shape)
            ndim = 0
            for j in range(len(_theta)):
                ndim += _theta[j].shape[-1] * _theta[j].shape[-2]
            trajectory = np.zeros((nsteps,) + shape + (ndim,))
            idx = 0
    return 

def train_convergence(theta, hparams, X, Y, config, outer_batch_size=float('inf')):
    """Training for convergence experiment"""
    train_step_vmap = jax.jit(
        jax.vmap(train_step, in_axes=(None, 0, 0, None, None, None, None), out_axes=(0,0)),
        donate_argnums=(0,1), static_argnums=(5,6))
    
    rng = jax.random.PRNGKey(42)
    rng = jax.random.split(rng, config.opt_steps)
    
    filename, file_extension = os.path.splitext(config.save_file)
    
    bs = hparams.shape[0]
    if bs > outer_batch_size: # Split up to reduce memory usage
        _loss1, final1 = train_convergence(theta, hparams[:bs//2], X, Y, config)
        _loss2, final2 = train_convergence(theta, hparams[bs//2:], X, Y, config)
        losses, _, _, _, _, final = concat(losses=[_loss1,_loss2], final=[final1, final2])
        return losses, final
    
    # Starting points
    if config.continue_from is None:
        _theta = jax.tree_util.tree_map(lambda u: jnp.tile(u, (bs,) + (1,)*len(u.shape)), theta)
    else:
        # Load from checkpoint
        final = np.load(config.continue_from)["final"]
        _theta = []
        col = 0
        for i in range(len(config.widths) - 1):
            ncol = int(config.widths[i]*config.widths[i+1])
            _theta.append( jnp.array(final[:,:,col:col+ncol].reshape(bs, config.widths[i], config.widths[i+1])) )
            col += ncol
        
    # Preallocate memory for saving
    ndim = 0
    for i in range(len(theta)):
        ndim += theta[i].shape[-1] * theta[i].shape[-2]
    final = np.zeros((config.default_resolution,config.default_resolution,ndim))
    
    # Training
    for iter, _rng in enumerate(rng):
        if iter == len(rng) - 1 or iter == config.iter_checkpoint - 1:
            _theta, losses = train_step_vmap(_rng, _theta, hparams, X, Y, iter, config)
        else:
            _theta, _ = train_step_vmap(_rng, _theta, hparams, X, Y, iter, config)
        if iter == config.iter_checkpoint - 1:
            break
            
    print("Saving results...")
    # Save
    col = 0
    for i in range(len(_theta)):
        ncol = int(config.widths[i]*config.widths[i+1])
        final[:,:,col:col+ncol] = np.array(_theta[i].reshape(config.default_resolution,config.default_resolution, ncol))
        col += ncol
    losses = np.array(losses).reshape(config.default_resolution,config.default_resolution)
    remaining = len(rng) - 1 - iter
    if remaining > 0:
        file = filename + f'_{remaining}' + file_extension
    else:
        file = filename + file_extension
    with open(file, 'wb') as f:
        np.savez(f, losses=losses, final=final)
    if remaining > 0:
        print(f"Warning: Did not complete all optimization steps. {remaining} steps remaining. To continue, set config.continue_from = '{file}' and config.opt_steps = {remaining} and re-run.")
        # # Update config for hacky restart (uncomment to use)
        # config.opt_steps = remaining
        # config.continue_from = file
        # restart(config)
    return 

def train(theta, hparams, X, Y, config, outer_batch_size=float('inf')):
    if config.experiment == 'trajectory': # Saves entire trajectory
        train_trajectory(theta, hparams, X, Y, config, outer_batch_size)
    elif config.experiment == 'convergence': # Saves final state
        train_convergence(theta, hparams, X, Y, config, outer_batch_size)
    else:
        assert False, f"Invalid experiment {config.experiment}"

def concat(losses=None, trajectory=None, distances=None, hess=None, lyapunov_exponents=None, final=None):
    """Concatenate results of training."""
    if losses is not None:
        losses1, losses2 = losses
        losses = [jnp.concatenate((losses1[i], losses2[i]), axis=0) for i in range(len(losses1))]
    if trajectory is not None:
        trajectory1, trajectory2 = trajectory
        trajectory = [[jnp.concatenate((trajectory1[i][j], trajectory2[i][j]), axis=0) for j in range(len(trajectory1[0]))]  for i in range(len(trajectory1))]
    if distances is not None:
        distances = jnp.concatenate(distances, axis=0)
    if hess is not None:
        hess = jnp.concatenate(hess, axis=0)
    if lyapunov_exponents is not None:
        lyapunov_exponents = jnp.concatenate(lyapunov_exponents, axis=0)
    if final is not None:
        final1, final2 = final 
        final = [jnp.concatenate((final1[i], final2[i]), axis=0) for i in range(len(final1))]
    return losses, trajectory, distances, hess, lyapunov_exponents, final

def experiment(config):
    """Train many neural networks across phase space for range specified by mnmx"""
    rng = jax.random.PRNGKey(0)
    rng, srng = jax.random.split(rng)
    # Initialise network
    theta = init(srng, config.widths, config.default_init, config.init_vector)
    n_params = jnp.sum(jnp.array(jax.tree_util.tree_map(lambda u: u.size, theta)))
    rng, srng = jax.random.split(rng)
    if config.dataset_file is None:
        assert config.dataset_param_multiple is not None, "To generate new dataset, dataset_param_multiple must be given."
        if config.dataset_param_multiple == 'single_datapoint':
            batch_size = 1
        else:
            batch_size = int(n_params*config.dataset_param_multiple/config.widths[-1])
        print("Creating new dataset...")
        X = jax.random.normal(srng, (batch_size, config.widths[0]))
        rng, srng = jax.random.split(rng)
        Y = jax.random.normal(srng, (batch_size, config.widths[-1]))
        if not os.path.isdir("saved_datasets"):
            os.mkdir("saved_datasets")
        np.savez(f"saved_datasets/in_{int(config.widths[0])}_out_{int(config.widths[-1])}_num_{int(n_params)}_{uuid.uuid4().hex}.npz", X=X, Y=Y)
    else:
        assert isinstance(config.dataset_file, str), "If load dataset, dataset_file must be path to file"
        print("Loading dataset...")
        data = np.load(config.dataset_file)
        X = data["X"]
        Y = data["Y"]
    if len(config.mnmx) == 2:
        mn1, mx1 = config.mnmx
        if config.scale=='log':
            hp = jnp.logspace(mn1, mx1, config.default_resolution)
        elif config.scale=='linear':
            hp = jnp.linspace(mn1, mx1, config.default_resolution)
        else:
            assert False, f"Invalid scale {config.scale} for lyapunov experiment"
    elif len(config.mnmx) == 4:
        mn1, mx1, mn2, mx2 = config.mnmx
        if config.scale=='log':
            gg1 = jnp.logspace(mn1, mx1, config.default_resolution)
            gg2 = jnp.logspace(mn2, mx2, config.default_resolution)
        elif config.scale=='linear':
            gg1 = jnp.linspace(mn1, mx1, config.default_resolution)
            gg2 = jnp.linspace(mn2, mx2, config.default_resolution)
        else:
            assert False, f"Invalid scale {config.scale} for lyapunov experiment"
        hp0, hp1 = jnp.meshgrid(gg2, gg1)
        hp = jnp.stack([hp0.ravel(), hp1.ravel()], axis=-1)
    else:
        assert False, f"Invalid mnmx {config.mnmx}"
    return train(theta, hp, X, Y, config)

def conduct_experiment(saved_config=None):
    """Wrapper function for experiment."""
    this_dir, _ = os.path.split(os.path.abspath(__file__))
    global config
    if saved_config is not None: 
        relative_path = os.path.relpath(saved_config,start=this_dir)
        config = importlib.import_module(relative_path.replace('.py','').replace('/','.'))
    else:
        import config as config
    return experiment(config)

def hessian(loss_func):
    """Calculate Hessian matrix."""
    return jax.jit(jax.jacfwd(jax.jacrev(loss_func)), static_argnums=(3,))

def hess_to_mat(hess, widths):
    """Convert result of hessian function to a matrix."""
    hess_mat = []
    for r in range(len(hess)):
        row = []
        for c in range(len(hess[0])):
            r_params = int(widths[r] * widths[r+1])
            c_params = int(widths[c] * widths[c+1])
            row.append( hess[r][c].reshape(r_params, c_params) )
        row = jnp.concatenate(row, axis=1)
        hess_mat.append( row )
    return jnp.concatenate(hess_mat, axis=0)

# def restart(config):
#     """Hacky method to restart the job with the same config."""
#     # Save config file for restarts
#     import inspect
#     import pprint
#     from datetime import datetime
    
#     print("Restarting...")
    
#     config_vars = {
#         k: v for k, v in vars(config).items()
#         if not k.startswith("__") and not inspect.ismodule(v) and not inspect.isfunction(v)
#     }
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     config_copy_path = f'Code/saved_configs/default_config_copy_{timestamp}.py'
#     with open(config_copy_path, "w+") as f:
#         f.write("import numpy as np\n\n")
#         for k, v in config_vars.items():
#             if isinstance(v, np.ndarray):
#                 f.write(f"{k} = np.array({pprint.pformat(v.tolist())})\n")
#             else:
#                 f.write(f"{k} = {pprint.pformat(v)}\n")    
#     kwargss_all = []
#     kwargss_all.append({
#         'config': config_copy_path,
#         })
    
#     PBS_SCRIPT = f"""<<'END'
# #!/bin/bash
# #PBS -N restart
# #PBS -V
# #PBS -m abe
# #PBS -o /headnode1/anly2178/riddled_basins_v2/PBSout/ -e /headnode1/anly2178/riddled_basins_v2/PBSout/
# #PBS -l select=1:ncpus=1:mem=12gb
# #PBS -l walltime=00:20:00
# cd /headnode1/anly2178/riddled_basins_v2  
# source /usr/physics/python/Anaconda3-2022.10/etc/profile.d/conda.sh
# conda activate rb_env  
# python Code/restart.py --config={config_copy_path}
# END"""  
#     print(PBS_SCRIPT)
#     os.system(f'qsub {PBS_SCRIPT}')
#     print("Restart complete. Ending current job...")