import os
import numpy as np 
import mnn_training as mnnt
import importlib
import os
from mnn_helper import flat_to_mat, mat_to_flat
import jax 
import jax.numpy as jnp
from tqdm import tqdm
from mutils import njoin
from constants import RT, CLUSTER
from qsub_parser import job_setup, qsub

##### Load default config for convenience #####
config_path = 'Code/saved_configs/default_config.py'
this_dir, _ = os.path.split(os.path.abspath(__file__))
global config
relative_path = os.path.relpath(config_path,start=this_dir)
config = importlib.import_module(relative_path.replace('.py','').replace('/','.'))

def create_random_dataset(N, n, save_path):
    np.random.seed(0)
    X = np.random.randn(N, n)
    Y = np.random.randn(N, n)
    np.savez(save_path, X=X, Y=Y)
    
def random_vecs(widths):
    """Create random orthogonal vectors."""
    parallel_vec = np.random.randn( int(np.sum([widths[i]*widths[i+1] for i in range(len(widths)-1)])) )
    parallel_vec /= np.linalg.norm(parallel_vec)
    while True:
        transverse_vec = np.random.randn( int(np.sum([widths[i]*widths[i+1] for i in range(len(widths)-1)])) )
        transverse_vec -= np.dot(transverse_vec, parallel_vec) * parallel_vec
        if np.linalg.norm(transverse_vec) > 0:
            transverse_vec /= np.linalg.norm(transverse_vec)
            return parallel_vec, transverse_vec
    
def run_convergence():
    np.random.seed(0)
    widths = [1,2,1]
    config.widths = widths
    parallel_vec, transverse_vec = random_vecs(widths)
    config.parallel_vec = parallel_vec # x direction
    config.transverse_vec = transverse_vec # y direction
    learning_rates = [1,1.5,2]
    if not os.path.exists("Results/mnn/invariant_subspace/"):
        os.makedirs("Results/mnn/invariant_subspace/")
    for lr in learning_rates:
        config.learning_rates = lr
        config.save_file = f"Results/mnn/invariant_subspace/mnn_invariant_subspace_lr_{lr}.npz"
        mnnt.experiment(config) 
        
def characterize_attractor(lr, T, calculate_lyapunov=True, calculate_eos=False):
    np.random.seed(0)
    # Attractor in P+
    e1 = np.array([1,1,0,0]) / np.sqrt(2) # Parallel
    e2 = np.array([0,0,1,1]) / np.sqrt(2) # Parallel
    e3 = np.array([1,-1,0,0]) / np.sqrt(2) # Transverse
    e4 = np.array([0,0,1,-1]) / np.sqrt(2) # Transverse
    # Longitudinal basis
    E_par = np.column_stack([e1,e2])
    # Transverse basis
    E_perp = np.column_stack([e3,e4])
    # Load data
    data = np.load("Code/saved_datasets/mnn_dataset.npz")
    X = data["X"]; Y = data["Y"]
    def loss_fn(params):
        return mnnt.loss(params, X, Y, 'tanh')
    grad_fn = jax.jit(jax.grad(loss_fn))
    hess_fn = jax.jit(jax.hessian(loss_fn))
    # Model
    widths = [1,2,1]
    dim = 4
    # Start in invariant subspace
    theta = np.random.rand() * e1 + np.random.rand() * e2
    _theta = flat_to_mat(theta, widths)
    # Simulate and save trajectory
    trajectory = [theta]
    for i in range(T):
        # Compute Hessian
        _grad = grad_fn(_theta)
        _theta = jax.tree_util.tree_map(lambda t, g: t - lr * g, _theta, _grad)
        trajectory.append(mat_to_flat(_theta))
    trajectory = np.stack(trajectory, axis=-1)
    if not os.path.exists("Results/mnn/attractor/"):
        os.makedirs("Results/mnn/attractor/")
    np.save(f"Results/mnn/attractor/mnn_attractor_lr_{lr}.npy", trajectory)
    if calculate_lyapunov or calculate_eos:
        # Get Lyapunov exponents at each step
        x = np.tensordot(trajectory, e1, axes=[0,0])
        y = np.tensordot(trajectory, e2, axes=[0,0])
        # Calculate Lyapunov exponents
        Q_par = np.eye(2)
        Q_perp = np.eye(2)
        local_lyapunov_exponents = np.zeros((4,len(x)))
        leading_eigenvalues = np.zeros(len(x))
        for i in tqdm(range(len(x))):
            theta = x[i] * e1 + y[i] * e2
            hess = mnnt.hess_to_mat(hess_fn(flat_to_mat(theta, widths)), widths)
            if calculate_eos:
                leading_eigenvalues[i] = np.max(np.linalg.eigvals( hess ))
            if calculate_lyapunov:
                stability_matrix = np.eye(dim) - lr * hess # Constant learning rate
                # Project onto blocks
                J_par = E_par.T @ stability_matrix @ E_par
                J_perp = E_perp.T @ stability_matrix @ E_perp
                # Independent QR iterations
                Q_par, R_par = np.linalg.qr(J_par @ Q_par)
                Q_perp, R_perp = np.linalg.qr(J_perp @ Q_perp)
                # Exponents
                local_lyapunov_exponents[:2, i] = np.log(np.abs(np.diag(R_par)))
                local_lyapunov_exponents[2:, i] = np.log(np.abs(np.diag(R_perp)))
        if not os.path.exists("Results/mnn/attractor/"):
            os.makedirs("Results/mnn/attractor/")
        if calculate_lyapunov:
            np.save(f"Results/mnn/attractor/lle_lr_{lr}.npy", local_lyapunov_exponents)
        if calculate_eos:
            np.save(f"Results/mnn/attractor/eos_lr_{lr}.npy", leading_eigenvalues)
    
def run_imaging(lr, mnmx, save_path, save_file, T=1000, resolution=1024):
    np.random.seed(0)
    # Path for saving
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    # Create random parallel and trasverse vectors
    e1 = np.array([1,1,0,0]) / np.sqrt(2)
    e2 = np.array([0,0,1,1]) / np.sqrt(2)
    e3 = np.array([1,-1,0,0]) / np.sqrt(2) 
    e4 = np.array([0,0,1,-1]) / np.sqrt(2) 
    parallel_vec = np.random.randn() * e1 + np.random.randn() * e2
    parallel_vec /= np.linalg.norm(parallel_vec)
    transverse_vec = np.random.randn() * e3 + np.random.randn() * e4
    transverse_vec /= np.linalg.norm(transverse_vec)
    np.savez(save_path + "basis_vectors.npz", parallel_vec=parallel_vec, transverse_vec=transverse_vec)
    # Set config parameters
    config.parallel_vec = parallel_vec
    config.transverse_vec = transverse_vec
    config.learning_rates = lr 
    config.experiment = 'convergence'
    config.dataset_file = 'Code/saved_datasets/mnn_dataset.npz'
    config.default_resolution = resolution
    config.mnmx = mnmx 
    config.opt_steps = T
    config.save_file = save_path + save_file
    # Run experiment
    mnnt.experiment(config)
    
def calculate_uncertainty_exponent(lr=2.7):
    np.random.seed(0)
    # Basis vectors
    e1 = np.array([1,1,0,0]) / np.sqrt(2)
    e2 = np.array([0,0,1,1]) / np.sqrt(2)
    e3 = np.array([1,-1,0,0]) / np.sqrt(2) 
    e4 = np.array([0,0,1,-1]) / np.sqrt(2) 
    basis = np.array([e1,e2,e3,e4])
    # Reference point at a fixed distance 
    d_p = 4 # Distance from P+
    d_m = 4 # Distance from P-
    N = 10000 # Number of ICs for each epsilon
    T = 1000 # Number of iterations
    # Load data
    data = np.load("Code/saved_datasets/mnn_dataset.npz")
    X = data["X"]; Y = data["Y"]
    # Experiment parameters
    conv_threshold = 3
    epsilon = np.logspace(-16,-2,29)
    # Config
    widths = [1,2,1]
    config.learning_rates = lr
    # Generate all ICs and perturbed ICs
    angles = np.random.rand(2,len(epsilon),N) * 2 * np.pi
    a = d_m * np.cos(angles[0,:,:]); b = d_m * np.sin(angles[0,:,:])
    c = d_p * np.cos(angles[1,:,:]); d = d_p * np.sin(angles[1,:,:])
    theta1 = np.tensordot(np.stack([a,b,c,d], axis=-1), basis, axes=[-1,0]) # epsilon x N x 4
    perturbations = np.random.rand(len(epsilon),N,4) * 2 * epsilon[:,np.newaxis,np.newaxis] - epsilon[:,np.newaxis,np.newaxis]
    theta2 = theta1 + perturbations # epsilon x N x 4
    all_theta = np.concatenate([theta1.reshape(-1,4), theta2.reshape(-1,4)], axis=0) # 2*epsilon*N x 4
    _all_theta = jax.tree_util.tree_map(lambda u: jnp.tile(u, (all_theta.shape[0],) + (1,)*len(u.shape)), flat_to_mat(all_theta[0,:], widths))
    _all_theta[0] = all_theta[:,:2].reshape(all_theta.shape[0],1,2)
    _all_theta[1] = all_theta[:,2:].reshape(all_theta.shape[0],2,1)
    # Simulation
    train_step_vmap = jax.jit(
        jax.vmap(mnnt.train_step, in_axes=(None, 0, None, None, None, None, None), out_axes=(0,0)),
        donate_argnums=(0,1), static_argnums=(5,6))
    rng = jax.random.PRNGKey(42)
    rng = jax.random.split(rng, T)
    for _, _rng in tqdm(enumerate(rng)):
        _all_theta, _ = train_step_vmap(_rng, _all_theta, None, X, Y, 999, config)
    all_theta = np.concatenate( [ _all_theta[i].reshape(-1, int(config.widths[i]*config.widths[i+1])) for i in range(len(_all_theta)) ], axis=1)
    pos_dist = np.linalg.norm((all_theta[:,::2] - all_theta[:,1::2]), axis=-1)
    neg_dist = np.linalg.norm((all_theta[:,::2] + all_theta[:,1::2]), axis=-1)
    cond1 = (pos_dist < conv_threshold) # Close to y = +x invariant subspace 
    cond2 = (neg_dist < conv_threshold) # Close to y = -x invariant subspace 
    cond3 = (pos_dist <= neg_dist) # Closer than or equal to y=+x as y=-x
    cond4 = (pos_dist > neg_dist) # Closer y=-x as y=+x
    basins = np.where(cond1 & cond3, 1, 0) + np.where(cond2 & cond4, -1, 0)
    if not os.path.exists("Results/mnn/uncertainty_exponent/"):
        os.makedirs("Results/mnn/uncertainty_exponent/")
    np.save("Results/mnn/uncertainty_exponent/uncertainty_exponent.npy", basins)
    
def calculate_uncertainty_exponent_schematic(lr=2.5):
    np.random.seed(0)
    # Basis vectors
    e1 = np.array([1,1,0,0]) / np.sqrt(2)
    e2 = np.array([0,0,1,1]) / np.sqrt(2)
    e3 = np.array([1,-1,0,0]) / np.sqrt(2) 
    e4 = np.array([0,0,1,-1]) / np.sqrt(2) 
    parallel_vec = np.random.randn() * e1 + np.random.randn() * e2
    parallel_vec /= np.linalg.norm(parallel_vec)
    transverse_vec = np.random.randn() * e3 + np.random.randn() * e4
    transverse_vec /= np.linalg.norm(transverse_vec)
    # Reference point at white cross
    reference = 0.539 * parallel_vec + 1.819 * transverse_vec
    N = 10000 # Number of ICs for each epsilon
    T = 1000 # Number of iterations
    # Load data
    data = np.load("Code/saved_datasets/mnn_dataset.npz")
    X = data["X"]; Y = data["Y"]
    # Experiment parameters
    conv_threshold = 3
    epsilon = np.logspace(-16,-2,29)
    # Config
    widths = [1,2,1]
    config.learning_rates = lr
    # Stack reference vector 
    reference = np.tile(reference, (len(epsilon), N, 1)) # epsilon x N x 4
    # Generate all ICs and perturbed ICs
    perturbations1 = np.random.rand(len(epsilon),N,4) * epsilon[:,np.newaxis,np.newaxis] - epsilon[:,np.newaxis,np.newaxis] / 2
    perturbations2 = np.random.rand(len(epsilon),N,4) * epsilon[:,np.newaxis,np.newaxis] - epsilon[:,np.newaxis,np.newaxis] / 2
    theta1 = reference + perturbations1 # epsilon x N x 4
    theta2 = reference + perturbations2 # epsilon x N x 4
    all_theta = np.concatenate([theta1.reshape(-1,4), theta2.reshape(-1,4)], axis=0) # 2*epsilon*N x 4
    _all_theta = jax.tree_util.tree_map(lambda u: jnp.tile(u, (all_theta.shape[0],) + (1,)*len(u.shape)), flat_to_mat(all_theta[0,:], widths))
    _all_theta[0] = all_theta[:,:2].reshape(all_theta.shape[0],1,2)
    _all_theta[1] = all_theta[:,2:].reshape(all_theta.shape[0],2,1)
    # Simulation
    train_step_vmap = jax.jit(
        jax.vmap(mnnt.train_step, in_axes=(None, 0, None, None, None, None, None), out_axes=(0,0)),
        donate_argnums=(0,1), static_argnums=(5,6))
    rng = jax.random.PRNGKey(42)
    rng = jax.random.split(rng, T)
    for _, _rng in tqdm(enumerate(rng)):
        _all_theta, _ = train_step_vmap(_rng, _all_theta, None, X, Y, 999, config)
    all_theta = np.concatenate( [ _all_theta[i].reshape(-1, int(config.widths[i]*config.widths[i+1])) for i in range(len(_all_theta)) ], axis=1)
    pos_dist = np.linalg.norm((all_theta[:,::2] - all_theta[:,1::2]), axis=-1)
    neg_dist = np.linalg.norm((all_theta[:,::2] + all_theta[:,1::2]), axis=-1)
    cond1 = (pos_dist < conv_threshold) # Close to y = +x invariant subspace 
    cond2 = (neg_dist < conv_threshold) # Close to y = -x invariant subspace 
    cond3 = (pos_dist <= neg_dist) # Closer than or equal to y=+x as y=-x
    cond4 = (pos_dist > neg_dist) # Closer y=-x as y=+x
    basins = np.where(cond1 & cond3, 1, 0) + np.where(cond2 & cond4, -1, 0)
    if not os.path.exists("Results/mnn/uncertainty_exponent/"):
        os.makedirs("Results/mnn/uncertainty_exponent/")
    np.save("Results/mnn/uncertainty_exponent/uncertainty_exponent_schematic.npy", basins)
    
def run_imaging_hyperparameter_space(mnmx, scale='log'):
    np.random.seed(0)
    # Basis vectors
    e1 = np.array([1,1,0,0]) / np.sqrt(2)
    e2 = np.array([0,0,1,1]) / np.sqrt(2)
    e3 = np.array([1,-1,0,0]) / np.sqrt(2) 
    e4 = np.array([0,0,1,-1]) / np.sqrt(2) 
    basis = np.array([e1,e2,e3,e4])
    # Create random parallel and transverse vectors
    parallel_vec = np.random.randn() * e1 + np.random.randn() * e2
    parallel_vec /= np.linalg.norm(parallel_vec)
    transverse_vec = np.random.randn() * e3 + np.random.randn() * e4
    transverse_vec /= np.linalg.norm(transverse_vec)
    # Config
    T = 1000
    widths = [1,2,1]
    resolution = 1024
    # Set up 
    data = np.load("Code/saved_datasets/mnn_dataset.npz")
    X = data["X"]; Y = data["Y"]
    # Chosen initialization
    theta = 0.539 * parallel_vec + 1.819 * transverse_vec
    theta = flat_to_mat(theta, widths)
    if not os.path.exists("Results/mnn/basins/"):
        os.makedirs("Results/mnn/basins/")
    # Logarithmic grid of learning rates
    if scale == 'log':
        lr1 = np.logspace(np.log10(mnmx[0]),np.log10(mnmx[1]),resolution)
        lr2 = np.logspace(np.log10(mnmx[2]),np.log10(mnmx[3]),resolution)
    elif scale == 'linear':
        lr1 = np.linspace(mnmx[0], mnmx[1], resolution)
        lr2 = np.linspace(mnmx[2], mnmx[3], resolution)
    hp0, hp1 = jnp.meshgrid(lr1, lr2)
    hp = [hp0.ravel(), hp1.ravel()]
    bs = len(lr1) * len(lr2)
    all_theta = jax.tree_util.tree_map(lambda u: jnp.tile(u, (bs,) + (1,)*len(u.shape)), theta)
    # Simulate
    def train_step(theta, learning_rates, X, Y):
        _grad = jax.grad(mnnt.loss)(theta, X, Y, 'tanh')
        return jax.tree_util.tree_map(lambda t, g, lr: t - lr*g, theta, _grad, learning_rates)
    train_step_vmap = jax.jit(jax.vmap(train_step, in_axes=(0, 0, None, None)))
    for _ in tqdm(range(T)):
        all_theta = train_step_vmap(all_theta, hp, X, Y)
    # Reshape results
    all_theta = np.concatenate( [ all_theta[i].reshape(-1, int(widths[i]*widths[i+1])) for i in range(len(theta)) ], axis=1)
    all_theta = all_theta.reshape(resolution,resolution,-1)
    # Destination 
    conv_threshold = 3
    dist_pos = np.linalg.norm(all_theta[:,:,::2] - all_theta[:,:,1::2], axis=-1) # Distance from P+
    dist_neg = np.linalg.norm(all_theta[:,:,::2] + all_theta[:,:,1::2], axis=-1) # Distance from P-
    smallest_dist = np.where(dist_pos < dist_neg, dist_pos, dist_neg) # Minimum of distances
    pos_neg = np.where(dist_pos < dist_neg, 1, -1) # Whether pos or neg
    destination = np.where(smallest_dist < conv_threshold, pos_neg, 0)
    # Save results
    if not os.path.exists("Results/mnn/hyperparameter/"):
        os.makedirs("Results/mnn/hyperparameter/")
    np.save(f"Results/mnn/hyperparameter/hyperparameter_{mnmx}_{resolution}.npy", destination)
    
def submit_eos(path, lrs, T):
    mem = '4GB'
    walltime = '24:00:00'
    kwargss_all = []
    for lr in lrs:    
        kwargss_all.append({
            'path': path,
            'lr': lr,
            'T': T
            })
    print(f'Total jobs: {len(kwargss_all)} \n')
    script_name = "Code/mnn_eos.py"
    select = 1; ncpus = 1
    email = 'anly2178@uni.sydney.edu.au'
    job_path = njoin(RT, 'PBSout')
    nstack = 1  
    commands, script_names, pbs_array_trues, kwargs_qsubs =\
            job_setup(script_name, kwargss_all,
                    ncpus=ncpus,
                    ngpus=0,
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
    #######################################################################
    #                 MINIMAL NEURAL NETWORK - total time = 2 hrs
    #######################################################################

    ##### Create random dataset; save for reproducibility #####
    create_random_dataset(8,1, 'Code/saved_datasets/mnn_dataset.npz')

    ##### Show convergence to invariant subspace - 10 min #####
    run_convergence()

    #### Lyapunov exponents of the chaotic attractor - 1 min #####
    characterize_attractor(2.7, int(1e5), calculate_lyapunov=True)

    ##### Riddled basins - 5 min each #####
    #-----True riddling-----
    run_imaging(2.7, [0,5,0,4], "Results/mnn/basins/", "riddled_lr_2.7.npz", T=1000, resolution=1024)    
    #-----Zoom in ("uninteresting" region)-----
    run_imaging(2.7, [0.2,0.5,1.5,1.8], "Results/mnn/basins/", "riddled_lr_2.7_zoom1.npz", T=1000, resolution=1024)
    #-----Zoom in ("interesting" region)-----
    run_imaging(2.7, [1,3,1,3], "Results/mnn/basins/", "riddled_lr_2.7_zoom2.npz", T=1000, resolution=1024)
    #-----Zoom in (further zoom)-----
    run_imaging(2.7, [1.3,1.5,1.9,2.1], "Results/mnn/basins/", "riddled_lr_2.7_zoom3.npz", T=1000, resolution=1024)
    
    ##### Uncertainty exponent - 1 min #####
    calculate_uncertainty_exponent(lr=2.7)
    
    ##### Robustness - 5 min each #####
    #-----No riddling-----
    run_imaging(0.1, [0,15,0,8], "Results/mnn/robustness/", "no_riddling_lr_0.1.npz", T=1000, resolution=1024)
    #-----Pseudoriddling-----
    run_imaging(1, [0,15,0,8], "Results/mnn/robustness/", "pseudoriddling_lr_1.npz", T=1000, resolution=1024)
    #-----Riddling of chaotic transients-----
    run_imaging(3, [0,5,0,4], "Results/mnn/robustness/", "riddledlike_lr_3.npz", T=1000, resolution=1024)
    
    #### Hyperparameter space - 2 min each #####
    run_imaging_hyperparameter_space([0,8,0,8], 'linear') # Big picture
    run_imaging_hyperparameter_space([1.5,3.5,1.5,3.5], 'linear') # Boundary
    run_imaging_hyperparameter_space([2.8,3,2.8,3], 'linear') # Boundary 
    run_imaging_hyperparameter_space([2.89,2.91,2.89,2.91], 'linear') # Boundary 
    
    ##### Periodic attractor at lr = 1 - 2 min #####
    characterize_attractor(1, int(1e5), calculate_lyapunov=False)
    
    #### Corresponding basin in parameter space - 5 min each #####
    run_imaging(2.9, [0.539-1e-4,0.539+1e-4,1.819-1e-4,1.819+1e-4], "Results/mnn/hyperparameter/", "lr_2.9.npz", T=1000, resolution=1024)
    run_imaging(2.9, [0.539-1e-5,0.539+1e-5,1.819-1e-5,1.819+1e-5], "Results/mnn/hyperparameter/", "lr_2.9.npz", T=1000, resolution=1024)
    
    ##### Useful schematic from pseudoriddling case - 5 min each #####
    #-----Riddledlike-----
    run_imaging(2.5, [0,10,0,6], "Results/mnn/basins/", "riddled_lr_2.5.npz", T=1000, resolution=1024)
    #-----Zoom in ("uninteresting" region)-----
    run_imaging(2.5, [0,0.5,1.5,2], "Results/mnn/basins/", "riddled_lr_2.5_zoom1.npz", T=1000, resolution=1024)
    #-----Zoom in ("interesting" region)-----
    run_imaging(2.5, [1,2.8,0.3,2.7], "Results/mnn/basins/", "riddled_lr_2.5_zoom2.npz", T=1000, resolution=1024)
    #-----Zoom in (further zoom)-----
    run_imaging(2.5, [1.8,2,0.5,0.7], "Results/mnn/basins/", "riddled_lr_2.5_zoom3.npz", T=1000, resolution=1024)
    #-----Further magnifications around a point-----
    centre = [0.539, 1.819]
    radius = 10**np.arange(-2,-7,-1, dtype=float)    
    for i,r in enumerate(radius):
        mnmx = [centre[1]-r,centre[1]+r,centre[0]-r,centre[0]+r]
        run_imaging(2.5, mnmx, "Results/mnn/basins/", f"riddled_lr_2.5_zoom{int(i+4)}.npz", T=1000, resolution=1024)
    
    ##### Uncertainty exponent for schematic - 1 min #####
    calculate_uncertainty_exponent_schematic(lr=2.5)
    
    ##### EoS and chaos phase diagram #####
    # Submit batch job
    path = "Results/mnn/eos/"
    lrs = np.arange(0.1, 3.1, 0.1)
    T = int(1e5)
    submit_eos(path, lrs, T)