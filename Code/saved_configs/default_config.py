import numpy as np

np.random.seed(0)

##### Network parameters #####
net = 'fcn' 
widths = [1,2,1] # Widths of each layer
minibatch_size = None # None = fullbatch
nonlinearity = 'tanh' 
default_init = 'origin' # 'origin', 'gaussian' or 'vector', network initialisation
init_vector = None # None or array
continue_from = None # File from which to continue training

##### Experiment parameters #####
experiment = 'trajectory' #'trajectory' or 'convergence'
phase_space = 'parameter' # 'parameter' or 'hyperparameter'
mnmx = [-1,1,-1,1] # Range of phase space grid [ymin,ymax,xmin,xmax] (or [xmin,xmax] if lyapunov)
opt_steps = 1000 # Number of optimisation steps; after about 160 steps, diverging (e.g., inf, NaN) weights arise. Recommend < 150 steps OR implement normalisation
default_resolution = 64 # Default resolution for grid of starting points in phase space
e1 = np.array([1,1,0,0]) / np.sqrt(2) # Parallel
e2 = np.array([0,0,1,1]) / np.sqrt(2) # Parallel
e3 = np.array([1,-1,0,0]) / np.sqrt(2) # Transverse
e4 = np.array([0,0,1,-1]) / np.sqrt(2) # Transverse
basis = np.array([e1,e2,e3,e4]) # Each row is a basis vector
learning_rates = 1 # Learning rates according to basis vectors; if single number, then same value for all directions. 
scale = 'linear' # Scale of grid, 'linear' or 'log'
dataset_file = "Code/saved_datasets/mnn_dataset.npz" # File for dataset
iter_checkpoint = opt_steps # Save every iter_checkpoint iterations
save_file = f"Results/mnn/default.npz"

parallel_vec = e1
transverse_vec = e3
