import os
import numpy as np 
import mnn_training as mnnt
import os
from mnn_helper import flat_to_mat, mat_to_flat
import jax 
from tqdm import tqdm
import argparse

def characterize_attractor(lr, T, path, calculate_lyapunov=True, calculate_eos=False):
    np.random.seed(0)
    e1 = np.array([1,1,0,0]) / np.sqrt(2) # Parallel
    e2 = np.array([0,0,1,1]) / np.sqrt(2) # Parallel
    e3 = np.array([1,-1,0,0]) / np.sqrt(2) # Transverse
    e4 = np.array([0,0,1,-1]) / np.sqrt(2) # Transverse
    basis = np.array([e1,e2,e3,e4])
    # Load data
    print(os.getcwd())
    data = np.load("Code/saved_datasets/mnn_dataset.npz")
    X = data["X"]; Y = data["Y"]
    # Model
    widths = [1,2,1]
    dim = 4
    # Start in invariant subspace
    theta = np.random.rand() * e1 + np.random.rand() * e2
    _theta = flat_to_mat(theta, widths)
    if os.path.exists(os.path.join(path, f"mnn_attractor_lr_{lr}.npy")):
        trajectory = np.load(os.path.join(path, f"mnn_attractor_lr_{lr}.npy"))
    else:
        # Simulate and save trajectory
        trajectory = [theta]
        for i in range(T):
            # Compute Hessian
            _grad = jax.grad(mnnt.loss)(_theta, X, Y, 'tanh')
            _theta = jax.tree_util.tree_map(lambda t, g, lr: t - lr*g, _theta, _grad, [lr,lr])
            trajectory.append( mat_to_flat(_theta) )
        trajectory = np.stack(trajectory, axis=-1)
        if not os.path.exists(path):
            os.makedirs(path)
        np.save(os.path.join(path, f"mnn_attractor_lr_{lr}.npy"), trajectory)
    if calculate_lyapunov or calculate_eos:
        # Get Lyapunov exponents at each step
        x = np.tensordot(trajectory, e1, axes=[0,0])
        y = np.tensordot(trajectory, e2, axes=[0,0])
        # Calculate Lyapunov exponents
        Q = basis.T
        local_lyapunov_exponents = np.zeros((4,len(x)))
        leading_eigenvalues = np.zeros(len(x))
        for i in tqdm(range(len(x))):
            theta = x[i] * e1 + y[i] * e2
            hess = mnnt.hess_to_mat(mnnt.hessian(mnnt.loss)(flat_to_mat(theta, widths), X, Y, 'tanh'), widths)
            if calculate_eos:
                leading_eigenvalues[i] = np.max(np.linalg.eigvals( hess ))
            if calculate_lyapunov:
                # stability_matrix = np.eye(dim) - basis.T @ (learning_rates.reshape(4,1) * (basis @ hess)) # Layer-wise learning rates
                stability_matrix = np.eye(dim) - lr * hess # Constant learning rate
                Q, R = np.linalg.qr(stability_matrix @ Q)
                local_lyapunov_exponents[:, i] = np.log(np.abs(np.diag(R)))
        if not os.path.exists(path):
            os.makedirs(path)
        if calculate_lyapunov:
            np.save(os.path.join(path, f"mnn_attractor_lle_lr_{lr}.npy"), local_lyapunov_exponents)
        if calculate_eos:
            np.save(os.path.join(path, f"mnn_attractor_eos_lr_{lr}.npy"), leading_eigenvalues)

            
            
if __name__ == "__main__":
    print(jax.devices())
    parser = argparse.ArgumentParser(description='Calculate the uncertainty exponent.')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate for the MNN')
    parser.add_argument('--T', type=int, default=100000, help='Number of iterations to simulate')
    parser.add_argument('--path', type=str, help='Path to save results')
    args = parser.parse_args()
    
    characterize_attractor(args.lr, args.T, args.path, calculate_lyapunov=True, calculate_eos=True)