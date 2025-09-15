import numpy as np
import jax.numpy as jnp
import argparse

def flat_to_mat(theta, widths):
    """Convert flattened weight vector to weight matrices."""
    return [ theta[int(np.sum([widths[j] * widths[j+1] for j in range(i)])):int(np.sum([widths[j] * widths[j+1] for j in range(i+1)]))].reshape(widths[i], widths[i+1]) for i in range(len(widths)-1) ]
    
def mat_to_flat(theta):
    """Convert weight matrices to flattened weight vector."""
    return jnp.concatenate([theta[i].flatten() for i in range(len(theta))])