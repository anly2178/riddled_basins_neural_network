import jax.numpy as jnp
import flax.linen as nn
    
class ResNetDAWNBench(nn.Module):
    # Implementation of a ResNet9 in the DAWNBench competition.
    # See https://github.com/JonathanRayner/ResNet9?tab=readme-ov-file
    act_fn : callable = nn.relu  # Activation function
    residuals : list = (('Conv_1', 'Conv_3'), ('Conv_5', 'Conv_7'))  # List of tuples specifying which layers are residually connected
    has_batchnorm : bool = True  # Whether model contains batch normalization layers (if so, only + permutation symmetry present)
        
    @nn.compact
    def __call__(self, x, train=True):
        kernel_init = nn.initializers.he_uniform()
        # Conv blocks
        x = nn.Conv(features=64, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = self.act_fn(x) 
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        if self.act_fn == nn.relu: # Max pool commutes with activation function if activation is monotonic increasing
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2)) # (batch, 16, 16, 128)
            x = self.act_fn(x) 
        else:
            x = self.act_fn(x) 
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2)) # (batch, 16, 16, 128)
        # Residual block
        residual = x
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = self.act_fn(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = self.act_fn(x)
        x = x + residual
        # Conv blocks
        x = nn.Conv(features=256, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = self.act_fn(x) # (batch, 32, 32, 64)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 8, 8, 256)
        x = nn.Conv(features=512, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        if self.act_fn == nn.relu: # Max pool commutes with activation function if activation is monotonic increasing
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 4, 4, 512)
            x = self.act_fn(x) 
        else:
            x = self.act_fn(x) 
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 4, 4, 512)
        # Residual block
        residual = x
        x = nn.Conv(features=512, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = self.act_fn(x)
        x = nn.Conv(features=512, kernel_size=(3, 3), strides=(1, 1), padding='SAME', use_bias=False, kernel_init=kernel_init)(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = self.act_fn(x)
        x = x + residual # (batch, 4, 4, 512)
        # Dense layer
        x = jnp.max(x, axis=(1, 2)) # (batch, 512)
        x = nn.Dense(features=10, use_bias=False, kernel_init=kernel_init)(x)        
        return x * 0.125