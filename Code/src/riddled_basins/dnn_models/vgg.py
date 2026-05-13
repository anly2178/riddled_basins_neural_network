import flax.linen as nn
from typing import Callable

class VGG12(nn.Module): 
    # 12-layer VGG network containing convolution blocks followed by dense layers
    bias: bool = False
    act_fn: Callable = nn.tanh
    residuals: list = () # No residual connections
    has_batchnorm: bool = False
    dropout_rate: float = 0.0
    
    @nn.compact
    def __call__(self, x, train=True):
        kernel_init = nn.initializers.he_normal()
        # Block 1: (batch, 32, 32, N) -> (batch, 32, 32, 4)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.Conv(features=4, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 16, 16, 4)
        # Block 2: (batch, 16, 16, 4) -> (batch, 16, 16, 8)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 8, 8, 8)
        # Block 3: (batch, 8, 8, 8) -> (batch, 8, 8, 16)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.Conv(features=16, kernel_size=(3, 3), strides=(1, 1), use_bias=self.bias, kernel_init=kernel_init, padding='SAME')(x)
        x = self.act_fn(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))  # (batch, 4, 4, 16)
        # Dense layers
        x = x.reshape((x.shape[0], -1))  # (batch, 4*4*16) = (batch, 256)
        x = nn.Dense(features=16, use_bias=self.bias, kernel_init=kernel_init)(x)
        x = self.act_fn(x)
        if self.dropout_rate > 0:
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not train)(x)
        x = nn.Dense(features=16, use_bias=self.bias, kernel_init=kernel_init)(x)
        x = self.act_fn(x)    
        if self.dropout_rate > 0:
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not train)(x)
        x = nn.Dense(features=10, use_bias=self.bias, kernel_init=kernel_init)(x)
        return x
