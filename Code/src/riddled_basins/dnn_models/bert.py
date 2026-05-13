import flax.linen as nn

# Only holds attributes; rely on FlaxBertForSequenceClassification for the actual architecture and forward pass implementation
class BertClassifier():
    act_fn : callable = nn.gelu  # Activation function
    has_batchnorm : bool = False  # Whether model contains batch normalization layers (if so, only + permutation symmetry present)
    is_hf : bool = True # Whether a huggingface model