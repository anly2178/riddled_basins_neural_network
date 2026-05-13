import os 

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ["JAX_PLATFORM_NAME"] = "cpu"

import argparse
import pickle
from riddled_basins.dnn_utils.experimenter import ExperimentManager
from riddled_basins.dnn_utils.training import load_dataset

import flax.linen as nn

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Imaging basin on HPC')
    parser.add_argument('--config_path', type=str, help='Path to the configuration file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config_path, 'rb') as f:
        all_args = pickle.load(f)
    
    # Reconstruct data loaders
    batch_size = all_args['batch_size']
    dataset = all_args['dataset']
    label_noise = all_args['label_noise']
    augment = all_args['augment']
    train_size = all_args['train_size']
    test_size = all_args['test_size']
    train_loader, test_loader = load_dataset(batch_size=batch_size, dataset=dataset, label_noise=label_noise, augment=augment, train_size=train_size, test_size=test_size)
    
    # Replace act_fn string with actual function in image_args
    act_fn_name = all_args['image_args']['model_hparams']['act_fn']
    if hasattr(nn, act_fn_name):
        act_fn = getattr(nn, act_fn_name)
        all_args['image_args']['model_hparams']['act_fn'] = act_fn
        all_args['args_exp']['model_hparams']['act_fn'] = act_fn
    else:
        raise ValueError(f"Activation function {act_fn_name} not found in flax.linen.")
    
    # Get other arguments
    args_exp = all_args['args_exp']
    image_args = all_args['image_args']
    job_idx = all_args['job_idx']
    
    # Add train loader and test loader to image_args
    image_args['train_loader'] = train_loader
    image_args['test_loader'] = test_loader
    
    # Create experimenter and run imaging
    experimenter = ExperimentManager(**args_exp)
    experimenter.image_basin(**image_args) 