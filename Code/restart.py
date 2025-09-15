import os 
import argparse
import importlib
import mnn_training as mnnt

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Restart experiment')
    parser.add_argument('--config', type=str, help='Config path', default='Code/saved_configs/default_config.py')
    args = parser.parse_args()
    # Load config
    config_path = args.config
    this_dir, _ = os.path.split(os.path.abspath(__file__))
    global config
    relative_path = os.path.relpath(config_path,start=this_dir)
    config = importlib.import_module(relative_path.replace('.py','').replace('/','.'))
    # Run experiment
    mnnt.experiment(config)