import os

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np

import jax
import flax.linen as nn

from riddled_basins.dnn_utils.training import load_dataset, train_classifier
from riddled_basins.dnn_utils.plotting import PlotterModule
from riddled_basins.dnn_models.bert import BertClassifier
from riddled_basins.dnn_utils.experimenter import ExperimentManager

from transformers import FlaxBertForSequenceClassification
#-------------------------Hyperparameters-------------------------#
results_path = "Results2/dnn/bert/"
model_name = 'bert-base-uncased'
train_loader, test_loader = load_dataset(batch_size=8, dataset="imdb_reviews", label_noise=0, augment=False, train_size=None, test_size=None, model_name_or_path=model_name) 
_, fspace_loader = load_dataset(batch_size=10, dataset="imdb_reviews", label_noise=0, augment=False, train_size=None, test_size=1000, model_name_or_path=model_name) 
model = FlaxBertForSequenceClassification.from_pretrained(model_name, num_labels=2) # Pre-initialized model to avoid re-downloading and re-initializing for each run
base_args = {"model": model,
             "model_hparams": {"dropout_rate": 0.1},
            "model_class": BertClassifier,
            "optimizer_name": "adamw",
            "optimizer_hparams": {"lr": 5e-5,
                                "weight_decay": 0.01},
            "logger_hparams": {"log_interval": 1,
                                "log_path": os.path.abspath(results_path + "logs/")
                                },
            "checkpointer_hparams": {"checkpoint_interval": 9999999999,
                                    "steps": [],
                                    "checkpoint_path": os.path.abspath(results_path + "checkpoints/"),
                                    },
            "exmp_imgs": jax.device_put(next(iter(train_loader))[0]),
            "label_smoothing": 0,
            "regularisation": 'l2',
            "interval_unit": "step"}

args_train = {**base_args,
            "train_loader": train_loader,
            "test_loader": test_loader,
            "num_epochs": 3}

args_plot = {**base_args,
            "label_smoothing": 0,
            "epoch": 3,
            "plot_path": os.path.abspath(results_path + "plots/")}

args_exp = {**base_args,
            "epoch": 3,
            "exp_path": os.path.abspath(results_path + "experiments/"),
            "symmetry": "permutation",
            "threshold": 0.1,
            "absolute_threshold": False,
            "normalize": True,
            "ngpus": 1,
            "ncpus": 1,
            "num_parallel": 1}

uncertainty_args = {**base_args, 
                    "uncertainty_folder": "uncertainty/",
                    "epsilons": np.logspace(-14,-5,10),
                    "N": 50, # Number of network pairs for each uncertainty
                    "train_loader": train_loader, 
                    "test_loader": test_loader, 
                    "num_epochs": 1,
}

fspace_args = {"fspace_folder": "fspace/",
               "uncertainty_folder": "uncertainty/",
               "epsilons": np.logspace(-14,-5,10),
               "N": 50, 
               "test_loader": fspace_loader,
               "test_size": 1000,
               "num_classes": 2,
               "steps": [3125,]} 
               
sweep_args = {**base_args,
              "sweep_folder": "lr_sweep/",
              "lrs": np.logspace(-7,-1,19),
              "train_loader": train_loader,
              "test_loader": test_loader,
              "num_epochs": 1,
              "num_trials": 5}

#-------------------------Training-------------------------#
resnet_trainer, resnet_results = train_classifier(**args_train) # Train from scratch

#-------------------------Experiments-------------------------#
# For the experiments below, save additionally at specific steps
args_exp["checkpointer_hparams"]["steps"] = [3125,]
experimenter = ExperimentManager(**args_exp)

#-------------------------Uncertainty exponent-------------------------#
experimenter.calculate_uncertainty(**uncertainty_args)

#-------------------------Function space-------------------------#
experimenter.calculate_fspace_uncertainty(**fspace_args)

#-------------------------Uncertainty exponent - outside riddling-------------------------#
args_exp["optimizer_hparams"]["lr"] = 1e-7
experimenter = ExperimentManager(**args_exp)
uncertainty_args["optimizer_hparams"]["lr"] = 1e-7
uncertainty_args["uncertainty_folder"] = "uncertainty_NR/"
experimenter.calculate_uncertainty(**uncertainty_args)

#-------------------------Function space - outside riddling-------------------------#
fspace_args["epsilons"] = np.logspace(-14,-5,10)
fspace_args["fspace_folder"] = "fspace_NR/"
fspace_args["uncertainty_folder"] = "uncertainty_NR/"
experimenter.calculate_fspace_uncertainty(**fspace_args)

#-------------------------LR sweep-------------------------#
experimenter.lr_sweep(**sweep_args)

# #-------------------------Plot-------------------------#
plotter = PlotterModule(**args_plot)
plotter.plot_learning_curves()
plotter.plot_fspace_uncertainty(path=os.path.join(args_exp["exp_path"], f"fspace/"),
                                epsilons=fspace_args["epsilons"], 
                                epochs=args_exp["checkpointer_hparams"]["steps"])
plotter.plot_fspace_uncertainty(path=os.path.join(args_exp["exp_path"], f"fspace_NR/"),
                                epsilons=fspace_args["epsilons"], 
                                epochs=args_exp["checkpointer_hparams"]["steps"],
                                tag='_NR')
plotter.plot_lr_sweep(path=os.path.join(args_exp["exp_path"], f"lr_sweep/"),
                      lrs = sweep_args["lrs"],
                      num_trials = sweep_args["num_trials"])
