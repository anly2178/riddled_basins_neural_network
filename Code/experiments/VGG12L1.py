import os

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    
import numpy as np

import jax
import flax.linen as nn

from riddled_basins.dnn_utils.training import load_dataset, train_classifier
from riddled_basins.dnn_utils.plotting import PlotterModule
from riddled_basins.dnn_models.vgg import VGG12
from riddled_basins.dnn_utils.experimenter import ExperimentManager


#-------------------------Hyperparameters-------------------------#
results_path = "Results2/dnn/vgg12l1/"
train_loader, test_loader = load_dataset(batch_size=128, dataset="mnist", label_noise=0.5, augment=False, train_size=None, test_size=None) 

base_args = {"model_class": VGG12,
          "model_hparams": {"act_fn": nn.tanh,
                            "dropout_rate": 0.0,
                            "bias": False},
          "optimizer_name": "SGD",
          "optimizer_hparams": {"lr": 0.1,
                              "momentum": 0.9,
                              "weight_decay": 5e-4},
          "logger_hparams": {"log_interval": 1,
                            "log_path": os.path.abspath(results_path + "logs/")
                            },
          "checkpointer_hparams": {"checkpoint_interval": 50,
                                   "steps": [],
                                    "checkpoint_path": os.path.abspath(results_path + "checkpoints/"),
                                },
          "exmp_imgs": jax.device_put(next(iter(train_loader))[0]),
          "label_smoothing": 0,
          "regularisation": 'l1'}

args_train = {**base_args,
            "train_loader": train_loader,
            "test_loader": test_loader,
            "num_epochs": 250}

args_plot = {**base_args,
            "label_smoothing": 0,
            "epoch": 250,
            "plot_path": os.path.abspath(results_path + "plots/")}

args_exp = {**base_args,
            "epoch": 250,
            "exp_path": os.path.abspath(results_path + "experiments/"),
            "symmetry": "sign",
            "threshold": 0.01,
            "absolute_threshold": True,
            "normalize": True,
            "ngpus": 1,
            "ncpus": 1,
            "num_parallel": 1}

image_args = {**base_args,
            "train_loader": train_loader, 
            "test_loader": test_loader, 
            "num_epochs": 30,
            "center": 'network', # Center image around final network state
}

uncertainty_args = {**base_args, 
                    "uncertainty_folder": "uncertainty/",
                    "epsilons": np.logspace(-14,-5,10),
                    "N": 250, # Number of network pairs for each uncertainty
                    "train_loader": train_loader, 
                    "test_loader": test_loader, 
                    "num_epochs": 30,
}

basin_plot_args = {"include_level": 0, # Equivalent to 1 with agreement_threshold=1.0
                   "include_nonlearners": False,
                   "nonlearner_threshold": 0.4} # Consider non-learners as those with accuracy below this threshold

_, fspace_loader = load_dataset(batch_size=100, dataset="mnist", label_noise=0.5, augment=False, train_size=None, test_size=1000) 
fspace_args = {"fspace_folder": "fspace/",
               "uncertainty_folder": "uncertainty/",
               "epsilons": np.logspace(-14,-5,10),
               "N": 250, 
               "test_loader": fspace_loader,
               "test_size": 1000,
               "num_classes": 10,
               "steps": [20, 25, 26, 27, 28, 29, 30]} 

sweep_args = {**base_args,
              "sweep_folder": "lr_sweep/",
              "lrs": np.logspace(-3,0,10),
              "train_loader": train_loader,
              "test_loader": test_loader,
              "num_epochs": 250,
              "num_trials": 5}               

#-------------------------Training-------------------------#
resnet_trainer, resnet_results = train_classifier(**args_train) # Train from scratch

#-------------------------Experiments-------------------------#
# For the experiments below, save additionally at specific steps
args_exp["checkpointer_hparams"]["steps"] = [20, 25, 26, 27, 28, 29, 30]

#-------------------------Image basin of attraction-------------------------#
# We must use low resolution due to computation time - it's not much of an "image".
# However, through successive zooming in, we can get an idea of whether there is riddling.
# This is ultimately cheaper than a high resolution image.
experimenter = ExperimentManager(**args_exp)
num_zooms = 4; factor = 100; start_scale=1; resolution=5
for z in range(num_zooms): 
    # Split into smaller batches
    image_args["image_folder"] = f"image_{z}/"
    scale = start_scale / (factor ** z)
    image_args["lvals"] = np.linspace(-scale,scale,resolution)
    image_args["tvals"] = np.linspace(-scale,scale,resolution)
    experimenter.image_basin(**image_args)

#-------------------------Uncertainty exponent-------------------------#
experimenter.calculate_uncertainty(**uncertainty_args)

#-------------------------Function space-------------------------#
experimenter.calculate_fspace_uncertainty(**fspace_args)

#-------------------------Image basin of attraction - outside riddling-------------------------#
args_exp["optimizer_hparams"]["lr"] = 0.001
experimenter = ExperimentManager(**args_exp)
image_args["optimizer_hparams"]["lr"] = 0.001
num_zooms = 4; factor = 100; start_scale=1; resolution=5
for z in range(num_zooms): 
    image_args["image_folder"] = f"image_{z}_NR/"
    scale = start_scale / (factor ** z)
    image_args["lvals"] = np.linspace(-scale,scale,resolution)
    image_args["tvals"] = np.linspace(-scale,scale,resolution)
    experimenter.image_basin(**image_args)

#-------------------------Uncertainty exponent - outside riddling-------------------------#
args_exp["optimizer_hparams"]["lr"] = 0.001
uncertainty_args["optimizer_hparams"]["lr"] = 0.001
uncertainty_args["uncertainty_folder"] = "uncertainty_NR/"
experimenter.calculate_uncertainty(**uncertainty_args)

#-------------------------Function space - outside riddling-------------------------#
fspace_args["fspace_folder"] = "fspace_NR/"
fspace_args["uncertainty_folder"] = "uncertainty_NR/"
experimenter.calculate_fspace_uncertainty(**fspace_args)

#-------------------------LR sweep-------------------------#
experimenter.lr_sweep(**sweep_args)

#-------------------------Uncertainty exponent - peak performance-------------------------#
# Note: we find no riddling at peak performance
args_exp["optimizer_hparams"]["lr"] = 0.01
uncertainty_args["optimizer_hparams"]["lr"] = 0.01
uncertainty_args["uncertainty_folder"] = "uncertainty_peak/"
experimenter.calculate_uncertainty(**uncertainty_args)

#-------------------------Function space - peak performance-------------------------#
# Note: we find no riddling at peak performance
fspace_args["fspace_folder"] = "fspace_peak/"
fspace_args["uncertainty_folder"] = "uncertainty_peak/"
experimenter.calculate_fspace_uncertainty(**fspace_args)

#-------------------------Plot-------------------------#
plotter = PlotterModule(**args_plot)
plotter.plot_learning_curves()
plotter.plot_similarity(normalize=False, threshold=0.001)
plotter.plot_similarity(normalize=True, threshold=0.1, absolute_threshold=False)
plotter.plot_norms()
num_zooms = 4; factor = 100; start_scale=1; resolution=5
for z in range(num_zooms):
    scale = start_scale / (factor ** z)
    lvals = np.linspace(-scale,scale,resolution)
    tvals = np.linspace(-scale,scale,resolution)
    plotter.plot_basin(**basin_plot_args,
        path=os.path.join(args_exp["exp_path"], f"image_{z}/"),
        save_name=f'basin_{z}_{args_exp["threshold"]}',
        lvals=lvals, 
        tvals=tvals,
        symmetry=args_exp["symmetry"],
        epochs=args_exp["checkpointer_hparams"]["steps"],
        threshold=args_exp["threshold"],
        absolute_threshold=args_exp["absolute_threshold"],
        normalize=args_exp["normalize"]
    )
plotter.plot_uncertainty(path=os.path.join(args_exp["exp_path"], f"uncertainty/"),
                         save_name="uncertainty",
                         epsilons=uncertainty_args["epsilons"],
                         N=uncertainty_args["N"],
                         symmetry=args_exp["symmetry"],
                         epochs=args_exp["checkpointer_hparams"]["steps"],
                         threshold=args_exp["threshold"],
                         absolute_threshold=args_exp["absolute_threshold"],
                         normalize=args_exp["normalize"],
                         include_level=0,
                         include_nonlearners=False,
                         nonlearner_threshold=0.4,
                         load=False, # Load if results already saved
                         range_idxs=None) 
plotter.plot_fspace_uncertainty(path=os.path.join(args_exp["exp_path"], f"fspace/"),
                                epsilons=fspace_args["epsilons"], 
                                epochs=args_exp["checkpointer_hparams"]["steps"])
plotter.plot_uncertainty(path=os.path.join(args_exp["exp_path"], f"uncertainty_NR/"),
                         save_name="uncertainty_NR",
                         epsilons=uncertainty_args["epsilons"],
                         N=uncertainty_args["N"],
                         symmetry=args_exp["symmetry"],
                         epochs=args_exp["checkpointer_hparams"]["steps"],
                         threshold=args_exp["threshold"],
                         absolute_threshold=args_exp["absolute_threshold"],
                         normalize=args_exp["normalize"],
                         include_level=0,
                         include_nonlearners=False,
                         nonlearner_threshold=0.4,
                         load=True, # Load if results already saved
                         range_idxs=None) 
plotter.plot_fspace_uncertainty(path=os.path.join(args_exp["exp_path"], "fspace_NR/"),
                                epsilons=fspace_args["epsilons"], 
                                epochs=args_exp["checkpointer_hparams"]["steps"],
                                tag="_NR")
plotter.plot_lr_sweep(path=os.path.join(args_exp["exp_path"], f"lr_sweep/"),
                      lrs = sweep_args["lrs"],
                      num_trials = sweep_args["num_trials"])
plotter.plot_uncertainty(path=os.path.join(args_exp["exp_path"], f"uncertainty_peak/"),
                         save_name="uncertainty_peak",
                         epsilons=uncertainty_args["epsilons"],
                         N=uncertainty_args["N"],
                         symmetry=args_exp["symmetry"],
                         epochs=args_exp["checkpointer_hparams"]["steps"],
                         threshold=args_exp["threshold"],
                         absolute_threshold=args_exp["absolute_threshold"],
                         normalize=args_exp["normalize"],
                         include_level=0,
                         include_nonlearners=False,
                         nonlearner_threshold=0.4,
                         load=True, # Load if results already saved
                         range_idxs=None) 
plotter.plot_fspace_uncertainty(path=os.path.join(args_exp["exp_path"], "fspace_peak/"),
                                epsilons=fspace_args["epsilons"], 
                                epochs=args_exp["checkpointer_hparams"]["steps"])
