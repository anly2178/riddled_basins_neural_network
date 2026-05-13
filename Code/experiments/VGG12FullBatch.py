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
results_path = "Results2/dnn/vgg12fullbatch/"
accumulate_every = 100 
train_loader, test_loader = load_dataset(batch_size=60000//accumulate_every, dataset="mnist", label_noise=0.5, augment=False, train_size=None, test_size=None)

base_args = {"model_class": VGG12,
          "model_hparams": {"act_fn": nn.tanh,
                            "dropout_rate": 0.0,
                            "bias": False},
          "optimizer_name": "SGD",
          "optimizer_hparams": {"lr": 0.1,
                              "momentum": 0.9,
                              "weight_decay": 0.01,
                              "accumulate_every": accumulate_every},
          "logger_hparams": {"log_interval": 1,
                            "log_path": os.path.abspath(results_path + "logs/")
                            },
          "checkpointer_hparams": {"checkpoint_interval": 1000,
                                   "steps": [],
                                    "checkpoint_path": os.path.abspath(results_path + "checkpoints/"),
                                },
          "exmp_imgs": jax.device_put(next(iter(train_loader))[0]),
          "label_smoothing": 0,
          "regularisation": 'l2'}

args_train = {**base_args,
            "train_loader": train_loader,
            "test_loader": test_loader,
            "num_epochs": 10000}

args_plot = {**base_args,
            "epoch": 10000,
            "plot_path": os.path.abspath(results_path + "plots/")}

args_exp = {**base_args,
            "epoch": 10000,
            "exp_path": os.path.abspath(results_path + "experiments/"),
            "symmetry": "permutation",
            "threshold": 0.1,
            "absolute_threshold": False,
            "normalize": True,
            "ngpus": 1,
            "ncpus": 1,
            "num_parallel": 1}

image_args = {**base_args,
            "train_loader": train_loader, 
            "test_loader": test_loader, 
            "num_epochs": 1000,
            "center": 'network', # Center image around final network state
}

basin_plot_args = {"include_level": 0,
                   "include_nonlearners": False,
                   "nonlearner_threshold": 0.4, # Consider non-learners as those with accuracy below this threshold
                   "agreement_threshold": 1,
                   } 

uncertainty_args = {**base_args, 
                    "uncertainty_folder": "uncertainty/",
                    "epsilons": np.logspace(-14,-5,10),
                    "N": 75, # Number of network pairs for each uncertainty
                    "train_loader": train_loader, 
                    "test_loader": test_loader, 
                    "num_epochs": 1000,
}

_, fspace_loader = load_dataset(batch_size=100, dataset="mnist", label_noise=0.5, augment=False, train_size=None, test_size=1000) 
fspace_args = {"fspace_folder": "fspace/",
               "uncertainty_folder": "uncertainty/",
               "epsilons": np.logspace(-14,-5,10),
               "N": 75, 
               "test_loader": fspace_loader,
               "test_size": 1000,
               "num_classes": 10,
               "steps": [900, 950, 960, 970, 980, 990, 1000]} 

sweep_args = {**base_args,
              "sweep_folder": "lr_sweep/",
              "lrs": np.logspace(-3,0,10),
              "train_loader": train_loader,
              "test_loader": test_loader,
              "num_epochs": 10000,
              "num_trials": 5}

eos_args = {**base_args,
            "eos_folder": "eos/0.1/",
            "train_loader": train_loader,
            "test_loader": test_loader,
            "num_epochs": 1000
            }

#-------------------------Training-------------------------#
resnet_trainer, resnet_results = train_classifier(**args_train) 

#-------------------------Experiments-------------------------#
# For the experiments below, save additionally at specific steps
args_exp["checkpointer_hparams"]["steps"] = [900, 950, 960, 970, 980, 990, 1000]

#-------------------------Image riddling-------------------------#
# We must use low resolution due to computation time - it's not much of an "image".
# However, through successive zooming in, we can get an idea of whether there is riddling.
# This is ultimately cheaper than a high resolution image.
experimenter = ExperimentManager(**args_exp)
num_zooms = 4; factor = 100; start_scale=1; resolution=5
for z in range(num_zooms): 
    image_args["image_folder"] = f"image_{z}/"
    scale = start_scale / (factor ** z)
    image_args["lvals"] = np.linspace(-scale,scale,resolution)
    image_args["tvals"] = np.linspace(-scale,scale,resolution)
    experimenter.image_basin(**image_args)

#-------------------------Uncertainty exponent-------------------------#
experimenter.calculate_uncertainty(**uncertainty_args)

#-------------------------Function space-------------------------#
experimenter.calculate_fspace_uncertainty(**fspace_args)

#-------------------------Uncertainty exponent-outside riddling-------------------------#
args_exp["optimizer_hparams"]["lr"] = 0.001
uncertainty_args["optimizer_hparams"]["lr"] = 0.001
uncertainty_args["uncertainty_folder"] = "uncertainty_NR/"
experimenter.calculate_uncertainty(**uncertainty_args)

#-------------------------Function space - outside riddling-------------------------#
fspace_args["fspace_folder"] = "fspace_NR/"
fspace_args["uncertainty_folder"] = "uncertainty_NR/"
experimenter.calculate_fspace_uncertainty(**fspace_args)

#-------------------------LR sweep-------------------------#
# experimenter.lr_sweep(**sweep_args)
args_train["model_hparams"]["act_fn"] = 'tanh'
experimenter.lr_sweep_hpc(batch_size=60000//accumulate_every, dataset="mnist", 
                          label_noise=0.5, augment=False, train_size=None, 
                          test_size=None, walltime="12:00:00", mem="8GB", 
                          args_train=args_train, sweep_args=sweep_args) 
args_train["model_hparams"]["act_fn"] = nn.tanh # Reset to original for plotting

#-------------------------EoS analysis - riddling-------------------------#
experimenter.eos_analysis(**eos_args)

#-------------------------EoS analysis - outside riddling-------------------------#
eos_args["eos_folder"] = "eos/0.001/"
eos_args["optimizer_hparams"]["lr"] = 0.001
experimenter.eos_analysis(**eos_args)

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
                         include_level=1,
                         agreement_threshold=0.993,
                         include_nonlearners=False,
                         nonlearner_threshold=0.4,
                         load=True, # Load if results already saved
                         range_idxs=(0,7)) 
plotter.plot_fspace_uncertainty(path=os.path.join(args_exp["exp_path"], "fspace/"),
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
                                tag='_NR')
plotter.plot_lr_sweep(path=os.path.join(args_exp["exp_path"], "lr_sweep/"),
                      lrs = sweep_args["lrs"],
                      num_trials = sweep_args["num_trials"])
plotter.plot_eos(path=os.path.join(args_exp["exp_path"], "eos/0.1/"), 
                 save_name="eos_0.1")
plotter.plot_eos(path=os.path.join(args_exp["exp_path"], "eos/0.001/"), 
                 save_name="eos_0.001")