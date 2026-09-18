# Fractal basin geometry sets fundamental limits to predictability and reproducibility in deep learning

## Overview
This repository, `riddled_basins_neural_network`, provides all Python code to reproduce the results and analysis of the paper *Fractal basin geometry sets fundamental limits to predictability and reproducibility in deep learning*.

## System requirements:

### Hardware requirements:
For experiments involving the minimal neural network model, `riddled_basins_neural_network` requires only a standard computer with enough RAM to support the in-memory operations. Experiments involving the deep neural network require a high-performance computing cluster.

### Software requirements:
This software has been tested on `python==3.10.15` with the following dependencies:

```setup
numpy 1.26.4
scipy 1.12.0
matplotlib 3.10.0
tensorflow 2.20.0
tensorflow-datasets 4.9.7
tqdm 4.66.5
flax 0.10.5 
jax 0.6.0
jaxlib 0.6.0
optax 0.2.4
orbax-checkpoint 0.11.33
cmasher 1.9.2
transformers 4.55.4
```

## Installation guide

To install from github (~1-2 minutes):

```setup
git clone https://github.com/anly2178/riddled_basins_neural_network 
cd riddled_basins_neural_network
```

Then, to install dependencies, using pip:

```setup
pip install -r requirements.txt
```

## Demo and instructions

Experiments are separated into several scripts: `mnn_main.py` for the minimal neural network; `dnn_main.py` for experiments labeled VGG-main, VGG-nln, VGG-bias and VGG-ReLU; scripts inside `Code/experiments/` (e.g., `BERT.py`) for experiments labeled VGG-GD, VGG-L1, Res-SGD, Res-AdamW, BERT. For custom architectures and experiments, we recommend following the framework used in the scripts within `Code/experiments/`. These can be run through the `python` command from the parent directory, e.g., `python Code/mnn_main.py` or `python Code/experiments/BERT.py`. The expected run times are approximately 12 hours for the minimal neural network and approximately 6 weeks across all 9 deep neural network experiments (assuming access to GPU).

Generated data (i.e., results of simulation) are provided in the data repository of the [Code Ocean capsule](https://doi.org/10.24433/CO.8310374.v1). In this capsule, data/Results/ contains data generated from dnn_main.py. data/Results2/ contains data generated from scripts in code/experiments/.

Analysis of the data, including the reproduction of all results shown in the paper, is in the Jupyter notebooks `mnn_analysis.ipynb` (for minimal neural network results), `dnn_analysis.ipynb` (for VGG-main results) and `supplementary_dnn_analysis.ipynb` (for all other results, including those in Supplementary Information). 
