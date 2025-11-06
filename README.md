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
tensorflow 2.18.0
tensorflow-datasets 4.9.7
tqdm 4.66.5
flax 0.10.5 
jax 0.6.0
jaxlib 0.6.0
optax 0.2.4
cmasher 1.9.2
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

Experiments are separated into two main scripts, one for each neural network model: `mnn_main.py` for the minimal neural network and `dnn_main.py` for the deep neural network. These can be run through the `python` command from the parent directory, e.g., `python Code/mnn_main.py`. The expected run times are approximately 8 hours and on the order of one week, respectively. Data will be made available before publication. Analysis of the data, including the reproduction of all results shown in the paper, is in the Jupyter notebooks `mnn_analysis.ipynb` and `dnn_analysis.ipynb`.