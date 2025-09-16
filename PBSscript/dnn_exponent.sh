#!/bin/bash
#PBS -q l40s
#PBS -N exponent
#PBS -l select=1:ncpus=1:ngpus=1:mem=16GB
#PBS -l walltime=4:00:00
#PBS -V

PBS_O_WORKDIR="/path/to/working/directory"  # Change this to your working directory
cd ${PBS_O_WORKDIR}
source /usr/physics/python/Anaconda3-2022.10/etc/profile.d/conda.sh
conda activate rb_env

# python Code/lenet_exponent.py --epochs=30 --path="Results/lenet/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=0 --parallel=True
# python Code/lenet_exponent.py --epochs=30 --path="Results/lenet/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=1 --parallel=True
# python Code/lenet_exponent.py --epochs=30 --path="Results/lenet/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=2 --parallel=True
# python Code/lenet_exponent.py --epochs=30 --path="Results/lenet/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=3 --parallel=True
# python Code/lenet_exponent.py --epochs=30 --path="Results/lenet/minivgg_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=4 --parallel=True