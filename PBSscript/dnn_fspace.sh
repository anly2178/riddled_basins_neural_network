#!/bin/bash
#PBS -N fspace
#PBS -q l40s
#PBS -l select=1:ncpus=1:ngpus=1:mem=8gb
#PBS -l walltime=3:00:00

PBS_O_WORKDIR="/path/to/working/directory"  # Change this to your working directory
cd ${PBS_O_WORKDIR}
source /usr/physics/python/Anaconda3-2022.10/etc/profile.d/conda.sh
conda activate rb_env

# Main - comparing networks converging to equal generalisation
python Code/dnn_fspace_metrics.py --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --resolution=128 --nsplit=4

# Main
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --load_folder="exponent_cpu_new/" --save_folder="fspace/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=500 --ncpus_per_unc=10
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --load_folder="exponent_cpu_0.001/" --save_folder="fspace_0.001/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10

# Bias
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=tanh --bias=True --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --load_folder="exponent_cpu/" --save_folder="fspace_cpu/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=tanh --bias=True --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --load_folder="exponent_cpu_0.001/" --save_folder="fspace_cpu_0.001/" --uncertainty="np.logspace(-14,-5,10)" --ncpus_per_unc=3 --N=225 --gpu=False

# Relu
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=relu --bias=False --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --load_folder="exponent/" --save_folder="fspace/" --uncertainty="np.logspace(-14,-5,10)" --gpu=True --N=250 --keys="[0,1,2,3]"
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=relu --bias=False --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --load_folder="exponent_0.001/" --save_folder="fspace_0.001/" --uncertainty="np.logspace(-14,-5,10)" --gpu=True --N=250 --keys="[0,1]"

# No label noise
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --load_folder="exponent_cpu/" --save_folder="fspace/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10
python Code/dnn_fspace_uncertainty.py --net=vgg12 --dataset=mnist --activation=tanh --bias=False --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --load_folder="exponent_cpu_0.001/" --save_folder="fspace_0.001/" --uncertainty="np.logspace(-14,-5,10)" --gpu=False --N=250 --ncpus_per_unc=10