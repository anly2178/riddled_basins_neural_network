#!/bin/bash
#PBS -q l40s
#PBS -N imaging
#PBS -l select=1:ncpus=1:ngpus=1:mem=16GB
#PBS -l walltime=24:00:00
#PBS -V

PBS_O_WORKDIR="/path/to/working/directory"  # Change this to your working directory
cd ${PBS_O_WORKDIR}
source /usr/physics/python/Anaconda3-2022.10/etc/profile.d/conda.sh
conda activate rb_env

# # Full resolution 
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=9.763779527559056 --label_noise=0.5 --idx=0 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=10.078740157480315 --lmax=19.84251968503937 --label_noise=0.5 --idx=1 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=20.15748031496063 --lmax=29.921259842519685 --label_noise=0.5 --idx=2 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=30.236220472440944 --lmax=40 --label_noise=0.5 --idx=3 --parallel=True

# # Zoom in
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16 --lmax=16.00024409448819 --label_noise=0.5 --idx=0 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.00025196850394 --lmax=16.000496062992127 --label_noise=0.5 --idx=1 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.000503937007874 --lmax=16.000748031496062 --label_noise=0.5 --idx=2 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.000755905511813 --lmax=16.001 --label_noise=0.5 --idx=3 --parallel=True