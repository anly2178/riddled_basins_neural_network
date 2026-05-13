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

#------------------------------------------VGG-main------------------------------------------
# # High resolution 
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=9.763779527559056 --label_noise=0.5 --idx=0 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=10.078740157480315 --lmax=19.84251968503937 --label_noise=0.5 --idx=1 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=20.15748031496063 --lmax=29.921259842519685 --label_noise=0.5 --idx=2 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=30.236220472440944 --lmax=40 --label_noise=0.5 --idx=3 --parallel=True

# # Zoom in
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16 --lmax=16.00024409448819 --label_noise=0.5 --idx=0 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.00025196850394 --lmax=16.000496062992127 --label_noise=0.5 --idx=1 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.000503937007874 --lmax=16.000748031496062 --label_noise=0.5 --idx=2 --parallel=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_zoom/" --tres=128 --lres=32 --tmin=0.035 --tmax=0.036 --lmin=16.000755905511813 --lmax=16.001 --label_noise=0.5 --idx=3 --parallel=True

# # LR = 0.05
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_lr_0.05/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=9.763779527559056 --label_noise=0.5 --idx=0 --parallel=True --lr=0.05
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_lr_0.05/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=10.078740157480315 --lmax=19.84251968503937 --label_noise=0.5 --idx=1 --parallel=True --lr=0.05
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_lr_0.05/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=20.15748031496063 --lmax=29.921259842519685 --label_noise=0.5 --idx=2 --parallel=True --lr=0.05
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_lr_0.05/" --tres=128 --lres=32 --tmin=0 --tmax=1 --lmin=30.236220472440944 --lmax=40 --label_noise=0.5 --idx=3 --parallel=True --lr=0.05

# # Different seed
# python Code/dnn_imaging.py --epochs=40 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_2/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=19.68253968 --label_noise=0.5 --idx=0 --parallel=True --save_at='20,25,30,35,40' --ltfile='ltvecs_2.npz'
# python Code/dnn_imaging.py --epochs=40 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="image_2/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=20.31746032 --lmax=40 --label_noise=0.5 --idx=1 --parallel=True --save_at='20,25,30,35,40' --ltfile='ltvecs_2.npz'

#------------------------------------------VGG-nln------------------------------------------
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=19.68253968 --label_noise=0 --idx=0 --parallel=True --bias=False --weight_decay=0.01
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=20.31746032 --lmax=40 --label_noise=0 --idx=1 --parallel=True --bias=False --weight_decay=0.01

#------------------------------------------VGG-bias------------------------------------------
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=0 --lmax=19.68253968 --label_noise=0.5 --idx=0 --parallel=True --bias=True
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=1 --lmin=20.31746032 --lmax=40 --label_noise=0.5 --idx=1 --parallel=True --bias=True

#------------------------------------------VGG-ReLU------------------------------------------
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=5 --lmin=12 --lmax=17.904761904761905 --label_noise=0.5 --idx=0 --parallel=True --activation="relu" --lr=0.1 
# python Code/dnn_imaging.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="image/" --tres=64 --lres=32 --tmin=0 --tmax=5 --lmin=18.095238095238095 --lmax=24 --label_noise=0.5 --idx=1 --parallel=True --activation="relu" --lr=0.1