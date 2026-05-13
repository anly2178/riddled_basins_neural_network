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

#-----------------ORIGINAL-----------------#
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=0 --parallel=True
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=1 --parallel=True
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=2 --parallel=True
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=3 --parallel=True
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent/" --lref=16.0005 --tref=0.0355 --label_noise=0.5 --idx=4 --parallel=True

# # Different seed 
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent_2/" --lref=30 --tref=0.08 --label_noise=0.5 --idx=0 --parallel=True --ltfile='ltvecs_2.npz' --N=125 --save_at='20,25,30' --lr=0.1
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_label_noise_0.5/" --folder="exponent_2/" --lref=30 --tref=0.08 --label_noise=0.5 --idx=1 --parallel=True --ltfile='ltvecs_2.npz' --N=125 --save_at='20,25,30' --lr=0.1

#-----------------NO LABEL NOISE-----------------#
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent/" --lref=26 --tref=0.1 --label_noise=0 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.1
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent/" --lref=26 --tref=0.1 --label_noise=0 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.1

# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent_0.001/" --lref=26 --tref=0.1 --label_noise=0 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.001
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_batch_size_128_lr_0.1_epochs_30_momentum_0.9_weight_decay_0.01_bias_False_seed_0/" --folder="exponent_0.001/" --lref=26 --tref=0.1 --label_noise=0 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --weight_decay=0.01 --symmetry='perm' --lr=0.001

# #-----------------WITH BIAS-----------------#
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True

# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu_0.001/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=0 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True --lr=0.001
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_tanh_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_True_seed_0_label_noise_0.5/" --folder="exponent_gpu_0.001/" --lref=17 --tref=0.11 --label_noise=0.5 --idx=1 --parallel=True --activation='tanh' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --bias=True --lr=0.001

#-----------------RELU-----------------#
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=0 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=25 --save_at='20,25,30' 
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=1 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=75 --save_at='20,25,30'
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=2 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=75 --save_at='20,25,30'
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent/" --lref=18 --tref=1 --label_noise=0.5 --idx=3 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=75 --save_at='20,25,30'

# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent_0.001/" --lref=18 --tref=1 --label_noise=0.5 --idx=0 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --lr=0.001
# python Code/dnn_exponent.py --epochs=30 --path="Results/dnn/vgg12_relu_batch_size_128_lr_0.1_epochs_250_momentum_0.9_weight_decay_0.0005_bias_False_seed_0_label_noise_0.5/" --folder="exponent_0.001/" --lref=18 --tref=1 --label_noise=0.5 --idx=1 --parallel=True --activation='relu' --ltfile='ltvecs.npz' --N=125 --save_at='20,25,30' --lr=0.001