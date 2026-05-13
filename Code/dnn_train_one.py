import jax
import flax.linen as nn
import argparse
from dnn_main import train
from mutils import str2bool
        
if __name__ == "__main__":
    print(jax.devices())
    parser = argparse.ArgumentParser(description='LR sweep.')
    parser.add_argument('--net', type=str, default='vgg12', help='Networks available: vgg12')
    parser.add_argument('--optimizer', type=str, default='sgd', help='Optimizers available: sgd, adamw')
    parser.add_argument('--dataset', type=str, default='mnist', help='Datasets available: mnist')
    parser.add_argument('--activation', type=str, default='tanh', help='Activation function: tanh or relu or gelu')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--accumulate_every', type=int, default=None, help='Accumulate gradient every ... steps')
    parser.add_argument('--label_noise', type=float, default=0.5, help='Amount of label noise, 0 to 1')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='Weight_decay')
    parser.add_argument('--regularisation', type=str, default='l2', help='Regularisation available: l1, l2')
    parser.add_argument('--bias', type=str2bool, nargs='?', const=False, default=False, help="Whether to use bias parameters")
    parser.add_argument('--seed', type=int, default=0, help="Random seed")
    args = parser.parse_args()
    
    if args.activation == 'tanh':
        activation = nn.tanh
    elif args.activation == 'relu':
        activation = nn.relu
    elif args.activation == 'gelu':
        activation = nn.gelu
    else:
        raise ValueError("Activation function not recognised.")
    
    train(net=args.net, optimizer=args.optimizer, activation=activation, dataset=args.dataset, batch_size=args.batch_size, lr=args.lr, epochs=args.epochs,
          accumulate_every=args.accumulate_every, initialization=None, init_tag='', save=True, save_final=True,
          save_folder=None, eval_every=1, label_noise=args.label_noise, momentum=args.momentum, regularisation=args.regularisation, weight_decay=args.weight_decay,
          bias=args.bias, batch_norm=False, dropout=0, save_trajectory=False,
          save_every=None, save_params=False, save_tag='', compute_lyap=False, long_vec=None, trans_vec=None,
          project=False, project_file=None, seed=args.seed, train_size=None, test_size=None)