import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from dnn_main import unflatten_params
import os

##### General #####
def load_wcat(net, layer_type, layer_num):
    key1 = layer_type + f"_{layer_num}"
    key2 = layer_type + f"_{layer_num+1}"
    if layer_type == 'Dense':
        win = net[key1]['kernel'].T
        try: # Check if bias
            win = np.concatenate((win, net[key1]['bias'][:,np.newaxis]), axis=1)
        except KeyError:
            pass
        wout = net[key2]['kernel']
    elif layer_type == 'Conv':
        win = net[key1]['kernel']
        win = np.transpose(win, [3,2,0,1])
        win = win.reshape(win.shape[0],-1)
        try: # Check if bias
            win = np.concatenate((win, net[key1]['bias'][:,np.newaxis]), axis=1)
        except KeyError:
            pass
        try: # Check if following Conv layer
            wout = net[key2]['kernel']
        except KeyError:
            wout = net["Dense_0"]["kernel"]
            c = win.shape[0]
            h = int(np.sqrt(wout.shape[0] / c))
            w = h
            wout = net["Dense_0"]["kernel"].reshape(h, w, c, wout.shape[1]) 
        wout = np.transpose(wout, [2,3,0,1])
        wout = wout.reshape(wout.shape[0], -1)
    w_cat = np.concatenate((win, wout), axis=1)
    return w_cat

def find_zero_neurons(weights, net='vgg12', threshold=1e-2, bias=False):
    net = unflatten_params(weights, net='vgg12', bias=bias)
    zero_neurons = []
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                zero_neurons += list(np.linalg.norm(w_cat, axis=1) < threshold)
                layer_num += 1
            except KeyError:
                break
    return np.array(zero_neurons, dtype=bool)

def process_imaging(path, idxs, lvals, resolution, target_destination, bias=False):
    """Visualize imaging results."""
    # Loop through all files in the directory to get results
    lres = np.sum(lvals)
    all_results = np.full((lres, resolution, 4), np.nan)
    for idx in idxs:
        # Find all checkpoints
        checkpoints = [f for f in os.listdir(path) if f.startswith(f"final_states_{idx}_checkpoint_")]
        checkpoints = [int(f.split('_')[-1].split('.')[0]) for f in checkpoints]
        checkpoints.sort()
        sub_results = np.full((lvals[idx] * resolution, 4), np.nan)
        for checkpoint_idx, checkpoint in tqdm(enumerate(checkpoints)):
            file = f"final_states_{idx}_checkpoint_{checkpoint}.npz"
            # Load the data from the file
            try:
                data = np.load(path + file)
            except FileNotFoundError:
                continue
            # Extract the losses
            losses = data["losses"]
            # Extract the accuracies
            accs = data["accs"]
            # Extract the final states
            final_states = data["final_states"]
            # Add results
            if checkpoint_idx == 0:
                prev_checkpoint = 0
            else:
                prev_checkpoint = checkpoints[checkpoint_idx-1]
            # Find destination
            for i in range(final_states.shape[0]):
                weights = final_states[i]
                bool_array = find_zero_neurons(weights, net='vgg12', threshold=1e-2, bias=bias)
                destination = bool_array.dot(1 << np.arange(bool_array.size - 1, -1, -1))
                sub_results[prev_checkpoint+i, 0] = destination
                if destination == target_destination:
                    sub_results[prev_checkpoint+i, 1] = 1
                else:
                    sub_results[prev_checkpoint+i, 1] = 0
            # Add results
            sub_results[prev_checkpoint:checkpoint, 2] = losses.flatten()
            sub_results[prev_checkpoint:checkpoint, 3] = accs.flatten()
        sub_results = sub_results.reshape((resolution,lvals[idx],4))
        sub_results = np.transpose(sub_results, (1,0,2))
        all_results[int(np.sum(lvals[:idx])):int(np.sum(lvals[:idx+1])), :, :] = sub_results
    np.save(path + 'all_results.npy', all_results)
    return all_results

def fliplrud(image):
    # Exploit symmetry
    image = np.concatenate((np.fliplr(image), image[:,1:]), axis=1)
    image = np.concatenate((np.flipud(image), image[1:]), axis=0)
    return image

##### Plotting in dnn_analysis #####
def plot_learning_curves(path):
    data = np.load(path + 'learning_curves.npz')
    train_losses = data['train_losses']
    test_accuracies = data['test_accuracies']

    fig, axes = plt.subplots(2,1)
    fig.set_size_inches(3, 3)
    # Plot the training loss
    ax = axes[0]
    ax.plot(train_losses, label='Train Loss', color='#377eb8')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training loss')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # ax.set_yticks([1.85, 1.9, 1.95, 2])

    # Plot the test accuracy
    ax = axes[1]
    ax.plot(test_accuracies, label='Test Accuracy', color='#e41a1c')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Testing accuracy')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(path + 'learning_curves.pdf')
    plt.show()
    print("Min loss: ", np.min(train_losses))
    print("Max accuracy: ", np.max(test_accuracies))
    
def plot_all_norms(path, net, bias=False, batch_norm=False):
    if "npz" in path:
        final_state = np.load(path)['params']
    else:
        final_state = np.load(path)
    net = unflatten_params(final_state, net=net, bias=bias, batch_norm=batch_norm)
    xs = []
    ys = []
    labels = []
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                norms = np.linalg.norm(w_cat, axis=1)
                xs.append(np.arange(len(norms)))
                ys.append(norms)
                labels.append(f'{layer_type} {layer_num}')
                layer_num += 1
            except KeyError:
                break
    fig, ax = plt.subplots()
    for x, y, label in zip(xs, ys, labels):
        ax.plot(x, y, label=label)
    ax.set_xlabel('Neuron')
    ax.set_ylabel('Norm')
    ax.legend(ncol=3, bbox_to_anchor=(0.5, 1.05))
    plt.show()
    
def plot_all_norms_scatter(path, net="vgg12", bias=False, batch_norm=False):
    if "npz" in path:
        final_state = np.load(path)['params']
    else:
        final_state = np.load(path)
    net = unflatten_params(final_state, net=net, bias=bias, batch_norm=batch_norm)
    colors = ['#377eb8', '#377eb8', '#377eb8', '#e41a1c',]
    fig, ax = plt.subplots()
    layer = 0
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                norms = np.linalg.norm(w_cat, axis=1)
                layer += 1
                x = np.ones(len(norms)) * layer
                y = norms
                layer_num += 1
            except KeyError:
                break
            color_idx = (layer-1)//3
            if layer_type == 'Dense':
                label = 'Fully-connected'
            else:
                label = 'Convolutional'
            if (layer-1)%10 == 0:
                ax.plot(x, y, markersize=5, marker='o', linestyle='none', color=colors[color_idx], label=label, clip_on=False)
            else:
                ax.plot(x, y, markersize=5, marker='o', linestyle='none', color=colors[color_idx], clip_on=False)
            # Print zero neurons
            zero_neurons = np.where(norms < 1e-1)[0]
            print(f'{layer_type} {layer_num} zero neurons: {zero_neurons}, norms: {norms[zero_neurons]}')
    return fig, ax

def plot_norms_scatter(path, layer_type, layer_num, net="vgg12", bias=False, batch_norm=False):
    if "npz" in path:
        final_state = np.load(path)['params']
    else:        
        final_state = np.load(path)
    net = unflatten_params(final_state, net=net, bias=bias, batch_norm=batch_norm)
    color = '#e41a1c'
    fig, ax = plt.subplots()
    w_cat = load_wcat(net, layer_type, layer_num)
    norms = np.linalg.norm(w_cat, axis=1)
    x = np.ones(len(norms)) 
    y = norms
    ax.semilogy(x, y, markersize=5, marker='o', linestyle='none', color=color)
    # Replace 1 with layer number for x-axis
    ax.set_xticks([1])
    ax.set_xticklabels([f'{layer_type} {layer_num}'])
    return fig, ax
    
def plot_vanishing_count(path, net, bias=False):
    vanishing_count = np.load(path + 'image/vanishing_count.npy')
    final_state = np.load(path + 'final_state.npy')
    net = unflatten_params(final_state, net=net, bias=bias)
    xs = []
    ys = []
    labels = []
    prev_idx = 0
    for layer_type in ['Conv', 'Dense']:
        layer_num = 0
        while True:
            try:
                w_cat = load_wcat(net, layer_type, layer_num)
                norms = np.linalg.norm(w_cat, axis=1)
                xs.append(np.arange(len(norms)))
                ys.append(vanishing_count[prev_idx:prev_idx+len(norms)])
                prev_idx += len(norms)
                labels.append(f'{layer_type} {layer_num}')
                layer_num += 1
            except KeyError:
                break
    fig, ax = plt.subplots()
    for x, y, label in zip(xs, ys, labels):
        ax.plot(x, y, label=label)
    ax.set_xlabel('Neuron')
    ax.set_ylabel('Count')
    ax.legend(ncol=3, bbox_to_anchor=(0.5, 1.05))
    plt.show()
    
def generate_maximal_contrast_colors(n, add_white=True):
    """Generates n colors that are maximally spread on the color wheel."""
    cmap = matplotlib.cm.get_cmap('hsv')
    colors = [0]
    while len(colors) < n:
        spacing = 360 / len(colors)
        step = spacing / 2
        new_colors = []
        for i in range(len(colors)):
            new_colors.append((colors[i] + step) % 360)
        colors += new_colors
    colors = [cmap(c / 360) for c in colors]
    if add_white:
        colors = [(1, 1, 1, 1)] + colors  # Add white at the start
    return colors
