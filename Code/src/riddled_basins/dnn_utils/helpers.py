from collections import defaultdict, deque
import numpy as np
import orbax.checkpoint as ocp
from jax.tree_util import tree_flatten, tree_unflatten
import jax.numpy as jnp
import tensorflow as tf
from tensorboard.backend.event_processing import event_accumulator

def flatten_tree(params):
    flat_params, _ = tree_flatten(params)
    return jnp.concatenate([p.ravel() for p in flat_params])

def group_matching_neurons(layer_names, neuron_pairs, signs):
    # Organize constraints by layer (preserve insertion order)
    layer_data = defaultdict(list)
    layer_order = []
    for l, pair, s in zip(layer_names, neuron_pairs, signs):
        if l not in layer_data:
            layer_order.append(l)
        layer_data[l].append((pair[0], pair[1], s))
    result_layers = []
    result_groups = []
    result_signs = []
    for layer in layer_order:
        edges = layer_data[layer]
        # Build adjacency list with signed edges
        graph = defaultdict(list)
        nodes = set()
        for i, j, s in edges:
            graph[i].append((j, s))
            graph[j].append((i, s))
            nodes.add(i)
            nodes.add(j)
        visited = set()
        for start in sorted(nodes):
            if start in visited:
                continue
            # BFS to build one connected component
            queue = deque([start])
            visited.add(start)
            # Relative sign to start node
            rel_sign = {start: 1}
            component = [start]
            while queue:
                u = queue.popleft()
                for v, s in graph[u]:
                    if v not in visited:
                        rel_sign[v] = rel_sign[u] * s
                        visited.add(v)
                        queue.append(v)
                        component.append(v)
            # Sort component for consistent output
            component = sorted(component)
            # Smallest neuron index is reference
            ref = component[0]
            ref_sign = rel_sign[ref]
            signs_relative = []
            for n in component:
                if n == ref:
                    signs_relative.append(0)
                else:
                    signs_relative.append(rel_sign[n] * ref_sign)
            result_layers.append(layer)
            result_groups.append(tuple(component))
            result_signs.append(tuple(signs_relative))
    return result_layers, result_groups, result_signs

def load_tensorboard_as_numpy(log_dir):
    ea = event_accumulator.EventAccumulator(log_dir, size_guidance={event_accumulator.TENSORS: 0})
    ea.Reload()
    log = {}
    for key in ea.Tags()['tensors']:
        events = ea.Tensors(key)
        steps = np.array([e.step for e in events])
        values = np.array([
            tf.make_ndarray(e.tensor_proto).item()
            for e in events
        ])
        log[key] = (steps, values)
    return log