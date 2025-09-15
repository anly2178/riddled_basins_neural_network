import argparse
from os.path import join, normpath

# -------------------- Utils --------------------

def njoin(*args):
    return normpath(join(*args))

def str2bool(s):
    if isinstance(s, bool):
        return s
    if s.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif s.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def str2ls(s):
    if isinstance(s, list):
        return s
    elif isinstance(s, str):
        if ',' in s:
            return s.split(',')
        else: 
            return [s]