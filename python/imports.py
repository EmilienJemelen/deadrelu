import sys
sys.path[:0] = ['python', 'src']  # the modules below, and the deadrelu package without installing it

import torch

from cnn import load_cnn, get_cifar_10
from deadrelu import visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")
