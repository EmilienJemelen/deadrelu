import sys
sys.path.insert(0, 'python')  # so Python can find the modules below

import torch

from cnn import load_cnn, get_cifar_10
from viz_utils import visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")
