import sys
sys.path.insert(0, 'python')  # the modules below; deadrelu itself is installed (pip install -e .)

import torch

from cnn import load_cnn, get_cifar_10
from deadrelu import visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")
