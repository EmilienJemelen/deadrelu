import sys
sys.path[:0] = ['python', 'src']  # the modules below, and the deadrelu package without installing it

import torch
import torch.nn as nn

from mammo import load_resnet, get_rsna
from deadrelu import visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")
