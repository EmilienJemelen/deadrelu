import sys
sys.path.insert(0, 'python')  # so Python can find the modules below

import torch
import torch.nn as nn

from mammo import load_resnet, get_rsna
from viz_utils import visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")
