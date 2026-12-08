import sys
sys.path.insert(0, 'python')  # the modules below; deadrelu itself is installed (pip install -e .)

import torch
import torch.nn as nn

from mammo import load_resnet, get_rsna
from deadrelu import visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")
