import sys
sys.path.insert(0, 'python')  # so Python can find the modules below
sys.path.insert(0, 'GMIC')    # so Python can find the GMIC modules

import torch

from gmic_utils import load_gmic, get_gmic_data
from viz_utils import visualization

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used: {device}")
