"""
GMIC model loading and sample-data loading utilities.

Unlike SmallCNN, GMIC is not trained in this repo: it is used with the
pretrained weights released by nyukat/GMIC (no fine-tuning). See the root
README's Setup section for how to obtain the GMIC/ folder and its weights.
"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader

from src.modeling.gmic import GMIC

DEFAULT_PARAMETERS = {
    "device_type": "cpu",
    "gpu_number": 0,
    "cam_size": (14, 18),         # size of the activation map
    "K": 6,                       # number of patches to cut
    "crop_shape": (256, 166),     # size of each patch
    "percent_t": 0.02,            # % of pixels kept for the patches
    "post_processing_dim": 256,   # dimension after post-processing
    "num_classes": 2,             # benign or malignant
    "pretrained_model": None,
    "use_v1_global": False,
}

IMAGE_LIST = [
    "GMIC/sample_data/images/0_L-CC.png",
    "GMIC/sample_data/images/0_L-MLO.png",
    "GMIC/sample_data/images/0_R-CC.png",
    "GMIC/sample_data/images/0_R-MLO.png",
    "GMIC/sample_data/images/1_L-CC.png",
    "GMIC/sample_data/images/1_L-MLO.png",
    "GMIC/sample_data/images/1_R-CC.png",
    "GMIC/sample_data/images/1_R-MLO.png",
    "GMIC/sample_data/images/2_L-CC.png",
    "GMIC/sample_data/images/2_L-MLO.png",
    "GMIC/sample_data/images/2_R-CC.png",
    "GMIC/sample_data/images/2_R-MLO.png",
    "GMIC/sample_data/images/3_L-CC.png",
    "GMIC/sample_data/images/3_L-MLO.png",
    "GMIC/sample_data/images/3_R-CC.png",
    "GMIC/sample_data/images/3_R-MLO.png",
]


def load_gmic(weights, parameters=None):
    """
    Builds a GMIC model and loads pretrained weights from `weights`.

    GMIC cannot be trained here: `weights` must point to a local copy of
    one of the pretrained files released by nyukat/GMIC. Clone
    https://github.com/nyukat/GMIC into a GMIC/ folder at the repo root,
    then copy one of GMIC/models/*.p to the path you pass here (e.g.
    models_weights/GMIC/sample_model_1.p). That copy is not tracked by
    git (see .gitignore) since the weights belong to the GMIC repo,
    released under its own AGPL-3.0 license.
    """
    if parameters is None:
        parameters = DEFAULT_PARAMETERS

    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"No weights found at {weights}. GMIC is not trained in this repo — "
            f"clone https://github.com/nyukat/GMIC into a GMIC/ folder at the repo "
            f"root, then copy one of GMIC/models/*.p to {weights}."
        )

    model = GMIC(parameters)
    state_dict = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def get_gmic_data(image_list=None, batch_size=1):
    """Loads the sample mammography images (from GMIC/sample_data/images)
    into a DataLoader, ready for `visualization()`."""
    if image_list is None:
        image_list = IMAGE_LIST

    images = []
    for path in image_list:
        img = Image.open(path).convert("L")
        img = img.resize((1152, 896))
        img = np.array(img).astype(np.float32) / 255.
        img = torch.tensor(img).unsqueeze(0)  # (1,H,W)
        images.append(img)

    X = torch.stack(images)          # (16,1,896,1152)
    y = torch.zeros(len(images))     # dummy labels

    dataset = TensorDataset(X, y)

    return DataLoader(dataset, batch_size=batch_size, shuffle=False)
