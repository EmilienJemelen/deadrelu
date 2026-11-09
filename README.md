# cnn-activations

Research code for visualizing and analyzing **dead ReLU neurons** in convolutional neural networks — neurons whose activation never leaves zero across an entire dataset.

Given any PyTorch model and a DataLoader, the `visualization()` function propagates the data through the model, measures which neurons never activate, and overlays the result directly on the model's architecture graph (built with [torchview](https://github.com/mert-kurttutan/torchview)), displayed inline in the notebook.

## Case studies

- **SmallCNN** (`cifar10.ipynb`) — a small CNN trained on a binary subset of CIFAR-10 (cats vs. dogs).
- **GMIC** (`GMIC.ipynb`) — [GMIC](https://github.com/nyukat/GMIC) (Shen et al., 2021), a multiple-instance-learning CNN for breast-cancer screening, used with its released pretrained weights (no fine-tuning). The minimal subset of GMIC's code, license, sample mammograms, and one pretrained model needed to run the notebook are included directly in this repo (see below) so no extra setup is required.

## Repository structure

cnn-activations/

├── README.md

├── cifar10.ipynb # SmallCNN case study

├── GMIC.ipynb # GMIC case study

├── python/

│ ├── imports.py # entry point run at the top of cifar10.ipynb

│ ├── imports_gmic.py # entry point run at the top of GMIC.ipynb

│ ├── cnn.py # SmallCNN model, CIFAR-10 loading, training/loading

│ ├── gmic_utils.py # GMIC loading, sample-data loading

│ └── viz_utils.py # shared visualization logic (used by both notebooks)

├── models_weights/ # trained model weights — see below

└── GMIC/ # vendored subset of nyukat/GMIC — see Attribution below

## Setup

```bash
pip install torch torchvision torchview matplotlib pillow numpy tqdm
```
Graphviz must also be installed on the system (`apt install graphviz` / `brew install graphviz`).

CIFAR-10 downloads automatically via `torchvision`. GMIC's code, sample mammograms, and one pretrained model (`models_weights/GMIC/sample_model_1.p`) are already included in this repo — nothing else to download to run `GMIC.ipynb`.

## Usage

`cifar10.ipynb` runs in 4 cells:
```python
%run python/imports.py
cnn = load_cnn(weights="models_weights/smallcnn.pth")
data_loader = get_cifar_10()
visualization(cnn, data_loader, with_activation=True, dpi=300)
```
`load_cnn` loads the weights if `models_weights/smallcnn.pth` already exists, otherwise it trains SmallCNN from scratch and saves the result there.

`GMIC.ipynb` follows the same pattern:
```python
%run python/imports_gmic.py
model = load_gmic(weights="models_weights/GMIC/sample_model_1.p")
data_loader = get_gmic_data()
visualization(model, data_loader, with_activation=True, dpi=300)
```
`load_gmic` only loads — GMIC is never trained here, so the weights file must already exist at that path.

Both calls to `visualization()` display an annotated architecture graph directly in the notebook, highlighting layers containing dead neurons along with their count and percentage.

## Attribution

The `GMIC/` folder contains a minimal subset of code, data, and weights from the [nyukat/GMIC](https://github.com/nyukat/GMIC) repository (`src/modeling/gmic.py`, `src/modeling/modules.py`, `src/utilities/tools.py`, 4 sample exams from `sample_data/images/`, and one pretrained model), included here unmodified for reproducibility, under GMIC's own AGPL-3.0 license (`GMIC/LICENSE`, `GMIC/NOTICE`). All credit for this code and these weights goes to its original authors:

> Yiqiu Shen, Nan Wu, Jason Phang, Jungkyu Park, Kangning Liu, Sudarshini Tyagi, Laura Heacock, S. Gene Kim, Linda Moy, Kyunghyun Cho, Krzysztof J. Geras. *An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization*. Medical Image Analysis, 2020.
