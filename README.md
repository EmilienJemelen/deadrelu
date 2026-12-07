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

├── mammo.ipynb # ResNet-50 on RSNA case study

├── GMIC.ipynb # GMIC case study

├── pruning_mammo.ipynb # pruning study, ResNet-50 on RSNA

├── pruning_cifar.ipynb # pruning study, SmallCNN on CIFAR-10

├── python/

│ ├── imports.py # entry point run at the top of cifar10.ipynb

│ ├── imports_mammo.py # entry point run at the top of mammo.ipynb

│ ├── imports_pruning.py # entry point run at the top of the pruning notebooks

│ ├── imports_gmic.py # entry point run at the top of GMIC.ipynb

│ ├── cnn.py # SmallCNN model, CIFAR-10 loading, training/loading

│ ├── mammo.py # ResNet-50 on RSNA: data download, fine-tuning/loading

│ ├── gmic_utils.py # GMIC loading, sample-data loading

│ ├── pruning_experiment.py # pruning study: training runs, tables, plots

│ ├── graph_drawing.py # torchview graph → annotated graphviz graph (boxes, colors, columns)

│ ├── graph_viewer.py # interactive view of the annotated graph

│ ├── graph_viewer.html # page template of the interactive view

│ └── viz_utils.py # visualization(): dead-neuron measure, dead weights, drawing

├── models_weights/ # trained model weights — see below

├── results/ # saved runs of the pruning study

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

The graph is shown in an interactive viewport: drag to pan, Ctrl+wheel (or double-click) to zoom, a search box to jump to a layer or block (e.g. `layer3.2`), and a bar strip of the dead rate of every measured layer — click a bar to jump to that layer. Only the measured layers are colored; every submodule box is labelled with its path. Large models are laid out as side-by-side columns (`wrap=False` for a single column). `interactive=False` returns the plain graphviz graph, and `save_path="graph.html"` writes the interactive view to a file you can open in a browser (`.svg`, `.pdf` and `.png` give the static graph with its legend).

With `channel_perc` set, the totals also give the number of **dead weights**: the parameters that no longer affect the output once the dead channels are zeroed (the filters, biases and BatchNorm entries producing them, the weights reading them, and anything whose every path to the output goes through them). `count_dead_weights()` finds them for any architecture, from a gradient probe on an all-positive copy of the model, without knowing how its layers are wired. Exclude output layers such as the logits (`exclude_from_dead_check=["fc2"]`): zeroing them makes the whole output constant, so every weight would count as dead.

## Pruning study

`python/pruning_experiment.py` retrains a network with its (nearly) dead channels dropped, against as many random channels dropped, over 10 seeds: a channel is dead at threshold x if it is silent on at least x% of the validation images in at least half of the baseline runs. Two tasks, each with its notebook of results:

- `pruning_mammo.ipynb` — ResNet-50 on RSNA (`results/pruning`, `python python/pruning_experiment.py --task mammo`)
- `pruning_cifar.ipynb` — SmallCNN on CIFAR-10 cats vs. dogs (`results/pruning_cifar`, `python python/pruning_experiment.py --task cifar`, about 30 minutes on a GPU)

ResNet-50 follows the protocol of `mammo.py` (ImageNet weights, BCE weighted on positives, 20 epochs); a channel is dropped by zeroing it at the output of its ReLU at every forward pass. SmallCNN follows `cnn.py` (from scratch, Adam, LR 1e-4, cross-entropy) for 60 epochs, with a fixed 20% of CIFAR-10's training split as validation; it calls `F.relu`, so its channels are measured and dropped at the output of `conv1`, `conv2` and `fc1` (silent: ≤ 0 everywhere). All its runs start from the same initial weights, as the ResNet runs start from the ImageNet weights, so that a channel index names the same channel in every run. Every arm keeps the best epoch on the validation loss and is scored by its test AUC.

A threshold that drops enough channels to make the network's output constant is skipped, along with every lower one. The notebooks give the channels and weights each threshold removes, the paired test-AUC differences (baseline − dead, the treatment effect, next to dead − random, the control), the test AUC of every seed, and the learning curves.

## Attribution

The `GMIC/` folder contains a minimal subset of code, data, and weights from the [nyukat/GMIC](https://github.com/nyukat/GMIC) repository (`src/modeling/gmic.py`, `src/modeling/modules.py`, `src/utilities/tools.py`, 4 sample exams from `sample_data/images/`, and one pretrained model), included here unmodified for reproducibility, under GMIC's own AGPL-3.0 license (`GMIC/LICENSE`, `GMIC/NOTICE`). All credit for this code and these weights goes to its original authors:

> Yiqiu Shen, Nan Wu, Jason Phang, Jungkyu Park, Kangning Liu, Sudarshini Tyagi, Laura Heacock, S. Gene Kim, Linda Moy, Kyunghyun Cho, Krzysztof J. Geras. *An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization*. Medical Image Analysis, 2020.
