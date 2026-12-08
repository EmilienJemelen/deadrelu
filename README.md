[![PyPI](https://img.shields.io/pypi/v/deadrelu)](https://pypi.org/project/deadrelu/)

User-friendly tools to **locate and assess the impact of dead ReLU** in PyTorch networks, i.e. neurons that never activate over a dataset: where they are, how many weights they make useless, and whether a network retrained without them keeps its performance.

| Notebook | Content |
|---|---|
| `cifar10.ipynb` | Dead neurons of SmallCNN, trained from scratch on CIFAR-10 cats vs. dogs |
| `mammo.ipynb` | Dead channels of ResNet-50, fine-tuned from ImageNet on RSNA screening mammography (cancer vs. no cancer) |
| `pruning_cifar.ipynb` | SmallCNN retrained without its dead channels |
| `pruning_mammo.ipynb` | ResNet-50 retrained without its dead channels |

## Setup

```bash
pip install torch torchvision torchview graphviz matplotlib pillow numpy pandas tqdm kaggle
pip install -e .
```

`pip install -e .` installs the `deadrelu` package from `src/` in editable mode: the notebooks import it like any installed package, and changes to `src/deadrelu/` apply without reinstalling.

Graphviz must also be installed on the system (`apt install graphviz` / `brew install graphviz`).

- **CIFAR-10** downloads automatically.
- **RSNA** downloads on first use into `data/rsna` with the Kaggle API: it needs Kaggle credentials and the rules of the `rsna-breast-cancer-detection` competition accepted.
- **Weights** of both models are in `models_weights/`, `load_cnn` and `load_resnet`.

## Dead-neuron visualization

The visualization is published as the **`deadrelu`** package (`src/deadrelu/`, its PyPI page: `PYPI_README.md`): `pip install deadrelu`, then `from deadrelu import visualization`. The notebooks use the version in `src/`, installed with `pip install -e .` (Setup).

```python
%run python/imports.py
cnn = load_cnn(weights="models_weights/smallcnn.pth")
visualization(cnn, get_cifar_10(), with_activation=True, channel_perc=1)
```

**`visualization(model, data_loader)` works with any standard PyTorch model and its DataLoader, with no change to the model and no code to write.** It finds the model's ReLUs itself, runs the data through the model, and draws its architecture locally ([torchview](https://github.com/mert-kurttutan/torchview), no API), each measured layer annotated with its number and % of dead units, in an interactive view. It only measures the model as it is: nothing is dropped or retrained (that is the pruning study below).

A unit is dead if its ReLU output is never positive. The ReLUs are found with one forward pass of an image:

- **ReLU modules** (`nn.ReLU`, `nn.ReLU6`, as in torchvision's ResNet, VGG, MobileNet): read at their output.
- **Functional ReLUs** (`F.relu`, `torch.relu`, `x.relu()`, which cannot be hooked, as in SmallCNN): read at the output of the layer that feeds them, the same answer since a ReLU's output is positive exactly when its input is. A ReLU fed by a tensor operation rather than a layer (`F.relu(conv(x) + x)`) cannot be read: it is listed, not measured.

Layers not followed by a ReLU, such as the logits, are not measured. Other activations (GELU, sigmoid...) are not covered: no unit is ever exactly 0.

Main options:

- `target_layers`: to choose the measured layers by type instead, e.g. `(nn.ReLU,)`: each must be a ReLU or go straight into one.
- `channel_perc`: what is counted.
  - A number p in (0, 1], default 1: **channels**. A channel is dead if it is never positive, at any position, on at least a fraction p of the images (with 1: on every image).
  - `None`: **single neurons** (each output position of each channel), dead if never positive on any image.
- `exclude_from_dead_check`: layers measured but not counted, e.g. the logits when `target_layers` includes `nn.Linear`: zeroing them would make every weight count as dead.
- `save_path`: `.html` for the interactive view, `.svg`, `.pdf` or `.png` for the static graph.

## Pruning study

`python/pruning_experiment.py` retrains a network with its dead channels dropped and, as a control, with as many random channels per layer dropped. Retraining is done 10 times (10 seeds).

Terminology:
- **Dead at threshold x**: silent on at least x% of the validation images in at least half of the baseline runs. NB: a threshold that would make the output constant (e.g. 100% of dead channels in the last fully connected layer) is skipped, along with every lower one.
- **Dropping a channel**: zeroing it at the output of its ReLU at every forward pass.
- **Score**: test AUC at the epoch with the lowest validation loss.

| | ResNet-50 on RSNA | SmallCNN on CIFAR-10 |
|---|---|---|
| Run | `python python/pruning_experiment.py --task mammo` | `python python/pruning_experiment.py --task cifar` (about 30 min on a GPU) |
| Results | `results/pruning` | `results/pruning_cifar` |
| Training | from ImageNet weights, as in `mammo.py`: weighted BCE, 20 epochs | from scratch, as in `cnn.py`: Adam, LR 1e-4, cross-entropy, 60 epochs |
| Channels | every ReLU output | outputs of `conv1`, `conv2`, `fc1` |

## Code

| File | Content |
|---|---|
| `src/deadrelu/core.py` | `visualization()`: ReLU detection, dead-unit measure |
| `src/deadrelu/drawing.py`, `viewer.py`, `viewer.html` | annotated architecture graph and its interactive view |
| `pyproject.toml`, `PYPI_README.md`, `LICENSE` | packaging of `deadrelu` |
| `python/dead_weights.py` | `count_dead_weights()`: the weights made useless by dropped channels, for the pruning study |
| `python/cnn.py` | SmallCNN, CIFAR-10 loading, training |
| `python/mammo.py` | ResNet-50 on RSNA: download, fine-tuning |
| `python/pruning_experiment.py` | pruning study: runs, tables, figures |
| `python/imports*.py` | run at the top of each notebook |
