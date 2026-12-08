# cnn-activations

Research code on **dead ReLU neurons** in convolutional networks, i.e. neurons that never activate over a whole dataset: where they are, how many weights they make useless, and whether a network retrained without them keeps its performance.

| Notebook | Content |
|---|---|
| `cifar10.ipynb` | Dead neurons of SmallCNN, trained from scratch on CIFAR-10 cats vs. dogs |
| `mammo.ipynb` | Dead channels of ResNet-50, fine-tuned from ImageNet on RSNA screening mammography (cancer vs. no cancer) |
| `pruning_cifar.ipynb` | SmallCNN retrained without its dead channels |
| `pruning_mammo.ipynb` | ResNet-50 retrained without its dead channels |

## Setup

```bash
pip install torch torchvision torchview matplotlib pillow numpy pandas tqdm kaggle
```

Graphviz must also be installed on the system (`apt install graphviz` / `brew install graphviz`).

- **CIFAR-10** downloads automatically.
- **RSNA** downloads on first use into `data/rsna` with the Kaggle API: it needs Kaggle credentials and the rules of the `rsna-breast-cancer-detection` competition accepted.
- **Weights** of both models are in `models_weights/`; `load_cnn` and `load_resnet` train them again if the file is missing.

## Dead-neuron visualization

```python
%run python/imports.py
cnn = load_cnn(weights="models_weights/smallcnn.pth")
visualization(cnn, get_cifar_10(), with_activation=True, channel_perc=1)
```

`visualization(model, data_loader)` runs the data through any PyTorch model and draws its architecture ([torchview](https://github.com/mert-kurttutan/torchview)), each measured layer annotated with its number and % of dead units. The view is interactive: drag to pan, Ctrl+wheel to zoom, search a layer or block (`layer3.2`), and click a bar of the dead-rate strip to jump to its layer.

Main options:

- `channel_perc`: a channel is dead if silent on at least this fraction of the images (`None`: count single neurons). The totals then also give the **dead weights**, the parameters that no longer affect the output once the dead channels are zeroed, found for any architecture by `count_dead_weights()`.
- `target_layers`: the layer types measured, `(nn.Conv2d, nn.Linear)` by default, `(nn.ReLU,)` for ResNet.
- `exclude_from_dead_check`: output layers such as the logits, which would otherwise make every weight count as dead.
- `save_path`: `.html` for the interactive view, `.svg`, `.pdf` or `.png` for the static graph.

## Pruning study

`python/pruning_experiment.py` retrains a network with its dead channels dropped and, as a control, with as many random channels per layer dropped, 10 seeds each.

- **Dead at threshold x**: silent on at least x% of the validation images in at least half of the baseline runs. A threshold that would make the output constant is skipped, along with every lower one.
- **Dropping a channel**: zeroing it at the output of its ReLU at every forward pass. All runs of a task start from the same weights, so a channel index names the same channel in every run.
- **Score**: test AUC at the epoch with the lowest validation loss.

| | ResNet-50 on RSNA | SmallCNN on CIFAR-10 |
|---|---|---|
| Run | `python python/pruning_experiment.py --task mammo` | `python python/pruning_experiment.py --task cifar` (about 30 min on a GPU) |
| Results | `results/pruning` | `results/pruning_cifar` |
| Training | from ImageNet weights, as in `mammo.py`: weighted BCE, 20 epochs | from scratch, as in `cnn.py`: Adam, LR 1e-4, cross-entropy, 60 epochs |
| Channels | every ReLU output | outputs of `conv1`, `conv2`, `fc1` |

Runs are saved as JSON, so an interrupted experiment resumes where it stopped. Each notebook shows the weights removed at each threshold, the test AUC against the % of weights removed (dead and random arms next to the baseline), where the dropped channels are, and the learning curves at the threshold that removes the most weights.

## Code

| File | Content |
|---|---|
| `python/viz_utils.py` | `visualization()`, dead-unit measure, `count_dead_weights()` |
| `python/graph_drawing.py`, `graph_viewer.py`, `graph_viewer.html` | annotated architecture graph and its interactive view |
| `python/cnn.py` | SmallCNN, CIFAR-10 loading, training |
| `python/mammo.py` | ResNet-50 on RSNA: download, fine-tuning |
| `python/pruning_experiment.py` | pruning study: runs, tables, figures |
| `python/imports*.py` | run at the top of each notebook |
