# deadrelu

Find the **dead ReLUs** of any PyTorch model over a DataLoader, and see them on the model's architecture.

A ReLU unit is dead when its output is never positive over the data: it passes no signal. `deadrelu` runs your DataLoader through the model, counts the dead units of every ReLU, and draws the architecture with each ReLU colored by its dead rate, in an interactive view in Jupyter. The definition of "dead" can be adjusted by the user (e.g. zero-valued at least $x$% of the dataset): default $x$ is 100%.

```python
from deadrelu import visualization

visualization(model, data_loader)
```

No change to the model and no code to write: the ReLUs are found automatically, the hooks are placed and removed for you.

## Install

```bash
pip install deadrelu
```

The drawing needs the [Graphviz](https://graphviz.org/download/) program on the system (`apt install graphviz`, `brew install graphviz`, `conda install graphviz`, or the Windows installer).

## What is measured

`data_loader` yields `(inputs, labels)` batches; the labels are ignored. The ReLUs are found with one forward pass of an input: **ReLU modules** (`nn.ReLU`, `nn.ReLU6`, as in torchvision's ResNet, VGG or MobileNet) are read at their output.

Layers not followed by a ReLU, such as the logits, are not measured. Other activations (GELU, SiLU, sigmoid...) are not covered: their output is almost never exactly 0.

## The visualization

Each measured layer shows its % of dead units. The header gives the totals over the network. Drag to pan, Ctrl+wheel or double-click to zoom, search a layer or block by name (`layer3.2`), click a bar of the dead-rate strip to jump to its layer. Large models are laid out in side-by-side columns for readability.

## Options

| Option | Default | |
|---|---|---|
| `channel_perc` | `1` | A channel is dead if silent on at least this fraction of the inputs (`0.2`: on 20% of them). `None`: count single neurons (each output position of each channel), dead if never positive on any input. |
| `with_activation` | `True` | `False`: draw the architecture only, without measuring. |
| `target_layers` | automatic | Measure these layers instead, e.g. `(nn.ReLU,)`. Each must be a ReLU. Default _automatic_ detects and hooks ReLu. Use if specific layers are used. |
| `exclude_from_dead_check` | `None` | Names of layers measured but not counted, drawn grey. |
| `compact` | `False` | Hide tensor operations other than activations, additions and concatenations. |
| `save_path` | `None` | Also write the view: `.html` (interactive, opens in a browser), `.svg`, `.pdf` or `.png` (static). |
| `interactive` | `True` | `False`: return the static `graphviz.Digraph` instead. |
| `return_results` | `False` | Also return the per-layer counts, as a dict. |
| `device` | the model's | Device of the measurement. |
| `wrap`, `height`, `dpi` | | Column layout, height of the interactive view in pixels, resolution of the static graph. |

## Requirements

Python 3.9+, PyTorch 2.0+, [torchview](https://github.com/mert-kurttutan/torchview) (installed with the package) and the Graphviz program.

## License

MIT
