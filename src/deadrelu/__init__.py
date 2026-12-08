"""Dead ReLU neurons of any PyTorch model over a DataLoader, drawn on its architecture graph."""

from .core import find_relu_sites, visualization

__version__ = "0.1.1"
__all__ = ["visualization", "find_relu_sites"]
