import sys
sys.path.insert(0, 'python')  # so Python can find the modules below

from IPython.display import display

from pruning_experiment import (
    dropped_table,
    paired_differences,
    plot_learning_curves,
    plot_tradeoff,
    summarize,
    threshold_table,
    thresholds_done,
)
