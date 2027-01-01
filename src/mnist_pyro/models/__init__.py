"""モデル定義。"""

from mnist_pyro.models.bnn import BayesianMNISTNet, predict_bnn
from mnist_pyro.models.cnn import MNISTCNN

__all__ = ["MNISTCNN", "BayesianMNISTNet", "predict_bnn"]
