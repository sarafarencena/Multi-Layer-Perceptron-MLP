# Pacote mlp: expõe as classes e funções principais do projeto
from mlp.network import MLP
from mlp.activations import relu, relu_derivative, softmax
from mlp.losses import cross_entropy, cross_entropy_derivative
from mlp.optimizers import SGD
