import numpy as np

# ── SGD (Stochastic Gradient Descent) ────────────────────────────────────────

class SGD:
    """
    Otimizador SGD simples.
    Regra de atualização: w = w - lr * grad
    """

    def __init__(self, learning_rate=0.01):
        # Taxa de aprendizado: controla o tamanho do passo na direção do gradiente negativo
        self.learning_rate = learning_rate

    def update(self, weights, gradients):
        # Subtrai o gradiente escalado pela lr dos pesos atuais
        # (descida do gradiente: move na direção que reduz a loss)
        return weights - self.learning_rate * gradients


# ── SGD com Momentum ──────────────────────────────────────────────────────────

class SGDMomentum:
    """
    SGD com momentum: acumula uma média exponencial dos gradientes passados
    para suavizar as atualizações e acelerar a convergência.
    v_t = momentum * v_{t-1} + lr * grad
    w   = w - v_t
    """

    def __init__(self, learning_rate=0.01, momentum=0.9):
        # Taxa de aprendizado
        self.learning_rate = learning_rate
        # Fator de decaimento do momento (quanto do gradiente anterior é mantido)
        self.momentum = momentum
        # Dicionário que guarda a velocidade de cada parâmetro entre os steps
        self.velocities = {}

    def update(self, weights, gradients, param_id=None):
        # Recupera velocidade anterior (ou inicializa com zeros na primeira chamada)
        v = self.velocities.get(param_id, np.zeros_like(weights))
        # Atualiza velocidade: decai a anterior e soma contribuição do gradiente atual
        v = self.momentum * v + self.learning_rate * gradients
        # Salva a velocidade para o próximo step
        self.velocities[param_id] = v
        # Aplica a atualização de pesos
        return weights - v
