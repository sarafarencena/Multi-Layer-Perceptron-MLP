import numpy as np

# ── ReLU ─────────────────────────────────────────────────────────────────────

def relu(x):
    # Retorna 0 para valores negativos, mantém positivos: f(x) = max(0, x)
    return np.maximum(0, x)

def relu_derivative(x):
    # Derivada da ReLU: 1 onde x > 0, 0 em qualquer outro ponto
    # Usada no backprop para "passar" ou "bloquear" o gradiente
    return (x > 0).astype(float)

# ── Sigmoid ───────────────────────────────────────────────────────────────────

def sigmoid(x):
    # f(x) = 1 / (1 + e^-x)  — mapeia qualquer real para (0, 1)
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_derivative(x):
    # f'(x) = f(x) * (1 - f(x))  — derivada expressa em termos da própria sigmoid
    s = sigmoid(x)
    return s * (1.0 - s)

# ── Softmax ───────────────────────────────────────────────────────────────────

def softmax(x):
    # Subtrai o máximo de cada linha antes de exponenciar para evitar overflow numérico
    # (e^(x - max) não muda a distribuição de probabilidade, mas evita inf)
    shifted = x - np.max(x, axis=1, keepdims=True)  # estabilização numérica
    exp_x = np.exp(shifted)                           # exponencial estabilizada
    # Normaliza dividindo pela soma das exponenciais de cada amostra (linha)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)
