import numpy as np

# ── Cross-Entropy Loss ────────────────────────────────────────────────────────

def cross_entropy(y_true, y_pred):
    """
    Calcula a cross-entropy entre rótulos one-hot e probabilidades preditas.
    L = -mean( sum_j( y_true_j * log(y_pred_j) ) )
    """
    # Clipa as predições para evitar log(0) = -inf (instabilidade numérica)
    y_pred_clipped = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    # Multiplica rótulo verdadeiro pelo log da predição; sum nas classes; média nas amostras
    return -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=1))

def cross_entropy_derivative(y_true, y_pred):
    """
    Gradiente da cross-entropy em relação à entrada do softmax.
    Quando softmax e cross-entropy são combinados, a derivada simplifica para:
        dL/dz = (y_pred - y_true) / n_amostras
    Essa simplificação é matematicamente exata — não é uma aproximação.
    """
    # Número de amostras no batch atual
    n = y_true.shape[0]
    # Subtrai o rótulo verdadeiro da probabilidade predita e normaliza pelo batch
    return (y_pred - y_true) / n
