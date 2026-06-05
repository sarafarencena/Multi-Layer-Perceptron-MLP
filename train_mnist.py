"""
Script de treinamento do MLP no MNIST.
Executa os dois experimentos e salva os resultados em results/.
"""

import numpy as np
import sys, os, json
import matplotlib
matplotlib.use('Agg')  # backend sem display (para ambientes sem GUI)
import matplotlib.pyplot as plt

# Adiciona a raiz do projeto ao path
sys.path.insert(0, os.path.dirname(__file__))

from mlp.network import MLP
from sklearn.datasets import fetch_openml
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

os.makedirs('results', exist_ok=True)  # garante que o diretório existe

# ── Carregamento do MNIST ─────────────────────────────────────────────────────

print('Carregando MNIST via sklearn...')
mnist  = fetch_openml('mnist_784', version=1, as_frame=False)

# Normaliza pixels para [0, 1] — valor padrão MNIST é 0–255
X_all  = mnist.data.astype(np.float32) / 255.0
y_all  = mnist.target.astype(int)  # rótulos como inteiros

# Divisão padrão MNIST: 60k treino, 10k teste (os dados já vêm nessa ordem)
X_train, X_test       = X_all[:60000],  X_all[60000:]
y_train_raw, y_test_raw = y_all[:60000], y_all[60000:]

def one_hot(labels, n_classes=10):
    """Converte vetor de inteiros para matriz one-hot."""
    oh = np.zeros((labels.shape[0], n_classes))  # inicializa com zeros
    oh[np.arange(labels.shape[0]), labels] = 1.0  # marca a classe correta
    return oh

y_train = one_hot(y_train_raw)
y_test  = one_hot(y_test_raw)

print(f'Treino: {X_train.shape} | Teste: {X_test.shape}')

# ── Experimento 1: 784 → 256 → 128 → 10, lr=0.1 ─────────────────────────────

print('\n=== Experimento 1: 784->256->128->10, lr=0.1, 30 épocas ===')
mlp1  = MLP(layer_sizes=[784, 256, 128, 10], seed=42)
hist1 = mlp1.train(
    X_train, y_train,
    epochs=30, batch_size=64, learning_rate=0.1,
    X_val=X_test, y_val=y_test, verbose=True
)
test_acc1 = float(np.mean(mlp1.predict(X_test) == y_test_raw))
print(f'Acurácia Exp1 no teste: {test_acc1:.4f}')

# ── Experimento 2: 784 → 512 → 256 → 10, lr=0.05 ────────────────────────────

print('\n=== Experimento 2: 784->512->256->10, lr=0.05, 30 épocas ===')
mlp2  = MLP(layer_sizes=[784, 512, 256, 10], seed=42)
hist2 = mlp2.train(
    X_train, y_train,
    epochs=30, batch_size=64, learning_rate=0.05,
    X_val=X_test, y_val=y_test, verbose=True
)
test_acc2 = float(np.mean(mlp2.predict(X_test) == y_test_raw))
print(f'Acurácia Exp2 no teste: {test_acc2:.4f}')

# ── Salva histórico em JSON para uso posterior ────────────────────────────────

results = {
    'exp1': {'history': {k: [float(v) for v in vals] for k, vals in hist1.items()},
             'test_accuracy': test_acc1},
    'exp2': {'history': {k: [float(v) for v in vals] for k, vals in hist2.items()},
             'test_accuracy': test_acc2},
}
with open('results/results.json', 'w') as f:
    json.dump(results, f, indent=2)
print('\nResultados salvos em results/results.json')

# ── Plot Experimento 1: loss e acurácia ───────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(hist1['loss'],     label='Treino')
axes[0].plot(hist1['val_loss'], label='Validação')
axes[0].set_title('Experimento 1 — Loss')
axes[0].set_xlabel('Época'); axes[0].set_ylabel('Cross-Entropy')
axes[0].legend(); axes[0].grid(True)

axes[1].plot(hist1['accuracy'],     label='Treino')
axes[1].plot(hist1['val_accuracy'], label='Validação')
axes[1].set_title('Experimento 1 — Acurácia')
axes[1].set_xlabel('Época'); axes[1].set_ylabel('Acurácia')
axes[1].legend(); axes[1].grid(True)

plt.tight_layout()
plt.savefig('results/exp1_curvas.png', dpi=120)
plt.close()

# ── Plot comparativo: Exp1 vs Exp2 ────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(hist1['val_loss'], label=f'Exp1 (256-128, lr=0.1)  → {test_acc1:.4f}')
axes[0].plot(hist2['val_loss'], label=f'Exp2 (512-256, lr=0.05) → {test_acc2:.4f}')
axes[0].set_title('Comparativo — Val Loss')
axes[0].set_xlabel('Época'); axes[0].legend(); axes[0].grid(True)

axes[1].plot(hist1['val_accuracy'], label=f'Exp1 (256-128, lr=0.1)  → {test_acc1:.4f}')
axes[1].plot(hist2['val_accuracy'], label=f'Exp2 (512-256, lr=0.05) → {test_acc2:.4f}')
axes[1].set_title('Comparativo — Val Accuracy')
axes[1].set_xlabel('Época'); axes[1].legend(); axes[1].grid(True)

plt.tight_layout()
plt.savefig('results/comparativo_exps.png', dpi=120)
plt.close()

# ── Matriz de confusão do melhor modelo ──────────────────────────────────────

best_model = mlp1 if test_acc1 >= test_acc2 else mlp2
best_preds = best_model.predict(X_test)

cm   = confusion_matrix(y_test_raw, best_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.arange(10))

fig, ax = plt.subplots(figsize=(8, 8))
disp.plot(ax=ax, cmap='Blues', colorbar=False)
plt.title(f'Matriz de Confusão — Melhor Modelo (acc={max(test_acc1,test_acc2):.4f})')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=120)
plt.close()

print('\nPlots salvos em results/')
print(f'\n=== RESUMO ===')
print(f'Exp 1 (256-128, lr=0.1):  {test_acc1:.4f}')
print(f'Exp 2 (512-256, lr=0.05): {test_acc2:.4f}')
print(f'Meta (≥0.92): {"ATINGIDA" if max(test_acc1, test_acc2) >= 0.92 else "NÃO atingida"}')
