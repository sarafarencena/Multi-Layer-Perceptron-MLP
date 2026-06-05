# MLP do Zero — MNIST

Implementação de um Multi-Layer Perceptron (MLP) **sem frameworks de deep learning**, usando apenas NumPy. O objetivo é classificar os dígitos manuscritos do MNIST com acurácia ≥ 92%.

---

## Como Rodar

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Rodar o treinamento completo (gera plots em results/)
python train_mnist.py

# 3. Ou explorar os experimentos interativamente
jupyter notebook notebooks/experimentos.ipynb
```

---

## Estrutura do Repositório

```
.
├── README.md
├── train_mnist.py         ← script de treinamento standalone
├── mlp/
│   ├── __init__.py        ← expõe APIs do pacote
│   ├── network.py         ← MLP (forward, backward, train)
│   ├── activations.py     ← ReLU, sigmoid, softmax e derivadas
│   ├── losses.py          ← cross-entropy e derivada combinada
│   └── optimizers.py      ← SGD e SGD com momentum
├── notebooks/
│   └── experimentos.ipynb ← XOR, gradient check, 2 experimentos MNIST
├── results/               ← plots e JSON com métricas
└── requirements.txt
```

---

## Arquitetura Escolhida

**Experimento 1 (arquitetura base):**
- Camadas: 784 → 256 → 128 → 10
- Ativações: ReLU nas ocultas, Softmax na saída
- Otimizador: SGD, learning rate = 0.1
- Batch size: 64, Épocas: 30

**Experimento 2 (rede maior, lr menor):**
- Camadas: 784 → 512 → 256 → 10
- Ativações: ReLU nas ocultas, Softmax na saída
- Otimizador: SGD, learning rate = 0.05
- Batch size: 64, Épocas: 30

**Por que essas escolhas:**
- **ReLU** foi preferida à Sigmoid nas camadas ocultas porque não sofre de vanishing gradient nas regiões ativas (derivada constante = 1 para x > 0). A Sigmoid satura em valores extremos e empurra o gradiente a zero, travando o aprendizado das camadas mais profundas.
- **He initialization** foi usada porque é matematicamente derivada para ReLU: `std = sqrt(2/fan_in)`. Inicializar com zero causa o problema de simetria — todos os neurônios recebem o mesmo gradiente e aprendem exatamente a mesma coisa.
- **Mini-batches de 64** são um trade-off clássico: grandes o suficiente para estimar o gradiente com estabilidade, pequenos o suficiente para manter variância que ajuda a escapar de mínimos locais.
- **Softmax + cross-entropy** na saída: a derivada combinada simplifica para `(y_pred - y_true) / n`, que é numericamente estável e matematicamente exata.

---

## Resultados

| Experimento | Arquitetura  | LR   | Épocas | Acurácia Teste |
|-------------|--------------|------|--------|----------------|
| Exp 1       | 256 → 128    | 0.10 | 30     | **98.08%**     |
| Exp 2       | 512 → 256    | 0.05 | 30     | **98.20%**     |

**Meta (≥ 92%): ATINGIDA em ambos os experimentos.**

### Curvas de Treinamento — Experimento 1

![Curvas Exp1](results/exp1_curvas.png)

### Comparativo entre Experimentos

![Comparativo](results/comparativo_exps.png)

### Matriz de Confusão (Exp 2, melhor modelo)

![Matriz de Confusão](results/confusion_matrix.png)

**Análise da matriz de confusão:** Os principais erros de classificação ocorrem entre pares que se assemelham visualmente:
- 4 ↔ 9: ambos têm hastes verticais fechadas no topo
- 3 ↔ 5 e 3 ↔ 8: curvas similares
- 7 ↔ 1: haste vertical dominante

**Sinal de overfitting:** A partir da época 10, a loss de treino continua caindo (chegando a 0.001) enquanto a loss de validação estabiliza em ~0.07. Isso indica que a rede está memorizando os dados de treino. Para um projeto maior, regularização (dropout, L2) seria indicada.

---

## Decisões e Dificuldades

### Problema 1 — TensorFlow dá segfault ao carregar MNIST

**O que aconteceu:** O plano original era usar `tensorflow.keras.datasets.mnist` para carregar os dados. Após instalar o TensorFlow com sucesso, ao executar, o processo encerrou com `Aborted (core dumped)` e mensagem `std::system_error: Invalid argument`. Erro causado por incompatibilidade de threading do TensorFlow com o kernel `6.17.0-29-generic`.

**O erro apareceu assim:**
```
terminate called after throwing an instance of 'std::system_error'
  what():  Invalid argument
Aborted (core dumped)
```

**Como foi resolvido:** Substituído por `sklearn.datasets.fetch_openml('mnist_784')`, que carrega os mesmos dados sem dependências de GPU ou threading avançado. O notebook e os scripts foram atualizados para refletir isso.

**O que aprendi:** Dependências de dados devem ser testadas isoladamente e cedo. Um carregador alternativo leve é preferível a TensorFlow apenas para buscar dados.

---

### Problema 2 — Inicialização de pesos com zero: o problema da simetria

**O que aconteceu (investigado antes de implementar):** Antes de decidir pela inicialização He, considerei usar zeros para simplificar. Com todos os pesos iguais a zero, todos os neurônios de cada camada recebem exatamente o mesmo gradiente e evoluem de forma idêntica — a rede efetivamente se comporta como se tivesse um único neurônio por camada.

**Como foi resolvido (preventivamente):** Adotada a inicialização He desde o início: `W = randn(fan_in, fan_out) * sqrt(2/fan_in)`. Os biases são inicializados em zero, pois a assimetria necessária vem apenas dos pesos.

**Por que funciona:** A escala `sqrt(2/fan_in)` garante que a variância dos gradientes seja preservada ao longo das camadas com ReLU, evitando tanto explosão quanto extinção de gradientes.

---

### Problema 3 — Overfitting sem regularização

**O que aconteceu:** A partir da época 10-15, a loss de treino continuou caindo (chegando a 0.001 na época 30) enquanto a loss de validação estabilizou em ~0.065-0.070. A acurácia de treino chegou a 100% enquanto a de validação ficou em ~98%. Isso é overfitting clássico: a rede está memorizando os dados de treino em vez de generalizar.

**O que foi feito:** A acurácia de validação ainda é excelente (98%) e supera a meta de 92%, então o problema não prejudica o objetivo. Para melhorar, seria necessário adicionar dropout entre as camadas ocultas ou regularização L2 nos pesos.

**O que aprendi:** Monitorar a divergência entre loss de treino e validação é essencial. A loss de treino próxima de zero não é necessariamente boa — pode indicar memorização.

---

### Problema 4 — Derivada combinada softmax + cross-entropy

**Decisão técnica mais difícil:** Calcular a derivada da camada de saída corretamente.

A derivada da cross-entropy em relação à saída da softmax envolve a jacobiana da softmax (que é uma matriz, não um vetor), tornando a implementação direta complexa. A solução foi usar a simplificação matemática que acontece quando softmax e cross-entropy são combinados:

```
dL/dz = y_pred - y_true   (dividido por n para normalizar pelo batch)
```

Isso é matematicamente exato — não é uma aproximação. A verificação numérica dos gradientes confirmou a correção: diferença relativa máxima de **5.68×10⁻¹⁰** (muito abaixo do threshold de 1×10⁻⁵).

---

### Se fosse refazer do zero

1. Adicionaria dropout desde o início para controlar o overfitting
2. Implementaria learning rate scheduling (decay ao longo das épocas)
3. Testaria SGD com momentum desde o início — converge mais rápido que SGD puro
4. Mediria tempo de treinamento por época para identificar gargalos de performance

---

## Verificação dos Gradientes

O gradient check numérico comparou os gradientes analíticos (backprop) com aproximações numéricas `(f(x+ε) - f(x-ε)) / 2ε`:

- **Diferença relativa máxima encontrada:** 5.68×10⁻¹⁰
- **Threshold de aprovação:** < 1×10⁻⁵
- **Resultado:** ✓ Gradientes corretos
