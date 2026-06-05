# MLP do Zero — MNIST

Implementação de um Multi-Layer Perceptron (MLP) **sem frameworks de deep learning**, usando apenas NumPy. O objetivo é classificar os dígitos manuscritos do MNIST com acurácia ≥ 92%.

---

## Como Rodar

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Executar o notebook de experimentos
jupyter notebook notebooks/experimentos.ipynb
```

---

## Estrutura do Repositório

```
.
├── README.md
├── mlp/
│   ├── __init__.py       ← expõe APIs do pacote
│   ├── network.py        ← MLP (forward, backward, train)
│   ├── activations.py    ← ReLU, sigmoid, softmax e derivadas
│   ├── losses.py         ← cross-entropy e derivada combinada
│   └── optimizers.py     ← SGD e SGD com momentum
├── notebooks/
│   └── experimentos.ipynb
├── results/              ← plots gerados
└── requirements.txt
```

---

## Arquitetura Escolhida

**Experimento 1 (arquitetura base):**
- Camadas: 784 → 256 → 128 → 10
- Ativações: ReLU nas ocultas, Softmax na saída
- Otimizador: SGD, learning rate = 0.1
- Batch size: 64

**Experimento 2 (rede maior, lr menor):**
- Camadas: 784 → 512 → 256 → 10
- Ativações: ReLU nas ocultas, Softmax na saída
- Otimizador: SGD, learning rate = 0.05
- Batch size: 64

**Por que essas escolhas:**
- ReLU foi preferida à Sigmoid nas camadas ocultas porque não sofre de vanishing gradient nas regiões ativas (derivada constante = 1 para x > 0).
- He initialization foi usada porque é matematicamente derivada para ReLU: `std = sqrt(2/fan_in)`.
- Mini-batches de 64 são um trade-off clássico: grandes o suficiente para estimar o gradiente com estabilidade, pequenos o suficiente para manter alguma variância que ajuda a escapar de mínimos locais.

---

## Resultados

*(a ser preenchido após execução completa)*

| Experimento | Arquitetura | LR   | Acurácia Teste |
|-------------|-------------|------|----------------|
| Exp 1       | 256-128     | 0.10 | —              |
| Exp 2       | 512-256     | 0.05 | —              |

---

## Decisões e Dificuldades

### Problema 1 — TensorFlow dá segfault ao carregar MNIST

**O que aconteceu:** O código original usava `tensorflow.keras.datasets.mnist` para carregar os dados. Ao executar localmente, o TensorFlow instalou com sucesso mas ao importar deu `Aborted (core dumped)` com erro `std::system_error: Invalid argument`. Isso é causado por incompatibilidade de threading do TensorFlow com o kernel do sistema (`6.17.0-29-generic`).

**Como foi resolvido:** Substituído o carregamento por `sklearn.datasets.fetch_openml('mnist_784')`, que é mais robusto e não depende de drivers de GPU ou threading avançado. O notebook e os scripts foram atualizados para refletir isso.

**O que aprendi:** Dependências de dados devem ser testadas cedo no processo — um carregador alternativo leve (urllib, sklearn) é preferível a TensorFlow só para buscar dados.

---

### Problema 2 — Inicialização de pesos com zero: simetria dos neurônios

**O que aconteceu (potencial):** Antes de decidir pela inicialização He, cogitei usar zeros para simplificar. Com todos os pesos iguais a zero, todos os neurônios de cada camada recebem exatamente o mesmo gradiente e evoluem de forma idêntica — a rede efetivamente se comporta como se tivesse um único neurônio por camada, sem capacidade de aprender representações distintas.

**Como foi resolvido (preventivamente):** Adotada a inicialização He desde o início: `W = randn(fan_in, fan_out) * sqrt(2/fan_in)`. Isso quebra a simetria e tem variância ideal para ReLU.

---

### Problema 3 — Instabilidade numérica no softmax

**O que aconteceu (potencial):** Sem a estabilização, `exp(x)` pode dar `inf` para valores de x grandes (ex: x=1000 → e^1000 = inf). Isso causa `nan` na divisão e colapso do treinamento.

**Como foi resolvido (preventivamente):** A implementação subtrai o máximo de cada linha antes de exponenciar: `exp(x - max(x))`. Matematicamente isso não muda a distribuição de probabilidade (divisão por e^max cancela numerador e denominador), mas garante que o maior valor que entra no `exp` é 0, e portanto o maior resultado possível é 1.

---

*(Esta seção será atualizada conforme bugs e decisões surgirem durante o desenvolvimento)*
