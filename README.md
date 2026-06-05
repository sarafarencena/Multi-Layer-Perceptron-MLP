# MLP do Zero — MNIST

Implementação de um Multi-Layer Perceptron (MLP) **sem frameworks de deep learning**, usando apenas NumPy. O objetivo é classificar os dígitos manuscritos do MNIST com acurácia mínima de 92%, entendendo cada etapa do processo em vez de simplesmente chamar uma biblioteca pronta.

---

## Como Rodar

```bash
# instalar dependências
pip install -r requirements.txt

# executar o treinamento completo (gera os plots em results/)
python train_mnist.py

# ou explorar os experimentos de forma interativa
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

Foram realizados dois experimentos com arquiteturas diferentes para comparação. Em ambos a estrutura é a mesma: uma camada de entrada com 784 neurônios (um por pixel da imagem 28×28), duas camadas ocultas com ReLU e uma camada de saída com dez neurônios e ativação softmax, correspondendo às dez classes de dígitos.

**Experimento 1** usa camadas ocultas de 256 e 128 neurônios com learning rate 0,1. **Experimento 2** usa camadas de 512 e 256 neurônios com learning rate 0,05. Ambos treinam por 30 épocas com mini-batches de 64 amostras.

**Por que ReLU nas camadas ocultas?** A alternativa clássica, a Sigmoid, satura para valores muito positivos ou muito negativos: sua derivada se aproxima de zero nessas regiões, o que faz o gradiente "desaparecer" ao ser multiplicado ao longo de várias camadas. A ReLU tem derivada constante igual a 1 para qualquer entrada positiva, então o gradiente passa sem atenuação pelas camadas ativas. Isso torna o treinamento de redes mais profundas viável.

**Por que He initialization?** Os pesos são inicializados com uma distribuição gaussiana escalada por `sqrt(2 / fan_in)`. Inicializar tudo com zero cria o problema da simetria: todos os neurônios de uma camada recebem o mesmo gradiente e evoluem de forma idêntica, tornando as camadas ocultas redundantes independente do tamanho. A escala He garante que a variância do sinal se mantenha estável ao longo das camadas com ReLU, evitando tanto a explosão quanto a extinção dos gradientes.

**Por que softmax + cross-entropy na saída?** A softmax converte os logits da última camada em uma distribuição de probabilidade, e a cross-entropy mede o quão distante essa distribuição está da resposta correta. A combinação das duas tem uma propriedade conveniente: a derivada conjunta simplifica para `(y_pred - y_true) / n`, que é numericamente estável e matematicamente exata, sem precisar calcular a jacobiana completa da softmax.

**Por que mini-batches de 64?** Processar uma amostra por vez torna o gradiente muito ruidoso. Processar o dataset inteiro por vez é mais estável, mas computacionalmente proibitivo e tende a convergir para mínimos locais mais afiados. Mini-batches de 32 a 128 são um equilíbrio estabelecido empiricamente: gradiente estável o suficiente para convergir, com variância suficiente para escapar de mínimos locais ruins.

---

## Verificação dos Gradientes

Antes de treinar no MNIST, foi feita uma verificação numérica dos gradientes para confirmar que o backpropagation está matematicamente correto. A ideia é comparar o gradiente calculado analiticamente pela rede com uma aproximação numérica obtida pela diferença central:

```
grad_numérico ≈ (f(x + ε) - f(x - ε)) / 2ε
```

Para cada peso amostrado aleatoriamente, perturbamos seu valor em ε = 1e-5, calculamos a diferença de loss e comparamos com o que o backprop retorna. Se a diferença relativa for menor que 1e-5, os gradientes estão corretos.

A diferença relativa máxima encontrada foi de **5,68 × 10⁻¹⁰**, bem abaixo do threshold de 1 × 10⁻⁵. Esse resultado confirma que a implementação do backpropagation está correta antes mesmo de qualquer treinamento no MNIST.

---

## Resultados

Ambos os experimentos superaram a meta de 92%, conforme a tabela abaixo.

| Experimento | Arquitetura | LR   | Épocas | Acurácia no teste |
|-------------|-------------|------|--------|-------------------|
| Exp 1       | 256 e 128   | 0,10 | 30     | **98,08%**        |
| Exp 2       | 512 e 256   | 0,05 | 30     | **98,20%**        |

### Curvas de Treinamento — Experimento 1

O gráfico abaixo mostra como a loss e a acurácia evoluem ao longo das épocas. No lado esquerdo, a queda da loss indica que o modelo está aprendendo. No lado direito, a acurácia mostra a proporção de acertos acumulada. O comportamento das curvas de treino e validação juntas revela se há overfitting.

![Curvas Exp1](results/exp1_curvas.png)

O que se observa é uma queda rápida e acentuada da loss nas primeiras dez épocas, seguida de uma estabilização. A loss de treino continua caindo além disso, chegando a 0,001 na época 30, enquanto a loss de validação para de cair em torno de 0,07. Esse comportamento é overfitting: a rede começa a memorizar os dados de treino em vez de generalizar. A acurácia de validação, contudo, estabiliza em 98%, o que ainda é um resultado excelente para o objetivo da tarefa.

### Comparativo entre Experimentos

Os dois experimentos diferem em tamanho de rede e taxa de aprendizado. O gráfico abaixo compara diretamente suas curvas de validação para entender qual estratégia converge melhor.

![Comparativo](results/comparativo_exps.png)

O Experimento 1 converge mais rápido por ter learning rate maior: já na época 5 alcança 97,59% de acurácia de validação. O Experimento 2, com learning rate menor e rede maior, começa mais devagar (96,35% na época 5) mas eventualmente ultrapassa o Exp 1, terminando com 98,20%. O comportamento sugere que a rede maior tem mais capacidade de representação, mas precisa de passos menores para explorar bem o espaço de pesos.

### Matriz de Confusão

A matriz de confusão mostra exatamente onde o modelo erra, cruzando a classe real (eixo vertical) com a classe predita (eixo horizontal). Elementos fora da diagonal principal representam erros de classificação.

![Matriz de Confusão](results/confusion_matrix.png)

Os principais erros ocorrem em pares que se assemelham visualmente: 4 e 9 compartilham uma estrutura fechada no topo, o que os torna difíceis de distinguir com base apenas em pixels individuais. Os dígitos 3, 5 e 8 têm curvas similares na região inferior, e o 7 frequentemente é confundido com o 1 por sua haste dominante. Esses erros fazem sentido perceptualmente e coincidem com os mesmos pares que causam dificuldade em humanos ao ler escrita manuscrita.

---

## Decisões e Dificuldades

### TensorFlow deu segfault ao carregar o MNIST

O plano original era usar `tensorflow.keras.datasets.mnist` apenas para carregar os dados. Após a instalação, o processo encerrava com `Aborted (core dumped)` e a seguinte mensagem:

```
terminate called after throwing an instance of 'std::system_error'
  what():  Invalid argument
```

O erro era causado por incompatibilidade de threading do TensorFlow com o kernel `6.17.0-29-generic`. A solução foi substituir pelo `sklearn.datasets.fetch_openml('mnist_784')`, que carrega os mesmos dados sem qualquer dependência de GPU ou inicialização de threads avançada. O aprendizado aqui foi prático: usar TensorFlow apenas como carregador de dados é overkill e cria uma dependência pesada sem necessidade.

### O problema da simetria com pesos zero

Antes de decidir pela inicialização He, considerei inicializar todos os pesos com zero por simplicidade. Com pesos zero, todos os neurônios de uma mesma camada calculam a mesma pré-ativação, produzem a mesma saída e recebem o mesmo gradiente. Eles evoluem de forma idêntica ao longo de todo o treinamento, tornando a camada oculta equivalente a um único neurônio independente de quantos forem declarados. A rede perde completamente sua capacidade de aprender representações diversas. A inicialização He resolve isso garantindo que cada neurônio comece com pesos levemente diferentes, quebrando a simetria desde a primeira época.

### Overfitting sem regularização

A partir das épocas 10 a 15, a loss de treino continuou caindo enquanto a de validação estabilizou. A acurácia de treino chegou a 100% na época 20, enquanto a de validação ficou em 98%. Esse é o sinal clássico de overfitting: o modelo começa a memorizar padrões específicos dos dados de treino que não generalizam para dados novos. Como a acurácia de validação de 98% já supera a meta, o problema não compromete o objetivo, mas numa aplicação real exigiria regularização por dropout ou L2 para ser controlado.

### A derivada combinada softmax e cross-entropy

A decisão técnica mais relevante foi calcular o gradiente da camada de saída corretamente. A softmax tem uma jacobiana, ou seja, cada saída depende de todos os logits de entrada, o que tornaria a derivada uma matriz por neurônio. Separar os cálculos de softmax e cross-entropy levaria a uma implementação propensa a erros numéricos. A solução foi usar a simplificação algébrica que acontece quando as duas são combinadas: a derivada da loss em relação ao logit de entrada simplifica exatamente para `(y_pred - y_true) / n`. O gradient check confirmou que essa simplificação é matematicamente exata.

### Se fosse refazer do zero

Começaria adicionando suporte a dropout desde a primeira versão da rede, já que o overfitting ficou evidente logo nas primeiras épocas de treinamento e teria sido muito mais instrutivo ver o efeito da regularização diretamente nas curvas. Também implementaria learning rate decay, pois manter a mesma taxa de aprendizado do início ao fim é uma limitação clara: nas épocas iniciais é útil dar passos grandes, mas nas últimas épocas o modelo precisaria de passos menores para refinar os pesos sem oscilar. Por fim, teria medido e registrado o tempo de treinamento por época desde o início, o que teria ajudado a identificar mais cedo que o gargalo principal era o cálculo de acurácia no dataset completo após cada época, e não as atualizações de peso em si.

---

## Conclusão

A meta de 98% de acurácia no conjunto de teste foi atingida com uma implementação que usa apenas NumPy: sem convoluções, sem autodiferenciação automática e sem qualquer abstração de framework. Isso coloca o resultado numa faixa comparável à precisão humana no MNIST, que gira em torno de 98 a 99%.

O que essa atividade demonstra não é só que o MLP funciona, mas como ele funciona. Cada multiplicação matricial no forward pass tem um papel específico. Cada delta propagado no backward é a consequência direta da regra da cadeia aplicada camada por camada. A escolha de ReLU sobre Sigmoid, a necessidade de inicialização He, o comportamento do overfitting nas curvas de loss, todos esses fenômenos deixam de ser conceitos abstratos e passam a ter uma correspondência direta com linhas de código que podem ser lidas, modificadas e quebradas para ver o efeito.

O principal limite da arquitetura usada é não aproveitar a estrutura espacial das imagens. O MLP trata cada pixel de forma independente, sem considerar que pixels vizinhos tendem a formar bordas, texturas e formas. Redes convolucionais (CNNs) exploram exatamente essa estrutura, o que explica por que elas atingem acima de 99,7% no MNIST enquanto um MLP simples estabiliza em torno de 98%.
