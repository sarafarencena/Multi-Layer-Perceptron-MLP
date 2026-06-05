import numpy as np
from mlp.activations import relu, relu_derivative, sigmoid, sigmoid_derivative, softmax
from mlp.losses import cross_entropy, cross_entropy_derivative

class MLP:
    """
    Multi-Layer Perceptron implementado do zero com NumPy.
    Suporta número arbitrário de camadas ocultas com ativações configuráveis.
    """

    def __init__(self, layer_sizes, activations=None, seed=42):
        """
        layer_sizes : lista com o número de neurônios em cada camada
                      ex: [784, 256, 128, 10]  → entrada=784, 2 ocultas, saída=10
        activations : lista de strings com a ativação de cada camada
                      se None: ReLU nas ocultas + softmax na saída
        seed        : semente aleatória para reprodutibilidade
        """
        np.random.seed(seed)  # garante reprodutibilidade dos pesos iniciais

        self.layer_sizes = layer_sizes          # tamanhos de cada camada
        self.n_layers = len(layer_sizes) - 1    # número de conjuntos (W, b)

        # ── Inicialização He ──────────────────────────────────────────────────
        # Inicializar todos os pesos com zero causa o problema de simetria:
        # todos os neurônios recebem o mesmo gradiente e aprendem a mesma coisa.
        # He initialization: escala pelo sqrt(2 / fan_in), recomendada para ReLU.
        self.weights = []
        self.biases  = []
        for i in range(self.n_layers):
            fan_in = layer_sizes[i]    # número de entradas do neurônio
            # Pesos com distribuição normal escalada por sqrt(2/fan_in)
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / fan_in)
            # Biases inicializados em zero — OK porque a assimetria vem dos pesos
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

        # ── Ativações por camada ──────────────────────────────────────────────
        if activations is None:
            # Padrão: ReLU nas camadas ocultas, softmax na saída
            self.activations = ['relu'] * (self.n_layers - 1) + ['softmax']
        else:
            self.activations = activations  # usuário pode sobrescrever

        # Mapeamento de string → função de ativação
        self._act_fn = {
            'relu':    relu,
            'sigmoid': sigmoid,
            'softmax': softmax,
        }
        # Mapeamento de string → derivada da ativação (não necessário para softmax
        # pois a derivada combinada com cross-entropy já está em losses.py)
        self._act_deriv = {
            'relu':    relu_derivative,
            'sigmoid': sigmoid_derivative,
        }

    # ── Forward Pass ─────────────────────────────────────────────────────────

    def forward(self, X):
        """
        Propaga X pela rede, camada por camada.
        Salva as pré-ativações (z) e pós-ativações (a) de cada camada
        para uso no backprop.
        Retorna a saída da última camada (probabilidades softmax).
        """
        self.z_list = []  # pré-ativações: z = X @ W + b
        self.a_list = []  # pós-ativações: a = activation(z)

        current = X       # começa com a entrada
        for i in range(self.n_layers):
            # Combinação linear: multiplicação matricial + viés
            z = current @ self.weights[i] + self.biases[i]
            self.z_list.append(z)  # salva para o backward

            # Aplica a função de ativação correspondente a essa camada
            act = self._act_fn[self.activations[i]]
            a = act(z)
            self.a_list.append(a)  # salva para o backward

            current = a  # saída desta camada é entrada da próxima

        return current  # probabilidades da camada de saída

    # ── Backward Pass ────────────────────────────────────────────────────────

    def backward(self, X, y_true, learning_rate):
        """
        Calcula os gradientes via backpropagation e atualiza pesos e biases.
        X         : entrada do batch (n_amostras, n_features)
        y_true    : rótulos one-hot (n_amostras, n_classes)
        learning_rate : taxa de aprendizado do SGD
        """
        m = X.shape[0]  # número de amostras no batch (para normalizar gradientes)

        # Listas para armazenar gradientes de W e b de cada camada
        dW = [None] * self.n_layers
        db = [None] * self.n_layers

        # ── Gradiente na camada de saída ──────────────────────────────────────
        # Combinando softmax + cross-entropy, o gradiente da loss em relação
        # à pré-ativação z da última camada simplifica para: (y_pred - y_true) / m
        # Isso é matematicamente exato e muito mais estável do que separar as derivadas
        delta = (self.a_list[-1] - y_true) / m  # (n_amostras, n_classes)

        # ── Retropropagação camada por camada ─────────────────────────────────
        for i in range(self.n_layers - 1, -1, -1):
            # Entrada desta camada: entrada X original se for a primeira, senão a[i-1]
            layer_input = X if i == 0 else self.a_list[i - 1]

            # Gradiente de W[i]: produto externo entre entrada transposta e delta
            # dL/dW = a_{i-1}^T @ delta   (acumula contribuição de todas as amostras)
            dW[i] = layer_input.T @ delta

            # Gradiente de b[i]: soma dos deltas ao longo das amostras do batch
            db[i] = np.sum(delta, axis=0, keepdims=True)

            # Propaga o delta para a camada anterior (exceto na primeira camada,
            # pois não há pesos antes da entrada)
            if i > 0:
                # Regra da cadeia: delta_prev = (delta @ W[i]^T) * f'(z[i-1])
                # delta @ W[i]^T propaga o erro "para trás"
                # multiplicação elementwise por f'(z) aplica a derivada da ativação
                delta = (delta @ self.weights[i].T) * self._act_deriv[self.activations[i - 1]](self.z_list[i - 1])

        # ── Atualização de pesos com SGD ──────────────────────────────────────
        for i in range(self.n_layers):
            # w = w - lr * dW  (descida do gradiente)
            self.weights[i] -= learning_rate * dW[i]
            # b = b - lr * db
            self.biases[i]  -= learning_rate * db[i]

    # ── Predição ─────────────────────────────────────────────────────────────

    def predict(self, X):
        """
        Retorna a classe predita (índice do maior valor softmax) para cada amostra.
        """
        probs = self.forward(X)        # probabilidades de cada classe
        return np.argmax(probs, axis=1)  # índice da classe mais provável

    # ── Loop de Treinamento ───────────────────────────────────────────────────

    def train(self, X_train, y_train, epochs, batch_size, learning_rate,
              X_val=None, y_val=None, verbose=True):
        """
        Treina o MLP por mini-batch SGD.
        Retorna histórico de loss e acurácia por época.
        """
        n_samples = X_train.shape[0]  # total de amostras de treino
        history = {
            'loss':         [],   # loss média por época (treino)
            'accuracy':     [],   # acurácia por época (treino)
            'val_loss':     [],   # loss média por época (validação)
            'val_accuracy': [],   # acurácia por época (validação)
        }

        for epoch in range(epochs):
            # Embaralha os dados a cada época para garantir que os batches
            # sejam diferentes e reduzir overfitting por ordenação
            indices   = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0.0  # acumula loss dos batches da época
            n_batches  = 0    # conta quantos batches foram processados

            # Itera em mini-batches
            for start in range(0, n_samples, batch_size):
                end     = start + batch_size          # fim do batch (pode ser menor no último)
                X_batch = X_shuffled[start:end]       # fatia de X
                y_batch = y_shuffled[start:end]       # fatia dos rótulos correspondentes

                # Forward pass: calcula probabilidades
                output = self.forward(X_batch)

                # Calcula a cross-entropy loss do batch
                loss = cross_entropy(y_batch, output)
                epoch_loss += loss
                n_batches  += 1

                # Backward pass: calcula gradientes e atualiza pesos
                self.backward(X_batch, y_batch, learning_rate)

            # Loss média da época (média dos batches)
            avg_loss = epoch_loss / n_batches

            # Acurácia no conjunto de treino completo
            y_true_labels = np.argmax(y_train, axis=1)   # converte one-hot → índice
            preds_train   = self.predict(X_train)
            accuracy      = np.mean(preds_train == y_true_labels)

            history['loss'].append(avg_loss)
            history['accuracy'].append(accuracy)

            # Métricas de validação (se fornecidas)
            if X_val is not None and y_val is not None:
                val_output     = self.forward(X_val)
                val_loss       = cross_entropy(y_val, val_output)
                val_preds      = self.predict(X_val)
                val_acc        = np.mean(val_preds == np.argmax(y_val, axis=1))
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_acc)

                if verbose and (epoch + 1) % 5 == 0:
                    print(f"Época {epoch+1:3d}/{epochs} | "
                          f"Loss: {avg_loss:.4f} | Acc: {accuracy:.4f} | "
                          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            else:
                if verbose and (epoch + 1) % 5 == 0:
                    print(f"Época {epoch+1:3d}/{epochs} | "
                          f"Loss: {avg_loss:.4f} | Acc: {accuracy:.4f}")

        return history
