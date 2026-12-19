import numpy as np

class Activation_relu:
    @staticmethod
    def func(x):
        return np.maximum(x, 0)

    @staticmethod
    def derivative(x):
        return (x > 0)

class Activation_softmax:
    @staticmethod
    def func(x):
        exp_values = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_values/np.sum(exp_values, axis=1, keepdims=True)

class Layer:
    def __init__(self, activation, n_inputs, n_outputs):
        self.weights = np.random.randn(n_inputs, n_outputs) * np.sqrt(2/n_inputs)
        self.biases = np.zeros(n_outputs)
        self.activation = activation

        # Also keep track of gradients for backpropagation and optimization
        self.d_weights = None
        self.d_biases = None
        self.d_z = None

    def forward(self, input):
        self.input = input
        self.z = input @ self.weights + self.biases
        self.output = self.activation.func(self.z)
        return self.output

class NeuralNetwork:
    def __init__(self, layers):
        self.layers = layers

    def update_outputs(self, data):                                     # updates activation value of each neuron
        self.layers[0].forward(data) 

        for i in range(1, len(self.layers)):
            self.layers[i].forward(self.layers[i - 1].output)

    def backpropagate(self, i):                                            # Implement backpropagation
        d_output = self.layers[i + 1].d_z @ self.layers[i + 1].weights.T
        self.layers[i].d_z = np.multiply(d_output, self.layers[i].activation.derivative(self.layers[i].z))

        self.layers[i].d_weights = self.layers[i].input.T @ self.layers[i].d_z
        self.layers[i].d_biases = np.sum(self.layers[i].d_z, axis=0)

    def optimize(self, learning_rate):                                      # Implement mini-batch stochastic gradient descent
        for layer in self.layers:
            layer.weights -= learning_rate * layer.d_weights
            layer.biases -= learning_rate * layer.d_biases

    def train_batch(self, batch_data, batch_labels, learning_rate):     # Uses optimize() and backpropagate() to update layer weights
        self.update_outputs(batch_data)
        m = len(batch_data)

        # Define Y as m rows, with each row a one hot vector based on the label
        Y = np.eye(10)[batch_labels]

        # Find gradients for the last layer
        self.layers[-1].d_z = (self.layers[-1].output - Y) / m
        self.layers[-1].d_weights = self.layers[-1].input.T @ self.layers[-1].d_z
        self.layers[-1].d_biases = np.sum(self.layers[-1].d_z, axis=0)
        
        for i in range(len(self.layers) - 2, -1, -1):
            self.backpropagate(i)

        self.optimize(learning_rate)

    def train(self, data, labels, batch_size=100, learning_rate=0.01, epochs=64):
        for epoch in range(epochs):

            indices = np.random.permutation(len(data))
            data = data[indices]
            labels = labels[indices]

            for i in range(0, len(data), batch_size):

                batch_data = data[i:i + batch_size]
                batch_labels = labels[i:i + batch_size]
        
                self.train_batch(batch_data, batch_labels, learning_rate)

            print(f"Epoch {epoch + 1}/{epochs} complete")

        print("\n")

    def output(self):
        return self.layers[-1].output

    def save(self, filename):
        np.savez(
            filename,
            W = np.array([layer.weights for layer in self.layers], dtype=object),
            B = np.array([layer.biases for layer in self.layers], dtype=object)
        )

    def load(self, filename):
        data = np.load(filename, allow_pickle=True)

        for i, (wts, bs) in enumerate(zip(data['W'], data['B'])):
            self.layers[i].weights = wts
            self.layers[i].biases = bs
