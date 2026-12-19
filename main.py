import numpy as np
import struct
from neural_network import NeuralNetwork, Layer, Activation_relu, Activation_softmax
import argparse
from visualize import (
    visualize_errors,
    confusion_matrix,
    visualize_prediction
)

parser = argparse.ArgumentParser()

parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--load-model", action="store_true")
parser.add_argument("--continue-training", action="store_true")

args = parser.parse_args()

epochs = args.epochs
learning_rate = args.lr
batch_size = args.batch_size
load_model = args.load_model


def load_dataset():
    # Load images
    def load_images(filename):
        with open(filename, 'rb') as f:
            magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data.reshape(num_images, rows, cols)

    # Load labels
    def load_labels(filename):
        with open(filename, 'rb') as f:
            magic, num_labels = struct.unpack(">II", f.read(8))
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data

    # Load dataset
    X_train = load_images("archive/train-images-idx3-ubyte/train-images-idx3-ubyte")
    Y_train = load_labels("archive/train-labels-idx1-ubyte/train-labels-idx1-ubyte")

    X_test = load_images("archive/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte")
    Y_test = load_labels("archive/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte")

    # Reshape data
    X_train = X_train.reshape(-1, 784)
    X_test = X_test.reshape(-1, 784)

    # Normalize pixel values
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    return (X_train, Y_train, X_test, Y_test)

def test(nn, test_data, test_labels):
    nn.update_outputs(test_data)
    predictions = np.argmax(nn.output(), axis=1)

    return np.mean(predictions == test_labels)

def train_model(X_train, Y_train):
    layers = [
        Layer(Activation_relu(), 784, 128),
        Layer(Activation_relu(), 128, 64),
        Layer(Activation_softmax(), 64, 10)
    ]

    nn = NeuralNetwork(layers)

    should_train = not load_model or args.continue_training

    # Load existing model if requested
    if load_model or args.continue_training:
        try:
            nn.load("model.npz")
            print("Loaded existing model!\n")

        except FileNotFoundError:
            if args.continue_training:
                raise FileNotFoundError(
                    "Cannot continue training: model.npz not found."
                )

            print("No saved model found. Training from scratch.")
            should_train = True

    # Train or continue training
    if should_train:
        print("Training model.\n")
        nn.train(X_train, Y_train, batch_size, learning_rate, epochs)
        nn.save("model.npz")

    return nn

def test_model(nn, X_test, Y_test):
    accuracy = test(nn, X_test, Y_test)
    print(f"Accuracy on test data: {accuracy * 100:.2f}%")

def main():
    X_train, Y_train, X_test, Y_test = load_dataset()

    nn = train_model(X_train, Y_train)
    test_model(nn, X_test, Y_test)

    visualize_errors(nn, X_test, Y_test)
    confusion_matrix(nn, X_test, Y_test)

    visualize_prediction(nn, X_test[0])

if __name__ == "__main__":
    main()