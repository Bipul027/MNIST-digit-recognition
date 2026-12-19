# Handwritten Digit Recognition from Scratch

A handwritten digit recognition neural network built entirely from scratch using **Python and NumPy**. The model is trained on the MNIST dataset to classify handwritten digits (0–9).

The goal of this project was to understand how neural networks actually work by implementing their core components without relying on deep learning frameworks such as PyTorch or TensorFlow.

## Results

**Test Accuracy: 97.86%**

The model achieves 97.86% accuracy on the MNIST test dataset.

## Architecture

The network is a fully connected feedforward neural network consisting of:

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 784 | — |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Output | 10 | Softmax |

- **Input:** Each 28 × 28 grayscale image is flattened into a 784-dimensional vector.
- **Hidden layers:** ReLU activation introduces non-linearity.
- **Output layer:** Softmax produces probabilities for each of the 10 digit classes.

### Training

The network implements the following components from scratch:

- Forward propagation
- Backpropagation using the chain rule
- ReLU activation and its derivative
- Softmax activation
- Categorical cross-entropy loss
- Mini-batch gradient descent
- He weight initialization
- Model saving and loading

The output layer combines softmax activation with categorical cross-entropy loss, allowing the output gradient to simplify to:

$$
\frac{\partial L}{\partial Z} = \frac{P-Y}{m}
$$

where:
- \(P\) is the predicted probability matrix.
- \(Y\) is the one-hot encoded target matrix.
- \(m\) is the batch size.

## Tech Stack

- Python
- NumPy
- Matplotlib
- Struct (for reading MNIST IDX files)

No deep learning frameworks are used.

## Project Structure

```text
.
├── main.py                 # Entry point and training pipeline
├── neural_network.py       # Neural network implementation
├── visualize.py            # Visualization utilities
├── model.npz               # Saved model parameters
├── data/                   # MNIST dataset
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the MNIST dataset in IDX format and place the extracted files in the directory expected by `main.py`.

The model expects:
- Training images
- Training labels
- Test images
- Test labels

Images are normalized to the range [0, 1] and flattened into 784-dimensional vectors.

## Usage

### Train from scratch

```bash
python main.py --epochs 100 --lr 0.01 --batch-size 64
```

### Load a trained model

```bash
python main.py --load-model
```

### Continue training an existing model

```bash
python main.py --continue-training --epochs 20 --lr 0.001
```

The trained model parameters are saved in `model.npz`.

## Visualization

The project also includes visualization utilities to better understand the model's predictions and errors.

These include:

- **Misclassified Images:** Displays incorrectly classified digits alongside their actual labels, predicted labels, and prediction confidence.
- **Confusion Matrix:** Shows how frequently each digit is confused with another.
- **Prediction Probabilities:** Visualizes the probability distribution across all 10 classes for an individual input image.

## Future Improvements

Some directions for extending the project:

- Implement convolutional neural networks (CNNs).
- Experiment with different network architectures and hyperparameters.
- Add regularization techniques such as dropout and L2 regularization.
- Implement optimizers such as Adam and RMSprop.
- Extend the model to recognize handwritten digits from real-world images.

## Key Takeaway

This project was built as a hands-on exploration of neural networks, focusing on understanding the mathematics and mechanics behind training rather than relying on high-level machine learning abstractions.