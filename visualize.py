import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

def visualize_errors(nn, X_test, Y_test, num_images=25):
    nn.update_outputs(X_test)

    probabilities = nn.output()
    predictions = np.argmax(probabilities, axis=1)

    # Find indices where prediction != actual label
    wrong_indices = np.where(predictions != Y_test)[0]

    print(f"Total incorrect: {len(wrong_indices)}")
    print(f"Total correct: {len(Y_test) - len(wrong_indices)}")
    print(f"Accuracy: {np.mean(predictions == Y_test) * 100:.2f}%")

    # Select some incorrect predictions
    selected = wrong_indices[:num_images]

    rows = int(np.ceil(len(selected) / 5))

    fig, axes = plt.subplots(rows, 5, figsize=(12, 2.5 * rows))
    axes = np.array(axes).reshape(-1)

    for ax, idx in zip(axes, selected):
        ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
        
        predicted = predictions[idx]
        actual = Y_test[idx]
        confidence = probabilities[idx, predicted] * 100

        ax.set_title(
            f"Actual: {actual} | Pred: {predicted}\n"
            f"Confidence: {confidence:.1f}%"
        )
        ax.axis("off")

    for ax in axes[len(selected):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def confusion_matrix(nn, X_test, Y_test):
    nn.update_outputs(X_test)

    predictions = np.argmax(nn.output(), axis=1)

    matrix = np.zeros((10, 10), dtype=int)

    np.add.at(matrix, (Y_test, predictions), 1)

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Confusion Matrix")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    for i in range(10):
        for j in range(10):
            ax.text(j, i, matrix[i, j],
                    ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max()/2 else "black")

    fig.colorbar(im)
    plt.tight_layout()
    plt.show()

def visualize_prediction(nn, image):
    nn.update_outputs(image.reshape(1, 784))

    probabilities = nn.output()[0]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image.reshape(28, 28), cmap="gray")
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.bar(range(10), probabilities)
    plt.xticks(range(10))
    plt.xlabel("Digit")
    plt.ylabel("Probability")
    plt.title("Prediction Probabilities")

    plt.tight_layout()
    plt.show()