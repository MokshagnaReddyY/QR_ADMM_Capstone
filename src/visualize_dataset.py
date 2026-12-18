import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
Path("plots").mkdir(exist_ok=True)

# Load the generated dataset
data = np.load("data/sparse_dataset.npz")

A = data["A"]
b = data["b"]
x_true = data["x_true"]

# ---------------------------------
# GRAPH 1: True coefficient vector
# ---------------------------------

plt.figure(figsize=(12, 5))

plt.stem(
    np.arange(len(x_true)),
    x_true
)

plt.title("True Sparse Coefficient Vector")
plt.xlabel("Feature Index")
plt.ylabel("Coefficient Value")
plt.grid(alpha=0.3)

plt.savefig("plots/true_coefficients.png",
            dpi=300,
            bbox_inches="tight")

plt.show()

# ---------------------------------
# GRAPH 2: Target distribution
# ---------------------------------

plt.figure(figsize=(8, 5))

plt.hist(b, bins=30, edgecolor="black")

plt.title("Distribution of Target Values")
plt.xlabel("Target Value")
plt.ylabel("Frequency")
plt.grid(alpha=0.3)

plt.savefig("plots/target_distribution.png",
            dpi=300,
            bbox_inches="tight")

plt.show()

print("Both graphs generated successfully!")