import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path


def generate_sparse_data(
    n_samples=500,
    n_features=100,
    n_nonzero=10,
    noise_std=0.1,
    random_state=42
):
    """
    Generate a synthetic high-dimensional sparse
    regression dataset.
    """

    # 1. Create a random number generator
    rng = np.random.default_rng(random_state)

    # 2. Generate the input matrix A
    A = rng.standard_normal(
        size=(n_samples, n_features)
    )

    # 3. Initialize all coefficients to zero
    x_true = np.zeros(n_features)

    # 4. Randomly select important features
    important_indices = rng.choice(
        n_features,
        size=n_nonzero,
        replace=False
    )

    # 5. Assign nonzero values to important features
    x_true[important_indices] = rng.uniform(
        low=-3.0,
        high=3.0,
        size=n_nonzero
    )

    # 6. Generate random Gaussian noise
    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=n_samples
    )

    # 7. Generate target values
    b = A @ x_true + noise

    return A, b, x_true, important_indices


if __name__ == "__main__":

    print("Generating sparse regression dataset...")

    # Generate the dataset
    A, b, x_true, important_indices = generate_sparse_data()

    # Split observations into training and testing data
    A_train, A_test, b_train, b_test = train_test_split(
        A,
        b,
        test_size=0.2,
        random_state=42
    )

    # Create the data folder if it does not exist
    output_folder = Path("data")
    output_folder.mkdir(exist_ok=True)

    # Save the dataset
    np.savez(
        output_folder / "sparse_dataset.npz",
        A=A,
        b=b,
        x_true=x_true,
        important_indices=important_indices,
        A_train=A_train,
        A_test=A_test,
        b_train=b_train,
        b_test=b_test
    )

    print("\nDATASET GENERATED SUCCESSFULLY")

    print("Original matrix shape:", A.shape)
    print("Target vector shape:", b.shape)
    print("True coefficient shape:", x_true.shape)

    print("Training matrix shape:", A_train.shape)
    print("Testing matrix shape:", A_test.shape)

    print("Number of nonzero coefficients:",
          np.count_nonzero(x_true))

    print("Important feature indices:",
          important_indices)

    print("\nDataset saved in data/sparse_dataset.npz")