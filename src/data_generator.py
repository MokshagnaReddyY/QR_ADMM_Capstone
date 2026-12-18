
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path


def generate_sparse_data(
    n_samples=600,
    n_features=300,
    n_nonzero=30,
    noise_std=0.01,
    condition_number=100,
    random_state=42
):
    """
    Generate a controlled sparse regression problem.

    Mathematical model:
        b = A @ x_true + noise

    The design matrix is generated using SVD:
        A = U @ Sigma @ V.T

    This allows us to control the condition number.
    """

    # Validate dimensions
    if n_samples < n_features:
        raise ValueError(
            "This initial QR implementation requires "
            "n_samples >= n_features."
        )

    if not 1 <= n_nonzero <= n_features:
        raise ValueError("Invalid sparsity level.")

    if condition_number < 1:
        raise ValueError(
            "Condition number must be greater than or equal to 1."
        )

    if noise_std < 0:
        raise ValueError("Noise standard deviation cannot be negative.")

    rng = np.random.default_rng(random_state)

    # ------------------------------------------------
    # STEP 1: Generate orthonormal matrices U and V
    # ------------------------------------------------

    U_random = rng.standard_normal(
        (n_samples, n_features)
    )

    V_random = rng.standard_normal(
        (n_features, n_features)
    )

    U, _ = np.linalg.qr(U_random, mode="reduced")
    V, _ = np.linalg.qr(V_random)

    # ------------------------------------------------
    # STEP 2: Construct controlled singular values
    # ------------------------------------------------

    singular_values = np.geomspace(
        1.0,
        1.0 / condition_number,
        n_features
    )

    Sigma = np.diag(singular_values)

    # ------------------------------------------------
    # STEP 3: Construct design matrix A
    # ------------------------------------------------

    A = U @ Sigma @ V.T

    # ------------------------------------------------
    # STEP 4: Generate sparse true coefficients
    # ------------------------------------------------

    x_true = np.zeros(n_features)

    important_indices = rng.choice(
        n_features,
        size=n_nonzero,
        replace=False
    )

    x_true[important_indices] = rng.uniform(
        low=-3.0,
        high=3.0,
        size=n_nonzero
    )

    # ------------------------------------------------
    # STEP 5: Generate Gaussian noise
    # ------------------------------------------------

    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=n_samples
    )

    # ------------------------------------------------
    # STEP 6: Generate response vector
    # ------------------------------------------------

    b = A @ x_true + noise

    return A, b, x_true, important_indices


# ====================================================
# MAIN EXECUTION
# ====================================================

if __name__ == "__main__":

    print("\nGENERATING CONTROLLED SPARSE DATA\n")

    A, b, x_true, important_indices = generate_sparse_data(
        n_samples=600,
        n_features=300,
        n_nonzero=30,
        noise_std=0.01,
        condition_number=100,
        random_state=42
    )

    # Split observations for later prediction evaluation
    A_train, A_test, b_train, b_test = train_test_split(
        A,
        b,
        test_size=0.2,
        random_state=42
    )

    # Save generated dataset
    output_folder = Path("data")
    output_folder.mkdir(exist_ok=True)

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

    # ------------------------------------------------
    # VERIFY THE MATHEMATICAL PROPERTIES
    # ------------------------------------------------

    actual_condition_number = np.linalg.cond(A)

    print("DATASET GENERATED SUCCESSFULLY")
    print("--------------------------------")

    print("Design matrix shape:", A.shape)
    print("Response vector shape:", b.shape)

    print(
        "Number of true nonzero coefficients:",
        np.count_nonzero(x_true)
    )

    print(
        "Requested condition number:",
        100
    )

    print(
        "Actual condition number:",
        actual_condition_number
    )

    print("Matrix rank:", np.linalg.matrix_rank(A))

    print("Training matrix shape:", A_train.shape)
    print("Testing matrix shape:", A_test.shape)

    print(
        "\nDataset saved at data/sparse_dataset.npz"
    )
