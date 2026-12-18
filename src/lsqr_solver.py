
import numpy as np
import scipy.linalg as la

from scipy.sparse.linalg import lsqr
from time import perf_counter


def solve_lsqr(
    A,
    b,
    atol=1e-10,
    btol=1e-10,
    max_iterations=5000
):
    """
    Solve the ordinary least-squares problem:

        minimize 0.5 * ||A @ x - b||_2^2

    using the LSQR iterative algorithm.
    """

    # Start measuring computational time
    start_time = perf_counter()

    # Run SciPy's LSQR algorithm
    result = lsqr(
        A,
        b,
        atol=atol,
        btol=btol,
        iter_lim=max_iterations
    )

    elapsed_time = perf_counter() - start_time

    # Extract solution and convergence information
    x_est = result[0]
    stopping_code = result[1]
    iterations = result[2]

    residual_norm = result[3]
    normal_residual_norm = result[4]

    estimated_matrix_norm = result[5]
    estimated_condition = result[6]

    # Calculate actual relative residual independently
    residual = A @ x_est - b

    relative_residual = (
        np.linalg.norm(residual)
        / max(np.linalg.norm(b), 1e-15)
    )

    return {
        "solution": x_est,
        "runtime": elapsed_time,
        "iterations": iterations,
        "stopping_code": stopping_code,
        "residual_norm": residual_norm,
        "normal_residual_norm": normal_residual_norm,
        "relative_residual": relative_residual,
        "estimated_matrix_norm": estimated_matrix_norm,
        "estimated_condition": estimated_condition
    }


# ============================================================
# MAIN EXECUTION AND MATHEMATICAL VERIFICATION
# ============================================================

if __name__ == "__main__":

    print("\nORDINARY LSQR EXPERIMENT")
    print("=" * 45)

    # Load our previously generated dataset
    data = np.load("data/sparse_dataset.npz")

    A_train = data["A_train"]
    b_train = data["b_train"]

    A_test = data["A_test"]
    b_test = data["b_test"]

    x_true = data["x_true"]

    print("\nDataset information:")
    print("Training matrix:", A_train.shape)
    print("Training response:", b_train.shape)
    print("Testing matrix:", A_test.shape)

    # ------------------------------------------------
    # STEP 1: Solve the least-squares problem
    # ------------------------------------------------

    result = solve_lsqr(
        A_train,
        b_train
    )

    x_est = result["solution"]

    # ------------------------------------------------
    # STEP 2: Calculate coefficient recovery error
    # ------------------------------------------------

    coefficient_error = (
        np.linalg.norm(x_est - x_true)
        / max(np.linalg.norm(x_true), 1e-15)
    )

    # ------------------------------------------------
    # STEP 3: Calculate testing prediction error
    # ------------------------------------------------

    test_prediction = A_test @ x_est

    test_mse = np.mean(
        (b_test - test_prediction) ** 2
    )

    # ------------------------------------------------
    # STEP 4: Direct least-squares reference solution
    # ------------------------------------------------

    x_reference, _, _, _ = np.linalg.lstsq(
        A_train,
        b_train,
        rcond=None
    )

    reference_difference = (
        np.linalg.norm(x_est - x_reference)
        / max(np.linalg.norm(x_reference), 1e-15)
    )

    # ------------------------------------------------
    # STEP 5: Print numerical results
    # ------------------------------------------------

    print("\nLSQR RESULTS")
    print("-" * 45)

    print("Execution time:",
          result["runtime"], "seconds")

    print("Iterations:",
          result["iterations"])

    print("Stopping code:",
          result["stopping_code"])

    print("Relative residual:",
          result["relative_residual"])

    print("Normal residual norm:",
          result["normal_residual_norm"])

    print("Estimated condition number:",
          result["estimated_condition"])

    print("\nRECOVERY RESULTS")
    print("-" * 45)

    print("Coefficient recovery error:",
          coefficient_error)

    print("Testing MSE:",
          test_mse)

    print("Difference from direct LS solution:",
          reference_difference)

    print("\nLSQR experiment completed.")
