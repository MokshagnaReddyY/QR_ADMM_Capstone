# main.py
"""
Main script: compares LSQR, QR-preconditioned LSQR and ADMM-LASSO
on the sparse dataset stored in data/sparse_dataset.npz.

Run from the repository root:  python main.py
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt

# Make the modules inside src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from admm_lasso import solve_admm_lasso, compute_lambda_max

DATA_PATH = os.path.join("data", "sparse_dataset.npz")
PLOT_DIR = "plots"
LAMBDA_FRACTION = 0.05   # lambda_reg = LAMBDA_FRACTION * lambda_max


def load_data():
    """Load the dataset created by data_generator.py."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run data_generator.py first.")
    data = np.load(DATA_PATH)
    x_true = data["x_true"]

    if "A_train" in data.files:
        A_train, b_train = data["A_train"], data["b_train"]
        A_test, b_test = data["A_test"], data["b_test"]
    else:
        # Fallback: split A, b into 80% train / 20% test
        A, b = data["A"], data["b"]
        split = int(0.8 * A.shape[0])
        A_train, b_train = A[:split], b[:split]
        A_test, b_test = A[split:], b[split:]
    return A_train, b_train, A_test, b_test, x_true


def get_estimate(result):
    """Extract the solution vector from a solver output (dict or tuple)."""
    if isinstance(result, dict):
        for key in ("x_est", "x"):
            if key in result:
                return np.asarray(result[key]).ravel()
    if isinstance(result, (tuple, list)):
        return np.asarray(result[0]).ravel()
    return np.asarray(result).ravel()


def get_iterations(result):
    """Extract the iteration count if the solver reports it."""
    if isinstance(result, dict):
        return result.get("iterations", np.nan)
    return np.nan


def evaluate(name, result, run_time, A_train, b_train, A_test, b_test, x_true):
    """Compute the comparison metrics for one method."""
    x_est = get_estimate(result)
    return {
        "method": name,
        "iterations": get_iterations(result),
        "time": run_time,
        "train_rel_residual": np.linalg.norm(A_train @ x_est - b_train)
                              / np.linalg.norm(b_train),
        "test_rel_residual": np.linalg.norm(A_test @ x_est - b_test)
                             / np.linalg.norm(b_test),
        "rel_error": np.linalg.norm(x_est - x_true) / np.linalg.norm(x_true),
        "nonzeros": int(np.sum(np.abs(x_est) > 1e-6)),
        "x_est": x_est,
    }


def print_table(rows, true_nonzeros):
    """Print the final comparison table."""
    print("\n" + "=" * 98)
    print(f"{'Method':<22}{'Iters':>7}{'Time(s)':>10}{'Train res':>12}"
          f"{'Test res':>12}{'||x-xt||/||xt||':>18}{'Nonzeros':>10}")
    print("-" * 98)
    for r in rows:
        print(f"{r['method']:<22}{r['iterations']:>7}{r['time']:>10.4f}"
              f"{r['train_rel_residual']:>12.3e}{r['test_rel_residual']:>12.3e}"
              f"{r['rel_error']:>18.3e}{r['nonzeros']:>10}")
    print("-" * 98)
    print(f"True number of nonzero coefficients: {true_nonzeros}")
    print("=" * 98)


def make_plots(rows, admm_result, x_true):
    """Save coefficient comparison and ADMM convergence plots."""
    os.makedirs(PLOT_DIR, exist_ok=True)

    # Plot 1: estimated coefficients vs the true coefficients
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 3 * len(rows)),
                             sharex=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, rows):
        ax.stem(x_true, linefmt="g-", markerfmt="go", basefmt=" ",
                label="x_true")
        ax.plot(r["x_est"], "r.", label=r["method"])
        ax.set_ylabel("coefficient")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("index")
    fig.suptitle("Estimated vs true coefficients")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "solution_comparison.png"), dpi=150)
    plt.close(fig)

    # Plot 2: ADMM convergence (residuals and error vs x_true)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(admm_result["primal_history"], label="relative primal residual")
    ax.semilogy(admm_result["dual_history"], label="relative dual residual")
    if len(admm_result["error_history"]) > 0:
        ax.semilogy(admm_result["error_history"], label="error vs x_true")
    ax.set_xlabel("iteration")
    ax.set_ylabel("value (log scale)")
    ax.set_title("ADMM-LASSO convergence")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "admm_convergence.png"), dpi=150)
    plt.close(fig)

    # Plot 3: bar chart of relative error for each method
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([r["method"] for r in rows], [r["rel_error"] for r in rows])
    ax.set_ylabel("relative error vs x_true")
    ax.set_title("Performance comparison")
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "performance_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"Plots saved in '{PLOT_DIR}/'")


def main():
    A_train, b_train, A_test, b_test, x_true = load_data()
    print(f"A_train: {A_train.shape}, A_test: {A_test.shape}, "
          f"true nonzeros: {int(np.sum(x_true != 0))}")

    rows = []

    # --- 1) Ordinary LSQR ---
    try:
        from lsqr_solver import solve_lsqr
        t = time.time()
        res = solve_lsqr(A_train, b_train)
        rows.append(evaluate("LSQR", res, time.time() - t,
                             A_train, b_train, A_test, b_test, x_true))
    except ImportError:
        print("lsqr_solver.py not found - skipping LSQR.")

    # --- 2) QR-preconditioned LSQR ---
    try:
        from qr_preconditioner import qr_preconditioned_lsqr
        t = time.time()
        res = qr_preconditioned_lsqr(A_train, b_train)
        rows.append(evaluate("QR-preconditioned LSQR", res, time.time() - t,
                             A_train, b_train, A_test, b_test, x_true))
    except ImportError:
        print("qr_preconditioner.py not found - skipping QR-LSQR.")

    # --- 3) ADMM-LASSO ---
    lambda_reg = LAMBDA_FRACTION * compute_lambda_max(A_train, b_train)
    print(f"ADMM-LASSO with lambda_reg = {lambda_reg:.4e}")
    t = time.time()
    admm_result = solve_admm_lasso(A_train, b_train, lambda_reg,
                                   rho=1.0, max_iter=1000, tol=1e-6,
                                   x_true=x_true)
    rows.append(evaluate("ADMM-LASSO", admm_result, time.time() - t,
                         A_train, b_train, A_test, b_test, x_true))
    print(f"ADMM converged: {admm_result['converged']} "
          f"after {admm_result['iterations']} iterations")

    print_table(rows, int(np.sum(x_true != 0)))
    make_plots(rows, admm_result, x_true)


if __name__ == "__main__":
    main()
