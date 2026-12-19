# admm_lasso.py
"""
ADMM solver for the LASSO problem.

    minimize   (1/2) * ||A x - b||_2^2  +  lambda_reg * ||x||_1

ADMM splits the problem by adding a copy z of x:

    minimize   (1/2) * ||A x - b||^2  +  lambda_reg * ||z||_1
    subject to x - z = 0

The scaled augmented Lagrangian gives three simple steps per iteration:

    x-update : x = argmin (1/2)||Ax-b||^2 + (rho/2)||x - z + u||^2
               -> solve (A^T A + rho I) x = A^T b + rho (z - u)
    z-update : z = soft_threshold(x + u, lambda_reg / rho)
    u-update : u = u + x - z      (u is the scaled dual variable)

Reference: Boyd et al. (2011), "Distributed Optimization and Statistical
Learning via ADMM", and Dijkstra et al. (2025) for the ADMM framework.
"""

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def soft_thresholding(v, kappa):
    """
    Soft-thresholding operator, the proximal operator of kappa * ||.||_1.

    Each entry is shrunk toward zero by kappa; entries with |v| <= kappa
    become exactly zero. This is what creates sparsity.
    """
    return np.sign(v) * np.maximum(np.abs(v) - kappa, 0.0)


def compute_lambda_max(A, b):
    """Smallest lambda for which the LASSO solution is all zeros."""
    return np.max(np.abs(A.T @ b))


def solve_admm_lasso(A, b, lambda_reg, rho=1.0, max_iter=1000, tol=1e-6,
                     x_true=None):
    """
    Solve the LASSO problem with ADMM.

    Parameters
    ----------
    A : (m, n) array       design matrix (use A_train)
    b : (m,) array         target vector (use b_train)
    lambda_reg : float     L1 penalty weight
    rho : float            ADMM penalty parameter (default 1.0)
    max_iter : int         maximum number of iterations (default 1000)
    tol : float            stop when the relative primal AND dual
                           residuals are both below tol (default 1e-6)
    x_true : (n,) array    optional, used only to record error history

    Returns
    -------
    dict with keys: x_est, x, z, u, iterations, relative_residual,
    converged, time, primal_history, dual_history, error_history
    """
    m, n = A.shape
    start = time.time()

    # ---- Pre-computation (done once, reused in every iteration) ----
    Atb = A.T @ b
    if m >= n:
        # Tall matrix: factor the n x n matrix (A^T A + rho I)
        factor = cho_factor(A.T @ A + rho * np.eye(n))
    else:
        # Wide matrix (high-dimensional case, n > m): use the matrix
        # inversion lemma so we only factor a small m x m matrix:
        # (A^T A + rho I)^-1 = (1/rho) * (I - A^T (rho I + A A^T)^-1 A)
        factor = cho_factor(rho * np.eye(m) + A @ A.T)

    def x_update(z, u):
        """Solve (A^T A + rho I) x = A^T b + rho (z - u)."""
        q = Atb + rho * (z - u)
        if m >= n:
            return cho_solve(factor, q)
        return (q - A.T @ cho_solve(factor, A @ q)) / rho

    # ---- Initialisation ----
    x = np.zeros(n)
    z = np.zeros(n)
    u = np.zeros(n)

    primal_history = []
    dual_history = []
    error_history = []
    converged = False
    eps = 1e-12  # avoids division by zero
    iterations = 0

    for k in range(1, max_iter + 1):
        z_old = z.copy()

        # 1) x-update: fit the data while staying close to z - u
        x = x_update(z, u)

        # 2) z-update: soft-threshold to enforce sparsity (L1 penalty)
        z = soft_thresholding(x + u, lambda_reg / rho)

        # 3) dual update: accumulate the constraint violation x - z
        u = u + x - z

        # ---- Relative-residual stopping criterion ----
        primal_res = np.linalg.norm(x - z)              # how far x is from z
        dual_res = rho * np.linalg.norm(z - z_old)      # how much z still moves
        rel_primal = primal_res / max(np.linalg.norm(x), np.linalg.norm(z), eps)
        rel_dual = dual_res / max(rho * np.linalg.norm(u), eps)

        primal_history.append(rel_primal)
        dual_history.append(rel_dual)
        if x_true is not None:
            error_history.append(np.linalg.norm(z - x_true)
                                 / np.linalg.norm(x_true))

        iterations = k
        if rel_primal < tol and rel_dual < tol:
            converged = True
            break

    # The sparse variable z is the final LASSO estimate
    x_est = z
    relative_residual = np.linalg.norm(A @ x_est - b) / max(np.linalg.norm(b), eps)

    return {
        "x_est": x_est,
        "x": x,
        "z": z,
        "u": u,
        "iterations": iterations,
        "relative_residual": relative_residual,
        "converged": converged,
        "time": time.time() - start,
        "primal_history": np.array(primal_history),
        "dual_history": np.array(dual_history),
        "error_history": np.array(error_history),
    }
