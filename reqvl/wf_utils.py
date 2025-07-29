import numpy as np

def eval_approx_vec(approx_state, exact_state, order=2):
    """Evaluate the errorr from the approximate state"""
    error = np.linalg.norm(approx_state - exact_state, ord=order)
    return np.allclose(np.round(error, 5), 0.0, atol=1e-4), error

