import numpy as np
from project import round_to_format

def train(fmt, beta2, seed=2043, steps=3000, lr=0.02):
    """Trains a small mixture of experts with Adam, where only v is rounded.
    There are 4 experts, and each is a 3x3 matrix trying to match its own
    target matrix. Each token goes to one expert, and the last expert gets
    only 1% of the tokens. fmt is the format for v, like FORMATS["bf16"].
    Returns the squared error of each expert at every step."""
    # 4 experts, 3x3 matrices, 10 tokens per step
    K, d, B = 4, 3, 10
    # chance that a token goes to each expert
    probs = np.array([0.7, 0.2, 0.09, 0.01])
    rng = np.random.default_rng(seed)
    # target matrices, weights, and Adam's two moments
    A = rng.standard_normal((K, d, d))
    W = np.zeros((K, d, d))
    m = np.zeros((K, d, d))
    v = np.zeros((K, d, d))
    error = []
    for t in range(1, steps + 1):
        # choose an expert for each token and make the token inputs
        cluster = rng.choice(K, B, p=probs)
        x = rng.standard_normal((B, d))
        # add up the gradient for each expert
        G = np.zeros((K, d, d))
        for c, xi in zip(cluster, x):
            G[c] += np.outer(W[c] @ xi - A[c] @ xi, xi) / B
        m = 0.9 * m + 0.1 * G
        # round v to the chosen format after the update
        v = round_to_format(beta2 * v + (1 - beta2) * G**2, *fmt)
        # fix the start of training, then take the Adam step
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - beta2**t)
        W = W - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # how far each expert is from its target
        error.append(((W - A)**2).sum(axis=(1, 2)))
    return np.array(error)