"""Adam optimiser for parameters stored as {"W": [...], "b": [...]}."""
import numpy as np


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        # running averages of the gradient (m) and squared gradient (v), same shapes as params
        self.m = {k: [np.zeros_like(P) for P in params[k]] for k in params}
        self.v = {k: [np.zeros_like(P) for P in params[k]] for k in params}

    def step(self, params, grads):
        """Update params in place, one Adam step."""
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for k in params:
            for l in range(len(params[k])):
                g = grads[k][l]
                self.m[k][l] = b1 * self.m[k][l] + (1 - b1) * g
                self.v[k][l] = b2 * self.v[k][l] + (1 - b2) * g ** 2
                m_hat = self.m[k][l] / (1 - b1 ** self.t)     # bias correction
                v_hat = self.v[k][l] / (1 - b2 ** self.t)
                params[k][l] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)