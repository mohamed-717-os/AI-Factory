import numpy as np
from engine import Matrix

class Neuron:
    def __init__(self, shape):
        if len(shape) == 1:
            shape = (1, shape[0])

        self.params = {'w': Matrix(np.random.normal(loc=0, scale=1, size=(1, shape[1]))), 'b': Matrix(np.random.normal(loc=0, scale=1, size=(shape[0], 1)))}

    def __call__(self, X, act='relu'):
        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        z = X @ self.params['w'].T + self.params['b']
        if act == 'relu':
            z.relu()

        return z

    def zero_params(self):
        for k in self.params.keys():
            self.params[k].data = np.zeros(self.params[k].shape)

x = np.array([1,2,3,4,5]).reshape(-1, 1)
y = np.array([2,4,6,7,9])
n = Neuron(x.shape)

for _ in range(1000):
    y_pred = n(x)
    L = ((y_pred - y.reshape(-1, 1)) ** 2).sum() / x.shape[0]
    n.zero_params()
    L.backward()
    for k in n.params.keys():
        n.params[k] -= 0.01 * n.params[k].grad
    print(L)
