import numpy as np
from engine import Matrix

class Module:
    def zero_grad(self):
        for k in self.params:
            try:
                k.grad = np.zeros(k.grad.shape)
            except:
                k.grad = np.zeros(k.grad)

    def update(self, lr=0.01):
        for k in self.params:
            k.data -= lr * k.grad

class Layer(Module):
    def __init__(self, shape, neurons=1):
        '''
        shape: input shape (m, n) -> (examples, features)
        neurons: number of neurons in the layer
        '''
        if len(shape) == 1:
            shape = (1, shape[0])

        self.neurons = neurons
        self.shape = shape

        self.params = [Matrix(np.random.normal(loc=0, scale=1, size=(neurons, shape[1]))), Matrix(np.random.normal(loc=0, scale=1, size=(shape[0], neurons)))]

    def __call__(self, X, act='relu'):
        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        z = X @ self.params[0].T + self.params[1]
        if act == 'relu':
            z = z.relu()
        elif act == 'sig':
            z = z.sigmoid()
        elif act == 'linear':
            pass

        return z

    def __repr__(self):
        '''Layer( input size x number of neurons) '''
        return f'Layer({self.shape[1]}x{self.neurons})'


class MLP(Module):
    def __init__(self, shape, douts):
        if not isinstance(shape, tuple):
            raise TypeError(f'input shape should be a tuple')
        if not isinstance(douts, list):
            raise TypeError(f'output dimentions (douts) should be a list')

        arc = [shape[1]] + douts
        self.layers = [Layer((shape[0], arc[l]), arc[l+1]) for l in range(len(douts))]

        self.params = [p for l in self.layers for p in l.params] 

    def __call__(self, x, act='relu'):
        out  = x
        for layer in self.layers[:-1]:
            out = layer(out)

        out = self.layers[-1](out, act)
        return out

