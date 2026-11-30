import numpy as np

class neuron:
    def __init__(self, shape):
        '''
        inputs:
            shape: (m, n) = (examples, features)
            w: (m, n)
            b: (m,)
        '''

        self.m = shape[0]
        self.n = 1 if len(shape) == 1 else shape[1]

        self.w = np.random.normal(loc=0, scale=1, size=(self.m, self.n))
        self.b = np.random.normal(loc=0, scale=1, size=1)

        self.grad = 0
        
    
    def __call__(self, X, act='relu'):
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        z = X @ self.w + self.b
        if act == 'relu':
            out, grad = self.relu(z)

        self.gradw = grad
        return out
            
    def relu(self, z):
        out = np.maximum(0, z)
        def grad(z):
           return (z>0).astype(float)

        return out, grad(out)

x = np.array([1,2,3,4,5])
y = np.array([2,4,6,7,9])
n = neuron(x.shape)
out = n(x)
out

