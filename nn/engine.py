import numpy as np

E = 1e-10
class Matrix:
    __array_ufunc__ = None # This makes our functions {+-*/@} override numpy universal functions (ufunc)

    def __init__(self, data, _children=()):
        if not isinstance(data, np.ndarray):
            if isinstance(data, list):
                data = np.array(data)
            else:
                data = np.array([data])
        self.data = data
        self._prev = set(_children)

        self.grad = np.zeros(data.shape)
        self._backward = lambda: None

        self.shape  = self.data.shape

    #############################################################################################
    ###############################      Operations       #######################################
    #############################################################################################

    def __add__(self, other):
        other = other if isinstance(other, Matrix) else Matrix(other)
        
        out = Matrix(self.data + other.data, (self, other))

        def _backward():
            self.grad = self.grad + out.grad
            other.grad = other.grad + out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Matrix) else Matrix(other)

        out = Matrix(self.data * other.data, (self, other))

        def _backward():
            self.grad  = self.grad  + other.data * out.grad
            other.grad  = other.grad  + self.data * out.grad
        out._backward = _backward

        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Matrix) else Matrix(other)

        out = Matrix(self.data @ other.data, (self, other))
        
        def _backward():

            if isinstance(out.grad, (int, float)) and not isinstance(out.grad, bool):
               out.grad = np.ones(out.shape) 
            self.grad  = self.grad  + out.grad @ other.data.T
            other.grad  = other.grad  + self.data.T @ out.grad
        out._backward = _backward

        return out

    def __rmatmul__(self, other):
        other = other if isinstance(other, Matrix) else Matrix(other)

        return other @ self


    def __pow__(self, num):
        if not (isinstance(num, (int, float)) and not isinstance(num, bool)):
            raise TypeError(f"Wrong Type: {num!r} type should be 'int' or float'")

        out = Matrix((self.data + E) ** num, (self,))

        def _backward():
            self.grad  = self.grad  + (num * (self.data + E) ** (num-1.0)) * out.grad
        out._backward = _backward

        return out
            
    def sum(self):
        
        out = Matrix(self.data.sum(), (self,))
        def _backward():
            self.grad  = self.grad  + out.grad
        out._backward = _backward

        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other**-1.0

    def __rtruediv__(self, other):
        return other * self**-1.0

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    #############################################################################################
    ###############################         Functions       #####################################
    #############################################################################################

    def sigmoid(self):
        out = Matrix(1/(1 + np.exp(-self.data)), (self,))

        def _backward():
            self.grad  = self.grad  + (out.data * (1 - out.data)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        out = Matrix(np.maximum(0, self.data), (self,))

        def _backward():
            self.grad  = self.grad  + (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def log(self):
        out = Matrix(np.log(self.data + E), (self,))

        def _backward():
            self.grad  = self.grad  + ((self.data + E) ** -1.0) * out.grad
        out._backward = _backward

        return out


    def binary_loss(self, other):
        return -(other * self.log() + (1-other) * (1 - self).log()).sum() / self.data.size

    def mse(self, other):
        return ((other - self) ** 2).sum() / self.data.size

    #############################################################################################
    ###############################         Helpers       #######################################
    #############################################################################################

    @property
    def T(self):
        out = Matrix(self.data.T, (self,))

        def _backward():
            self.grad  = self.grad  + out.grad.T
        out._backward = _backward

        return out


    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)    

        self.grad = np.ones(self.shape)
        for node in reversed(topo):
            node._backward()


    def __iter__(self):
        return iter(self.data)

    def __getitem__(self, key):
        return self.data[key]
    
    def __repr__(self):
        prefix = "Matrix("
        body = np.array2string(self.data, separator=", ", prefix=prefix)
        return f"{prefix}{body})"
    
    def __hash__(self):
        return id(self)
    
    def __eq__(self, other):
        if isinstance(other, Matrix):
            return self.data == other.data
        return TypeError(f"Wrong Type: {other!r} type should be 'Matrix'")

    def __isub__(self, other):
        self.data = self.data - other.data if isinstance(other, Matrix) else other
        return self


