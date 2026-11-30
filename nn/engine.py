class Value:
    def __init__(self, data, _childs=()):
        self.data = data
        self._prev = set(_childs)

        self.grad = 0
        self._backword = lambda: None

    def __repr__(self):
        return f"Value({self.data})"
    
    def __hash__(self):
        return id(self)
    
    def __eq__(self, other):
        if isinstance(other, Value):
            return isinstance(other, Value) and self.data == other.data

    def __add__(self, other):
        if isinstance(other, Value):
            other = other
        elif isinstance(other, (int, float)) and not isinstance(other, bool):
            other = Value(other)
        else: 
            raise TypeError(f"Wrong Type, {other!r} type should be 'Value', 'int' or float'")
        
        out = Value(self.data + other.data, (self, other))

        def _backword():
            self.grad += out.grad
            other.grad += out.grad
        out._backword = _backword

        return out

    def __mul__(self, other):
        if isinstance(other, Value):
            other = other
        elif isinstance(other, (int, float)) and not isinstance(other, bool):
            other = Value(other)
        else: 
            raise TypeError(f"Wrong Type, {other!r} type should be 'Value', 'int' or float'")

        out = Value(self.data * other.data, (self, other))

        def _backword():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backword = _backword

        return out

    def __pow__(self, num):
        if not (isinstance(num, (int, float)) and not isinstance(num, bool)):
            raise TypeError(f"Wrong Type, {num!r} type should be 'int' or float'")

        out = Value(self.data ** num, (self,))

        def _backword():
            self.grad += (num * self.data ** (num-1)) * out.grad
        out._backword = _backword

        return out
            

    def relu(self):
        out = Value(0 if self.data  < 0 else self.data, (self,))

        def _backword():
            self.grad += (out.data > 0) * out.grad
        out._backword = _backword

        return out

    def __neg___(self):
        return self * -1

    def __sub___(self, other):
        return self + (-other)

    def __dev___(self, other):
        return self * other **-1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def backword(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)    

        self.grad = 1
        for node in reversed(topo):
            node._backword()

