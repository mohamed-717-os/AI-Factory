## Files

`engine.py`  
This file contains the implementation of the `Matrix` class, which compute the fuctions we need in neural networks.

`nn.py`  
Contains the implementation of the `MLP` class, which uses the `Matrix` class to build a multi-layer perceptron (MLP), with methods for forward propagation, backward propagation, and parameter updates.

## Examples
### Regression Problem

```python
x = np.array([[1, 2, 3],[5, 8, 5],[3, 5, 3],[6,5,7],[2, 4, 2]])
y = np.array([[11], [30], [10], [31], [20]])
n = MLP(x.shape, [16, 4, 1])

for epoch in range(1000):
    y_pred = n(x, act='linear')
    L = y_pred.mse(y)
    n.zero_grad()
    L.backward()
    n.update(0.05)
    if epoch % 50 == 0:
        print(L)
```

### Classification Problem

```python
x = np.array([[1, 2, 3],[5, 8, 5],[3, 5, 3],[6,5,7],[2, 4, 2]])
y = np.array([[1], [0], [1], [1], [0]])
n = MLP(x.shape, [16,4,1])

for epoch in range(1000):
    y_pred = n(x, act='sig')
    L = y_pred.binary_loss(y)
    n.zero_grad()
    L.backward()
    n.update(0.05)
    if epoch % 50 == 0:
        print(L)
```

