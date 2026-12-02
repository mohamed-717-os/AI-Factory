import pytest
import torch
from engine import Matrix
import numpy as np

## Addition
def test_add_with_value_and_scalar():
    x = Matrix(5)
    assert (x + Matrix(2)).data == 7
    assert (x + 2).data == 7
    assert (2 + x).data == 7

def test_sub_with_value_and_scalar():
    x = Matrix(5)
    assert (x - Matrix(2)).data == 3
    assert (x - 2).data == 3
    assert (2 - x).data == -3

def test_add_preserves_graph_children():
    a = Matrix(5)
    b = Matrix(2)
    c = a + b
    assert c.data == 7
    assert c._prev == {a, b}

def test_sub_preserves_graph_children():
    a = Matrix(5)
    b = Matrix(2)
    c = a - b
    assert c.data == 3

def test_float_add_approx():
    x = Matrix(0.1)
    y = x + 0.2
    assert y.data == pytest.approx(0.3)

def test_invalid_add_raises():
    x = Matrix(5)
    with pytest.raises(TypeError):
        x + "invalid"

## Multiplication
def test_mul_with_value_and_scalar():
    x = Matrix(5)
    assert (x * Matrix(2)).data == 10
    assert (x * 2).data == 10
    assert (2 * x).data == 10

def test_div_with_value_and_scalar():
    x = Matrix(50)
    assert (x / Matrix(2)).data == 25
    assert (x / 2).data == 25

def test_mul_preserves_graph_children():
    a = Matrix(5)
    b = Matrix(2)
    c = a * b
    assert c.data == 10
    assert c._prev == {a, b}

def test_float_mul_approx():
    x = Matrix(0.2)
    y = x * 2
    assert y.data == pytest.approx(0.4)

def test_invalid_mul_raises():
    x = Matrix(5)
    with pytest.raises(TypeError):
        x * "invalid"

## Power
def test_pow_with_value_and_scalar():
    x = Matrix(5)
    assert (x ** 2).data == 25

def test_float_pow_approx():
    x = Matrix(9)
    y = x ** 0.5
    assert y.data == pytest.approx(3.0)

def test_invalid_pow_raises():
    x = Matrix(5)
    with pytest.raises(TypeError):
        x ** "invalid"

def test_backprop():
    x = Matrix(2)
    y = Matrix(5)
    
    z = 2*x + y**3
    z.backward()
    
    assert z.grad == 1
    assert x.grad == 2
    assert y.grad == 75

## Matrix n-dimentions and all operations
def test_matrix_operations():
    x = Matrix([[1,2,3],[4,5,6],[7,8,9]])
    y = Matrix([[3,1,4],[3,7,5],[5,6,4]])

    a = x + y
    b = 2 * a
    c = b ** 2
    L = (c - 3)/2
    L.backward()

    xpt = torch.Tensor([[1,2,3],[4,5,6],[7,8,9]])
    xpt.requires_grad = True
    ypt = torch.Tensor([[3,1,4],[3,7,5],[5,6,4]])
    ypt.requires_grad = True
    
    apt = xpt + ypt
    bpt = 2 * apt
    cpt = bpt ** 2
    Lpt = (cpt - 3)/2
    Lpt.sum().backward()
    
    assert (x.data - xpt.detach().numpy()).sum() < 0.001
    assert (x.grad - xpt.grad.numpy()).sum() < 0.001

def test_matrix_multiplication():
    x = Matrix([[1,2,3], [4,5,6]])
    y = Matrix([[7,8], [9,10], [11,12]])

    z = x @ y
    z.backward()
    
    assert (z - Matrix([[ 58,  64],[139, 154]])).sum() < 0.001
    assert (x.grad - np.array([[ 7, 9, 11], [ 8, 10, 12]])).sum() < 0.001
    assert (y.grad - np.array([[1, 4], [2, 5], [3, 6]])).sum() < 0.001
