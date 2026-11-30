import pytest
from engine import Value

## Addition
def test_add_with_value_and_scalar():
    x = Value(5)
    assert (x + Value(2)).data == 7
    assert (x + 2).data == 7
    assert (2 + x).data == 7

def test_add_preserves_graph_children():
    a = Value(5)
    b = Value(2)
    c = a + b
    assert c.data == 7
    assert c._prev == {a, b}

def test_float_add_approx():
    x = Value(0.1)
    y = x + 0.2
    assert y.data == pytest.approx(0.3)

def test_invalid_add_raises():
    x = Value(5)
    with pytest.raises(TypeError):
        x + "invalid"

## Multiplication
def test_mul_with_value_and_scalar():
    x = Value(5)
    assert (x * Value(2)).data == 10
    assert (x * 2).data == 10
    assert (2 * x).data == 10

def test_mul_preserves_graph_children():
    a = Value(5)
    b = Value(2)
    c = a * b
    assert c.data == 10
    assert c._prev == {a, b}

def test_float_mul_approx():
    x = Value(0.2)
    y = x * 2
    assert y.data == pytest.approx(0.4)

def test_invalid_mul_raises():
    x = Value(5)
    with pytest.raises(TypeError):
        x * "invalid"

## Power
def test_pow_with_value_and_scalar():
    x = Value(5)
    assert (x ** 2).data == 25

def test_float_pow_approx():
    x = Value(9)
    y = x ** 0.5
    assert y.data == pytest.approx(3.0)

def test_invalid_pow_raises():
    x = Value(5)
    with pytest.raises(TypeError):
        x ** "invalid"

def test_backprop():
    x = Value(2)
    y = Value(5)
    
    z = 2*x + y**3
    z.backword()
    
    assert z.grad == 1
    assert x.grad == 2
    assert y.grad == 75
