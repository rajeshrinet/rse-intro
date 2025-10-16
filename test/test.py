import rse
import pytest

def test_raises():
    with pytest.raises(NotImplementedError):
        rse.stochastic_processes.fibonacci_sequence(-1)

    with pytest.raises(NotImplementedError):
        rse.stochastic_processes.fibonacci_sequence(1.5)
