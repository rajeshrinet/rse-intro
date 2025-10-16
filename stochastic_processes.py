import numpy as np
import matplotlib.pyplot as plt
from numba import jit


def random_walk(N):
    """
    Random Walk
    
    Code to generate random walk in one dimension
    ...

    Parameters
    ----------
    N: int
        Number of steps

    Examples
    --------
    An example of the generating a random walk in one dimension of N steps 
    >>> import numpy as np, matplotlib.pyplot as plt
    >>> import rse
    >>> sp = rse.stochastic_processes

    >>> N  = 10**5  #### number of steps
    >>> plt.plot(sp.random_walk(N), label='RW1');   ## RW1
    """
    return np.cumsum(1-2*np.random.randint(0, 2, N))
