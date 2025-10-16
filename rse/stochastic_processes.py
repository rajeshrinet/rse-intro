import numpy as np
import matplotlib.pyplot as plt
from numba import jit


def random_walk(N):
    """
    This function generates random walk in one dimension
    ...

    Parameters
    ----------
    N (int):  Number of steps

    Returns
    -------
    array: An array with cumulate sum after N step
        
    Examples
    --------
    An example usage
    >>> import numpy as np, matplotlib.pyplot as plt
    >>> import rse
    >>> sp = rse.stochastic_processes
    >>> N  = 10**5; # number of steps
    >>> RW = sp.random_walk(N)
    """
    return np.cumsum(1-2*np.random.randint(0, 2, N))



def fibonacci_sequence(n_terms):
    """
    This function generates the Fibonacci sequence up to the specified number of terms (n_terms).

    The Fibonacci sequence starts with 0 and 1, and each subsequent number is the
    sum of the two preceding ones (e.g., 0, 1, 1, 2, 3, 5, 8, ...).
    ...

    Parameters
    ----------
    n_terms (int): The number of Fibonacci numbers to generate.

    Returns
    -------
    list: A list containing the Fibonacci sequence.
    
    Examples
    --------
    An example usage
    >>> import numpy as np, matplotlib.pyplot as plt
    >>> import rse
    >>> sp = rse.stochastic_processes
    >>> fib_seq = rse.stochastic_processes.fibonacci_sequence(6)
    """
    
    if n_terms <= 0:
        raise NotImplementedError('The Fibonacci sequence is only defined on non-negative integers.')
    elif n_terms == 1:
        return [0]

    # Initialize the sequence with the first two terms
    fib_sequence = [0, 1]

    # Use an iterative approach for efficiency
    # The loop runs for the remaining terms (n_terms - 2)
    for _ in range(2, n_terms):
        # Calculate the next term by summing the last two
        next_term = fib_sequence[-1] + fib_sequence[-2]
        # Append the new term to the list
        fib_sequence.append(next_term)

    return fib_sequence
    # Initialize the sequence

    # Use an iterative approach for efficiency
    # The loop runs for the remaining terms (n_terms - 2)
    for _ in range(2, n_terms):
        # Calculate the next term by summing the last two
        next_term = fib_sequence[-1] + fib_sequence[-2]
        # Append the new term to the list
        fib_sequence.append(next_term)

    return fib_sequence



def wiener_process(N, D, dt):
    """
    This function generates the the Wiener process (or Brownian motion).

    ...

    Parameters
    ----------
    N (int): The number of time points
    D (float): Diffusion constant
    dt (float): integration time-steps

    Returns
    -------
    array: A numpy array with the trajectory of the particle
    
    Examples
    --------
    An example usage
    >>> import numpy as np, matplotlib.pyplot as plt
    >>> import rse
    >>> sp = rse.stochastic_processes
    >>> N = 10000  ### simulation length
    >>> dt = 0.01  ### time step
    >>> D  = 1     ### diffusion constatn
    >>> brownian_traj = rse.stochastic_processes.wiener_process(N, D, dt)
    """
    x = np.zeros(N)
    sqdt = np.sqrt(2*D*dt)
    for i in range(N-1):
        x[i+1] = x[i] + sqdt*np.random.randn()
    return x


@jit(nopython=False)
def MSD_1d(xt, Nm, Nt):
    """
    This function generates the MSD (mean-square displacment) given a Brownian trajector.

    ...

    Parameters
    ----------
    xt (np.array): a numpy array which is the trajectory of the particle
    Nm (int): The number of time points to compute MSD
    Nt (int): The number of time points of xt

    Returns
    -------
    array: A numpy array with the MS
    
    Examples
    --------
    An example usage
    >>> import numpy as np, matplotlib.pyplot as plt
    >>> import rse
    >>> sp = rse.stochastic_processes
    >>> N = 10000  ### simulation length
    >>> dt = 0.01  ### time step
    >>> D  = 1     ### diffusion constatn
    >>> brownian_traj = rse.stochastic_processes.wiener_process(N, D, dt)
    >>> Nm=int(0.001*N)
    >>> msd = sp.MSD_1d(brownian_traj, Nm, N)
    >>> plt.plot(msd)
    """
    
    d2 = np.zeros(Nm)
    for i in range(Nm): 
        dr2=0
        for j in range(Nt-i):
            dx = xt[i+j] - xt[j]
            dr2 += dx*dx
        d2[i] = dr2/(Nt-i)
    return d2
    