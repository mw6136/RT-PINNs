# `pyranda`
[![Build Status](https://github.com/LLNL/pyranda/actions/workflows/regression-tests.yaml/badge.svg)](https://github.com/LLNL/pyranda/actions)

A `Python` driven, `Fortran` powered finite difference solver for arbitrary hyperbolic PDE systems. This is the mini-app for the `Miranda` code.

The PDE solver defaults to a 10th-order compact finite difference method for spatial derivatives and a 5-stage, 4th-order Runge-Kutta scheme for temporal integration. Other numerical methods will be added in the future.

`pyranda` parses (through a simple interpreter) the full definition of a system of PDEs, namely:
- a domain and discretization (in 1D, 2D, or 3D)
- governing equations written on the RHS of time derivatives
- initial values for all variables
- boundary conditions

*The `Markdown` files of this copy were reformatted for the `RT-PINNs` repository in December 2026. The source code of `pyranda` is unchanged.*

## Prerequisites
At a minimum, your system will need the following installed to run `pyranda` (see `INSTALL.md` for detailed instructions):
- a `Fortran` compiler with `MPI` support
- `Python` 2.7, including these packages
  - `numpy`
  - `mpi4py`

## Tutorials
A few tutorials on the [project wiki page](https://github.com/LLNL/pyranda/wiki) cover the example below, as well as a few others. They are a great place to start if you want to discover what types of problems you can solve.

## Example Usage: Solve the 1D Advection Equation in Less than 10 Lines of Code
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LLNL/pyranda/blob/master/examples/tutorials/notebooks/advection.ipynb)

The one-dimensional advection equation is written as

```math
\frac{\partial \phi}{\partial t} + c\,\frac{\partial \phi}{\partial x} = 0 \;,
```

where $\phi$ is a scalar and $c$ is the advection velocity, assumed to be unity. We solve this equation in 1D, in the $x$-direction from (0, 1), using 100 points, and evolve the solution 0.1 units in time.

### 1. Import `pyranda`
```python
from pyranda import pyrandaSim
```

### 2. Initialize a Simulation Object on a Domain/Mesh
```python
pysim = pyrandaSim('advection', "xdom = (0.0 , 1.0 , 100 )")
```

### 3. Define the Equations of Motion
```python
pysim.EOM(" ddt(:phi:)  =  - ddx(:phi:) ")
```

### 4. Initialize Variables
```python
pysim.setIC(":phi: = 1.0 + 0.1 * exp( -(abs(meshx-.5)/.1 )**2 )")
```

### 5. Integrate in Time
```python
dt = .001
time = 0.0
while time < .1:
    time = pysim.rk4(time, dt)
```

### 6. Plot the Solution
```python
pysim.plot.plot('phi')
```

<img src="docs/images/Advection.png" alt="Solution of the advection equation" width="500">

## Cite
Please use the following `BibTeX` entry when you refer to this project.

```bibtex
@misc{pyrandaCode,
  title  = {Pyranda: A Python driven, Fortran powered Finite Difference solver for arbitrary hyperbolic PDE systems and mini-app for the LLNL Miranda code},
  author = {Olson, Britton},
  url    = {https://github.com/LLNL/pyranda},
  year   = {2023}
}
```
