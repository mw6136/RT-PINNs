# Installing `pyranda`

## Prerequisites
Before installing `pyranda`, you'll need to install `numpy` and `mpi4py`. The `f2py` utility of `numpy` is used to build the `Python`-`Fortran` interface, and we try to validate that your choice of compiler will work with the version of `MPI` that the installed `mpi4py` uses.

### Installing `mpi4py`
`mpi4py` should be installed with the `--no-cache-dir` option to avoid using an existing build with a cached compiler.

```bash
# if your mpi*s are in your path
pip install mpi4py --no-cache-dir
# otherwise you can specify an environment variable
env MPICC=/path/to/your/mpi pip install mpi4py --no-cache-dir
```

### Installing `numpy`
`numpy` shouldn't have any special build steps, just install as normal:

```bash
pip install numpy
```

## Installing with `pip`

### Using a `virtualenv` (Optional)

```
...> virtualenv [-p python] my_venv
...> source my_venv/bin/activate
(my_venv) ...>
```

You can also verify that you're in your `venv` by checking your `$PATH`:

```
...> echo $PATH
/path/to/your/env/root/my_venv/bin:...
```

### Install `pyranda`

```bash
pip install . [--user]
```

## Installing without `pip`

```bash
[python setup.py build [extra_build_args]]
python setup.py install
```

## Legacy Instructions: Manual Install
This process should work on any system and will allow for an arbitrary compiler to be used for the `Fortran` and for the `mpi4py`.

### Step 1: Ensure `Python` and `numpy`

#### `Python`
Though other versions of `Python` may very well work, we recommend and support `Python` 2.7, 3.5, and 3.6 for `pyranda`.

#### `numpy`
As long as `numpy` is working with your version of `Python` above, there will be no compatibility issues. This can be installed in a number of ways. See https://www.numpy.org.

### Step 2: Custom Install of `mpi4py`
This `Python` package provides `MPI` bindings to `Python` and may or may not exist on your system and `Python` path.

#### Install `mpi4py` (this should work on most systems with an `MPI` compiler installed)

```bash
wget https://bitbucket.org/mpi4py/mpi4py/downloads/mpi4py-3.0.0.tar.gz
tar xvzf mpi4py-3.0.0.tar.gz
cd mpi4py*
python setup.py build --mpicc=/where/you/have/mpicc
python setup.py install --prefix=install_location_mpi4py
```

**Add `install_location_mpi4py/*/site_packages` to `PYTHONPATH`.**

### Step 3: Build and Install `pyranda`
A `Fortran` compiler compatible with the `mpicc` used in `mpi4py` is used by default. The `Fortran` 2003 and later standards are enforced, and `MPI` libraries are required.

#### Install `pyranda`

```bash
git clone https://github.com/LLNL/pyranda.git
cd pyranda
python setup.py build
python setup.py install --prefix=install_location_pyranda
```

**Add `install_location_pyranda/*/site_packages` to `PYTHONPATH`.**

### Step 4: Run Tests to Check the Install
Try navigating to `pyranda/examples` and running

```bash
python advection.py
```
