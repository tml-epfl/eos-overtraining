# mostly copied from https://github.com/centralflows/centralflows

from __future__ import annotations
from typing import Callable, Any

import time
from dataclasses import asdict, is_dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, Union, Callable, TypeVar

import numpy as np
import torch
from tqdm import trange
from torch.utils._pytree import tree_flatten, tree_unflatten
import math

Array = Any

def D(f: Callable, w: torch.Tensor, order: int =1, *vs: torch.Tensor) -> torch.Tensor:
    """Function for computing arbitrary higher-order derivatives.
    
    Contracts the `order`-order derivative tensor of f at w, with the vectors `vs`.
    See examples below.
        
    Args:
      f: a scalar-valued function to differentiate
      w: the point to differentiate it at
      order: the order of derivative to take
      *vs: optional directional vectors for computing directional derivatives.
           The number of vectors must be less than or equal to order.
           When provided, computes directional derivatives in the direction
           of these vectors instead of full derivatives.
           
    Returns:
      derivatives of f, as a tensor of rank: order - len(vs) 
                   
    Examples:
      - D(f, w, 0) returns f(w), a scalar
      - D(f, w, 1) returns ∇f(w), a vector
      - D(f, w, 2, u, v) returns u' H(w) v, a scalar
      - D(f, w, 2, u) returns H(w) u, a vector
      - D(f, w, 3, u, v) returns ∇_w [u' H(w) v], a vector
    """
    assert len(vs) <= order
    if order == 0:
        return f(w)
    elif len(vs) == order:
        v, *vs = vs
        df = lambda p: torch.func.jvp(f, (p,), (v,))[1].to(v.dtype)
    else:
        df = lambda p: torch.func.jacrev(f)(p)
    return D(df, w, order - 1, *vs)


def save_pytree(pytree, path):
    """Save a pytree to disk."""
    flattened, spec = tree_flatten(pytree)
    torch.save({'flat': flattened, 'spec': spec}, path)

def load_pytree(path, map_location=None):
    """Load a pytree from disk."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    return tree_unflatten(checkpoint['flat'], checkpoint['spec'])

def flatten_pytree(pytree):
    """Flatten a pytree of tensors into one tensor.
    
    Args:
      pytree: a pytree (e.g. a hierarchical dict) of tensors
    
    Returns:
      Array: a single flat tensor that contains that concatenation
        of all the pytree leaf tensors
      Function: an unflattening function that turns such flat tensors
        back into pytrees
    
    """
    listp, treedef = tree_flatten(pytree)
    flatp = torch.concatenate([p.ravel() for p in listp])
    sizes, shapes = zip(*[(x.numel(), x.shape) for x in listp])

    def unflatten(flatp):
        chunks = flatp.split(sizes)
        listp = [chunk.reshape(shape) for chunk, shape in zip(chunks, shapes)]
        return tree_unflatten(listp, treedef)

    return flatp, unflatten


def to_numpy(x):
    """Convert to a numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    elif x is None:
        return x
    else:
        return np.array(x)

def flatten_dict(
    data: Dict[str, Any], parent_key: str = "", sep: str = "."
) -> Dict[str, Any]:
    """Flattens a nested dict into a flat dict."""
    items = {}
    for key, v in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep))
        else:
            items[new_key] = v

    return items


def unflatten_dict(d: Dict[str, Any], sep: str = ".") -> Dict[str, Any]:
    """Unflattens a flat dict into a nested dict."""
    result = {}
    for key, value in d.items():
        *path, last = key.split(sep)
        target = result
        for part in path:
            target = target.setdefault(part, {})
        target[last] = value
    return result


def convert_dataclasses(data: Any) -> Union[Dict, Any]:
    """Converts dataclasses to standard python objects so it can be serialized as json."""
    if isinstance(data, Path):
        return str(data)
    elif isinstance(data, set):
        return list(sorted(data))
    elif is_dataclass(data):
        result = asdict(data)
        result["class"] = data.__class__.__name__
        return {key: convert_dataclasses(value) for key, value in result.items()}
    elif isinstance(data, dict):
        return {key: convert_dataclasses(value) for key, value in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(convert_dataclasses(item) for item in data)
    return data

DEFAULT_TYPE = TypeVar("D")
OVERRIDE_TYPE = TypeVar("O")

def apply_overrides(default: DEFAULT_TYPE, override: OVERRIDE_TYPE) -> DEFAULT_TYPE:
    """
    Return a new dataclass of the same type as `default`,
    where any field on `override` that is not None
    replaces the corresponding field on `default`.
    
    Both `default` and `override` must be dataclass instances.
    Fields present in default but missing on override are ignored.
    """
    if not is_dataclass(default) or not is_dataclass(override):
        raise TypeError("Both default and override must be dataclass instances.")
    overrides = {}
    for f in fields(default):
        # only consider fields that both share
        if hasattr(override, f.name):
            val = getattr(override, f.name)
            if val is not None:
                overrides[f.name] = val
    return replace(default, **overrides)

def apply_to_pairs(f, U, vectorized=False):
    """
    Apply a function f to each pair of set of vectors.
    
    Args:
        f: Symmetric bilinear function f(a,b) = f(b,a)
        U: Tensor where last dimension contains basis vectors U_i

    Returns:
        torch.Tensor: Flattened upper triangular part of the matrix M[i,j] = f(U_i, U_j), following triu_indices ordering
    """
    k = U.shape[-1]
    i, j = torch.triu_indices(k, k)
    if vectorized:
        return torch.func.vmap(f, -1)(U[..., i], U[..., j])
    else:
        return torch.stack([f(U[..., i], U[..., j]) for i, j in zip(i, j)])


def mat_to_upper(x):
    """
    Converts a square matrix to a vector containing its upper triangular entries.

    Args:
        x (torch.Tensor): A k x k matrix

    Returns:
        torch.Tensor: Vector of length k(k+1)/2 containing upper triangular entries
    """
    k = x.shape[0]
    i, j = torch.triu_indices(k, k)
    return x[i, j]


def upper_to_mat(x):
    """
    Converts a vector/matrix of upper triangular entries back to symmetric matrix/tensor.

    Args:
        x (torch.Tensor): Either:
            - Vector of length k(k+1)/2 containing upper triangular entries
            - Matrix of size k(k+1)/2  x  k(k+1)/2 containing flattened tensor entries

    Returns:
        torch.Tensor: Either:
            - k x k symmetric matrix if input is 1D
            - k x k x k x k tensor if input is 2D
    """
    k = int(math.sqrt(2 * len(x)))
    i, j = torch.triu_indices(k, k)
    s = range(len(i))
    T = torch.zeros((k, k, k * (k + 1) // 2), dtype=x.dtype, device=x.device)
    T[i, j, s] = T[j, i, s] = 1
    T = T.reshape(k**2, -1)
    if x.ndim == 1:
        return (T @ x).reshape(k, k)
    elif x.ndim == 2:
        return (T @ x @ T.T).reshape(k, k, k, k)

def get_upper_to_mat_metric(k: int) -> Array:
    """
    Returns a metric that is used to contract the upper triangular entries of a matrix.
    The metric puts a weight of 2 on the off-diagonal entries and 1 on the diagonal entries.
    """
    metric = (
        2 * torch.ones((k, k)) - torch.eye(k)
    ).cuda()  # metric[i,j] = 2 if i != j else 1
    return mat_to_upper(metric)  # convert to upper triangular form


class Timer:
    def __init__(self):
        self.times = {}

    def __call__(self, name):
        return TimingContext(name, self.times)


class TimingContext:
    def __init__(self, name, times_dict):
        self.name = name
        self.times_dict = times_dict

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.times_dict[self.name] = time.time() - self.start

import torch
import torch.nn as nn
from torch.utils._pytree import PyTree

Array = Any

"""Code for functional-style networks in PyTorch."""

class FunctionalModel():
  """Functional wrapper around a PyTorch model.
  
  Use make_functional() to create one.
  
  Example:
    >>> model = nn.Sequential(nn.Linear(10, 5), nn.ReLU())
    >>> flat_params, functional_model = FunctionalModel.make_functional(model)
    >>> output = functional_model.apply(flat_params, torch.randn(1, 10))
  """

  def __init__(self, module: nn.Module, unflatten_fn: Callable[[Array], PyTree]):
    """Don't use this constructor - use make_functional()
    
    Args:
      module: the PyTorch model
      unflatten_fn: unflattens a flat parameter vector into a PyTree
    """
    self._module = module
    self._unflatten_fn = unflatten_fn
  
  def apply(self, flat_params: Array, x: Array):
    """Run a forward pass of the network.
    
    Args:
      flat_params (Array): parameters, as a flat vector
      x (Array): inputs
    """
    params = self.unflatten(flat_params)
    return torch.func.functional_call(self._module, params, x).logits.transpose(1, 2)
  
  def unflatten(self, flat_params: Array) -> PyTree:
    """Unflattens a flat parameter vector into a PyTree.
    
    Args:
      flat_params (Array): a flat parameter vector
      
    Returns:
      pytree: the same parameters unflattened into a PyTree
    """
    return self._unflatten_fn(flat_params)
  
  @classmethod
  def make_functional(cls, module: nn.Module):
    """Take a PyTorch module that encodes a neural network, and make it functional.
    
    Args:
      module (nn.Module): the PyTorch module to wrap
      
    Returns:
      Array: current parameters, as a flat vector
      FunctionalModel: a functional version of the model
    """
    # TODO this may not handle batchnorm correctly - might need to collect
    # named_buffers() too and passing them to functional_call via the buffers arg
    params = {k: v.detach() for k, v in module.named_parameters()}
    flat_params, unflatten = flatten_pytree(params)
    return flat_params, FunctionalModel(module, unflatten)

from typing import Any, Tuple, Iterable, Callable
from functools import reduce

from torch.func import grad_and_value
from typing import Any, Protocol, Tuple

import torch
import torch.nn as nn

Array = Any

"""This file contains implementations of loss criteria."""

class LossCriterion(Protocol):
  def __call__(self, f: Array, y: Array) -> Array: ...
  """A loss criterion takes predictions f and labels y and returns a scalar."""


from typing import NamedTuple
class Examples(NamedTuple):
    """A set of examples.
    
    This could be a whole dataset, or just a batch.
    """
    inputs: Array
    labels: Array
    
    def __len__(self):
        return len(self.inputs)



Array = Any

"""Code for representing loss functions.

The central flows are given access to the training objective in the form
of a LossFunction, which models the training loss as a black-box function L(w)
which one can take arbitrary derivatives of, but hides everything else.
"""


class LossFunction:
    """A generic loss function."""
    
    def __init__(self, function):
        self.function = function

    def __call__(self, w) -> float:
        """Evaluate the loss function at weights w."""
        return self.function(w)

    def grad_and_value(self, w) -> Tuple[Array, float]:
        """Return the gradient and loss value at weights w.
        
        Returns:
          gradient: Array
          loss: float
        """
        return grad_and_value(self.function)(w)

    def D(self, w, order=1, *vs) -> Array:
        """Compute arbitrary higher-order derivatives.
        
        See documentation for D() in utils.py.
        """
        return D(self.function, w, order, *vs)


class SupervisedLossFunction(LossFunction):
    """A loss function of the form E[l(f(x), y)].
    
    where
      f is the model function,
      l is the loss criterion, and
      (x, y) are the data.
    """
    
    def __init__(self, model_fn: FunctionalModel, criterion: LossCriterion, batches: Iterable[Examples]):
        """Create the loss function.
        
        Args:
          model_fn (FunctionalModel): the model function f
          criterion (LossCriterion): the loss criterion l
          batches (Iterable[Examples]):  the training dataset, in batches
          
        """
        def batch_loss(w, batch: Examples):
            output = model_fn.apply(w, batch.inputs)
            return criterion(output, batch.labels)

        self.batch_loss = batch_loss
        self.model_fn = model_fn
        self.batches = batches

    def __call__(self, w) -> float:
        """Evaluate the loss function at weights w."""
        def over_batch(batch): # loss over a batch
          return self.batch_loss(w, batch)
        return dataloop(over_batch, self.batches)

    def grad_and_value(self, w) -> Tuple[Array, float]: 
        """Return the gradient and loss value at weights w.
        
        Returns:
          gradient: Array
          loss: float
        """
        def over_batch(batch): # grad_and_value over a batch
          return grad_and_value(self.batch_loss)(w, batch)
        return dataloop(over_batch, self.batches)

    def D(self, w, order=1, *vs) -> Array:
        """Compute arbitrary higher-order derivatives.
        
        See documentation for D() in utils.py.
        """
        def over_batch(batch): # D over a batch
          return D(lambda w_: self.batch_loss(w_, batch), w, order, *vs)
        return dataloop(over_batch, self.batches)
        

def dataloop(avg_over_batch: Callable[[Examples], Any], batches: Iterable[Examples]):
    """Given averages over batches, compute average over dataset.
    
    Given a function that computes an average of f over an
    arbitrary minbatch, return the average of f over a full dataset.
        
    Args:
      avg_over_batch: a function which computes the average of some function f
        over an arbitrary minibatch.  this could have multiple outputs
      batches: a dataset in batches
    
    Returns:
      the average of f over the dataset
    """
    n_samples = sum(len(batch) for batch in batches)
    return _sum([_scale(avg_over_batch(batch), len(batch) / n_samples) for batch in batches])


# addition and multiplication with tuples

def _scale(x, c):
  """Multiply x by c, handling the case where x is a tuple."""
  return tuple(x_i * c for x_i in x) if isinstance(x, tuple) else x * c
  
def _add(x, y):
  """Add x and y, handling the case where both are tuples."""
  return tuple(x_i + y_i for (x_i, y_i) in zip(x, y)) if isinstance(x, tuple) else x+y

def _sum(xs):
  """Sum x's, handling the case where they are tuples."""
  return reduce(_add, xs)

import torch
from functools import wraps

"""Native PyTorch implementation of the LOBPCG algorithm for eigenvalue computation.

This code was copied (and translated into PyTorch) from Google's JAX implementation:
https://github.com/jax-ml/jax/blob/main/jax/experimental/sparse/linalg.py#L37-L105
"""

def torch_lobpcg(A, X, max_iter=100, tol=None):
    """Finds the top k eigenvalues/eigenvectors of the n x n linear operator A.
    
    Args:
      A (Callable: Array -> Array): function representing an [n x n] linear operator. 
        Passing in an [n x r] input should return an [n x r] output where A has
        been evaluated on each column of the input.
      X (Array): an initial guess for the top k eigenvectors, of shape [n x k].  This is
        how the function learns what k is.
      max_iter (int): the maximum number of LOBPCG iterations to run
      tol (float): the numerical tolerance
      
    Returns:
      top eigenvalues
      top eigenvectors
      number of iterations
    """
    n, k = X.shape
    
    A = create_safe_wrapper(A)

    if n < 4 * k:
        A_mat = A(torch.eye(n, dtype=X.dtype, device=X.device))
        evals, evecs = _eigh_ascending(A_mat)
        return evals[:k], evecs[:, :k], 1

    dt = X.dtype
    if tol is None:
        tol = torch.finfo(dt).eps

    X = _orthonormalize(X)
    P = _extend_basis(X, X.shape[1])
    AX = A(X)
    theta = torch.sum(X * AX, axis=0, keepdims=True)
    R = AX - theta * X
    converged = 0
    progress = f"0/0"

    pbar = trange(max_iter, desc=f"Converged: {converged}/{k} | Progress: {progress}")
    for i in pbar:
        if converged >= k:
            break
        R = _project_out(torch.concatenate((X, P), axis=1), R)
        XPR = torch.concatenate((X, P, R), axis=1)
        theta, Q = _rayleigh_ritz_orth(A, XPR)
        theta = theta[:k]
        B = Q[:, :k]
        normB = torch.linalg.norm(B, ord=2, axis=0, keepdims=True)
        B /= normB
        X = _mm(XPR, B)
        normX = torch.linalg.norm(X, ord=2, axis=0, keepdims=True)
        X /= normX
        q, _ = torch.linalg.qr(Q[:k, k:].T)
        diff_rayleigh_ortho = _mm(Q[:, k:], q)
        P = _mm(XPR, diff_rayleigh_ortho)
        normP = torch.linalg.norm(P, ord=2, axis=0, keepdims=True)
        P /= torch.where(normP == 0, 1.0, normP)
        AX = A(X)
        R = AX - theta[None, :] * X
        resid_norms = torch.linalg.norm(R, ord=2, axis=0)
        reltol = 10 * n * (torch.linalg.norm(AX, ord=2, axis=0) + theta)
        res_converged = resid_norms < tol * reltol
        progress = f"{resid_norms.sum():.5f}/{(tol * reltol).sum():.5f}"
        converged = torch.sum(res_converged)
        pbar.set_description(f"Converged: {converged}/{k} | Progress: {progress}")
    return theta, X, i

def _project_out(basis, U):
    for _ in range(2):
        U -= _mm(basis, _mm(basis.T, U))
        U = _orthonormalize(U)
    for _ in range(2):
        U -= _mm(basis, _mm(basis.T, U))
    normU = torch.linalg.norm(U, ord=2, axis=0, keepdims=True)
    U *= normU >= 0.99

    return U

def _rayleigh_ritz_orth(A, S):
    SAS = _mm(S.T, A(S))
    return _eigh_ascending(SAS)


def _orthonormalize(basis):
    for _ in range(2):
        basis = _svqb(basis)
    return basis


def _mm(a, b):
    return torch.matmul(a, b)


def _eigh_ascending(A):
    try:
        w, V = torch.linalg.eigh(A)
    except:
        print("uh oh")
        raise Exception("eigh failed")
    idx = torch.argsort(-w)
    return w[idx], V[:, idx]


def _svqb(X):
    norms = torch.linalg.norm(X, ord=2, axis=0, keepdims=True)
    X /= torch.where(norms == 0, 1.0, norms)
    inner = _mm(X.T, X)
    w, V = _eigh_ascending(inner)
    tau = torch.finfo(X.dtype).eps * w[0]
    padded = torch.maximum(w, tau)
    sqrted = torch.where(tau > 0, padded, 1.0) ** (-0.5)
    scaledV = V * sqrted[None, :]
    orthoX = _mm(X, scaledV)
    keep = ((w > tau) * (torch.diag(inner) > 0.0))[None, :]
    orthoX *= keep.type(orthoX.dtype)
    norms = torch.linalg.norm(orthoX, ord=2, axis=0, keepdims=True)
    keep *= (norms > 0.0).type(keep.dtype)
    orthoX /= torch.where(keep, norms, 1.0)
    return orthoX


def _extend_basis(X, m):
    n, k = X.shape
    Xupper, Xlower = X[:k], X[k:]
    u, s, vt = torch.linalg.svd(Xupper)
    y = torch.concatenate([Xupper + _mm(u, vt), Xlower], axis=0)
    other = torch.concatenate(
        [
            torch.eye(m, dtype=X.dtype, device=X.device),
            torch.zeros((n - k - m, m), dtype=X.dtype, device=X.device),
        ],
        axis=0,
    )
    w = _mm(y, vt.T * ((2 * (1 + s)) ** (-1 / 2))[None, :])
    h = -2 * torch.linalg.multi_dot([w, w[k:, :].T, other])
    h[k:] += other
    return h


# wrap the matvec function A with an error handler that, in the event
# of an OOM, returns the shape of the input tensor that triggered it
def create_safe_wrapper(A):
    @wraps(A)  # This preserves the metadata of the original function A
    def safe_A(tensor):
        try:
            return A(tensor)
        except torch.cuda.OutOfMemoryError as e:            
            raise torch.cuda.OutOfMemoryError(
                f"{str(e)}\nTensor shape that caused the OOM: {tuple(tensor.shape)}"
            )
    
    return safe_A

from typing import Any, Optional, Tuple, Dict

import numpy as np
import torch
from scipy.sparse import linalg as spla
from torch.func import vmap

Preconditioner = Any

Array = Any

"""Eigenvalue solvers."""


def compute_eigs(loss_fn: LossFunction, w: Array, neigs: int = None, warm_start_eigenvectors: Array = None,
                P: Optional[Preconditioner] = None, return_sym_evecs: bool = False, solver: str = "lobpcg",
                tol: float = 1e-10, chunk_size=-1) -> Tuple[Array, Array, Dict]:
    """Computes top eigenvectors/eigenvalues of the Hessian (or preconditioned Hessian).
    
    If P is None, returns the top eigenpairs of the Hessian H(w).  If P is non-None,
    returns the top eigenpairs of the preconditioned Hessian P^{-1} H(w).
    
    In the latter case, if return_sym_evecs=True, it returns the eigenvectors of the 
    symmetric matrix P^{-1/2} H(w) P^{-1/2}.  If return_sym_evecs=False, it returns the 
    right eigenvectors of P^{-1} H(w).
        
    To specify the number of eigenpairs to compute, the user must pass in either `n_eigs` or `warm_start_eigenvectors`.
    In the former case, we randomly initialize the warmstart eigenvectors.  In the latter case, we use the provided ones.
    
    Args:
      loss_fn: the loss function
      w: the weights at which to compute the Hessian eigenvectors
      neigs: if set to non-None, compute this many eigs
      warm_start_eigenvectors: if set to non-None, warm start the solver from this array of eigenvectors
      P: the optional preconditioner
      return_sym_evecs: if true, return eigenvectors of P^{-1/2} H P^{-1/2}; otherwise, return right eigenvectors of P^(-1) H
      solver: either 'lobpcg' (runs custom lobpcb implementation) or 'scipy' (runs scipy built-in lanzcos)
      tol: the numerical tolerance for the eigenvalue solver
      chunk_size: the max number of HVP's that we attempt to do on-device concurrently (-1 means no bound)
      return_sym_evecs: if true, return eigenvectors of P^{-1/2} H P^{-1/2}; otherwise, return right eigenvectors of P^(-1) H
                
    Returns:
      eigenvalues (Array)
      eigenvectors (Array)
      matvec_count (int): the number of matrix-vector products that were used
    """
    assert neigs is not None or warm_start_eigenvectors is not None
    
    if warm_start_eigenvectors is None:
        warm_start_eigenvectors = _initialize_eigenvectors(len(w), neigs, w)
    
    P_inv_sqrt = (lambda x: x) if P is None else P.pow(-1 / 2)
    
    matvec_count = 0

    def matvec(v):
        nonlocal matvec_count
        matvec_count += np.prod(v.shape[1:])        
        _matvec = lambda v: P_inv_sqrt(loss_fn.D(w, 2, P_inv_sqrt(v)))
        _matvec = torch.func.vmap(_matvec, 1, 1, chunk_size=chunk_size)
        return _matvec(v)
    
    # switch from -1 convention (our code) to None convention (PyTorch)
    if chunk_size == -1:
        chunk_size = None
        
    log = {}

    if solver == "lobpcg":
        eigenvalues, eigenvectors, n_iter = torch_lobpcg(matvec, warm_start_eigenvectors, tol=tol)
        log['n_iter'] = n_iter
    elif solver == "scipy":
        eigenvalues, eigenvectors = scipy_eig(matvec, warm_start_eigenvectors)
    else:
        raise Exception(f"unknown solver {solver}, must be lobpcg or scipy")
    
    log['matvec_count'] = matvec_count
    
    if not return_sym_evecs:
        eigenvectors = vmap(P_inv_sqrt, 1, 1)(eigenvectors)
    
    return eigenvalues, eigenvectors, log


def _initialize_eigenvectors(nparams: int, n_eigs: int, array: Array):
    """Initialize eigenvectors for lobpcg iteration.
    
    Args:
      n_eigs: number of eigenvectors
      nparams: number of parameters in the net. i.e. dimension of each eigenvector
      array: an example array, which we use for its dtype and device
    """
    return torch.randn((nparams, n_eigs), dtype=array.dtype, device=array.device)


    
class WarmStartEigSolver:
    """A Hessian eigenvalue solver that warm-starts from the last computed eigenvectors.
    
    Initially, the solver tracks the top `n_eigs_initial` eigenpairs.  If track_threshold is not None,
    then whenever the lowest tracked eigenvalue goes above track_threshold, then we start tracking
    another eigenvalue, so as to ensure that we are always tracking all eigenvalues >= track_threshold.
    
    If you want to just track a fixed number of eigenvectors, then simply leave track_threshold as None.
    """
    
    def __init__(self, loss_fn: LossFunction, w_example: Array,
                 initial_neigs: int = 1, return_sym_evecs=False, solver: str = "lobpcg",
                 tol: float = 1e-10, chunk_size: int = -1, track_threshold: float = None):
        """Initialize the eigenvalue solver.
        
        Args:
          loss_fn: the loss function
          w_example: an example of a weight tensor (we will use this only for its shape information)
          initial_neigs: initial number of eigenvalues to track
          solver: either 'lobpcg' (runs custom lobpcb implementation) or 'scipy' (runs scipy built-in lanzcos)
          tol: the numerical tolerance for the eigenvalue solver
          return_sym_evecs: if true, return eigenvectors of the symmetric matrix P^{-1/2} H P^{-1/2};
                            otherwise, return the right eigenvectors of P^(-1) H
          chunk_size: max num of HVP's to try to do on the GPU at once
          track_threshold: if set to non-None, track all eigenvalues greater than this value
        """
        self.loss_fn = loss_fn
        self.solver = solver
        self.tol = tol
        self.return_sym_evecs = return_sym_evecs
        self.n_eigs = initial_neigs
        self.chunk_size = chunk_size
        self.track_threshold = track_threshold
        
        if initial_neigs == 0:
            raise ValueError("initial_neigs must be > 0")
        
        # Eigenvectors that we keep around for warm-starting the eigenvalue solver.
        # These are eigenvectors of the 'symmetric' preconditioned Hessian P^{-1/2} H P^{-1/2}.
        self.symU = torch.randn((len(w_example), 0), dtype=w_example.dtype, device=w_example.device)

    def update(self, w: Array, P: Optional[Preconditioner] = None) -> Tuple[Array, Array, Dict]:
        """Re-run the Hessian eigenvalue solver.
        
        Args:
          w: the new weights
          
        Returns:
          eigs: the new eigenvalues
          U: the new eigenvectors
          logs: logs for eigenvalue solving
        """
        # keep growing the number of estimated eigenvalues until the smallest
        # estimated eigenvalue is below self.track_threshold
        while True:
            
            # add columns to symU if self.n_eigs exceeds the current number of columns
            if self.n_eigs > self.symU.shape[1]:
                new_k = self.n_eigs - self.symU.shape[1]
                new_vecs = _initialize_eigenvectors(self.symU.shape[0], new_k, self.symU)
                self.symU = torch.cat([self.symU, new_vecs], dim=1)

            # compute the new eigenvalues and eigenvectors
            eigs, symU, log = compute_eigs(
                self.loss_fn, w, P=P, return_sym_evecs=self.return_sym_evecs, warm_start_eigenvectors=self.symU,
                solver=self.solver, tol=self.tol, chunk_size=self.chunk_size)

            # break if we aren't enforcing a track threshold
            # or our smallest estimated eigenvalue is below this threshold
            if (self.track_threshold is None) or (eigs.min() < self.track_threshold):
                break
        
            # increment number of eigenvalues to track
            self.n_eigs += 1
            print(f"tracking {self.n_eigs} eigenvalues now") 
            
        # align the new eigenvectors with the last eigenvectors (this only really works when there is 1 unstable eigenvector)
        self.symU = align_evecs(symU, self.symU)
            
        # convert to right eigenvectors if appropriate
        if self.return_sym_evecs:
            eigenvectors = self.symU
        else:
            P_inv_sqrt = (lambda x: x) if P is None else P.pow(-1 / 2)
            eigenvectors = vmap(P_inv_sqrt, 1, 1)(self.symU)
            
        return eigs, eigenvectors, log


def scipy_eig(matvec, U):
    """Wraps scipy's Lanczos eigenvalue solver."""
    dim, n_eig = U.shape
    dtype = U.dtype
    device = U.device

    def np_matvec(v):
        v = torch.tensor(v, dtype=U.dtype, device=U.device)
        return matvec(v).cpu().numpy()

    op = spla.LinearOperator((dim, dim), matvec=np_matvec, dtype=np.float32)
    eigs, U = spla.eigsh(op, k=n_eig, which="LA")
    eigs, U = eigs[::-1], U[:, ::-1]
    eigs = torch.tensor(eigs.copy(), dtype=dtype, device=device)
    U = torch.tensor(U.copy(), dtype=dtype, device=device)
    return eigs, U

"""Helper functions"""

def align_evecs(U, refU):
    signs = torch.sign(torch.einsum("ij,ij->j", U, refU))
    return torch.einsum("ij,j->ij", U, signs)