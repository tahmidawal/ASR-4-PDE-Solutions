"""
Finite Element Method solver for Poisson equation with Dirichlet BC
Uses scikit-fem for accurate numerical solutions
"""

import numpy as np
from typing import Literal, Tuple
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


BCType = Literal['dirichlet', 'neumann']


class StructuredGridFEMPoisson:
    """
    Poisson solver on a structured grid over domain [-1, 1] x [-1, 1].

    Supports:
    - Dirichlet: u = 0 on boundary
    - Neumann: ∂u/∂n = 0 on boundary (homogeneous), with mean-zero fix

    The discretization uses the standard 5-point stencil, which for a uniform grid
    matches Q1 FEM on rectangles and second-order FD.
    """

    def __init__(self, resolution: int, bc_type: BCType = 'dirichlet') -> None:
        if resolution < 3:
            raise ValueError('resolution must be >= 3')
        if bc_type not in ('dirichlet', 'neumann'):
            raise ValueError("bc_type must be 'dirichlet' or 'neumann'")
        self.resolution = resolution
        self.bc_type = bc_type
        self.h = 2.0 / (resolution - 1)  # grid spacing on [-1,1]

    def _flatten(self, i: int, j: int) -> int:
        return i * self.resolution + j

    def _assemble_dirichlet(self, f: np.ndarray) -> Tuple[csr_matrix, np.ndarray]:
        """
        Assemble system for Dirichlet u=0 on boundary using interior unknowns only.
        """
        n = self.resolution
        h2 = self.h * self.h

        # Map interior (1..n-2, 1..n-2) to unknown index
        idx_map = -np.ones((n, n), dtype=int)
        counter = 0
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                idx_map[i, j] = counter
                counter += 1
        m = counter

        A = lil_matrix((m, m), dtype=np.float64)
        b = np.zeros(m, dtype=np.float64)

        for i in range(1, n - 1):
            for j in range(1, n - 1):
                row = idx_map[i, j]
                # 4/h^2 on center
                A[row, row] = 4.0 / h2
                # -1/h^2 to neighbors
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ii, jj = i + di, j + dj
                    if 1 <= ii <= n - 2 and 1 <= jj <= n - 2:
                        A[row, idx_map[ii, jj]] = -1.0 / h2
                    else:
                        # neighbor is boundary with u=0 ⇒ contribution goes to RHS (but value is 0)
                        pass
                b[row] = f[i, j]

        return A.tocsr(), b

    def _assemble_neumann(self, f: np.ndarray) -> Tuple[csr_matrix, np.ndarray]:
        """
        Assemble system for homogeneous Neumann (zero-flux) on all boundaries
        using mirrored ghost nodes (∂u/∂n = 0 ⇒ u_ghost = u_adjacent).

        The system is singular (nullspace consists of constants). We resolve by
        pinning one node to zero (then subtract mean after solving).
        """
        n = self.resolution
        h2 = self.h * self.h
        m = n * n

        A = lil_matrix((m, m), dtype=np.float64)
        b = np.zeros(m, dtype=np.float64)

        def add_coeff(ii: int, jj: int, val: float, row: int) -> None:
            A[row, ii * n + jj] += val

        for i in range(n):
            for j in range(n):
                row = i * n + j

                # Determine neighbors with Neumann reflection at boundaries
                # Start with center coefficient; we'll accumulate neighbor contributions
                center = 0.0

                # Left neighbor (i-1, j)
                if i - 1 >= 0:
                    add_coeff(i - 1, j, -1.0 / h2, row)
                    center += 1.0 / h2
                else:
                    # Mirror: u_{-1,j} = u_{1,j}
                    if i + 1 < n:
                        add_coeff(i + 1, j, -1.0 / h2, row)
                        center += 1.0 / h2

                # Right neighbor (i+1, j)
                if i + 1 < n:
                    add_coeff(i + 1, j, -1.0 / h2, row)
                    center += 1.0 / h2
                else:
                    if i - 1 >= 0:
                        add_coeff(i - 1, j, -1.0 / h2, row)
                        center += 1.0 / h2

                # Bottom neighbor (i, j-1)
                if j - 1 >= 0:
                    add_coeff(i, j - 1, -1.0 / h2, row)
                    center += 1.0 / h2
                else:
                    if j + 1 < n:
                        add_coeff(i, j + 1, -1.0 / h2, row)
                        center += 1.0 / h2

                # Top neighbor (i, j+1)
                if j + 1 < n:
                    add_coeff(i, j + 1, -1.0 / h2, row)
                    center += 1.0 / h2
                else:
                    if j - 1 >= 0:
                        add_coeff(i, j - 1, -1.0 / h2, row)
                        center += 1.0 / h2

                add_coeff(i, j, center, row)
                b[row] = f[i, j]

        # Pin a reference node to break singularity
        ref = (n // 2) * n + (n // 2)
        A[ref, :] = 0.0
        A[:, ref] = 0.0
        A[ref, ref] = 1.0
        b[ref] = 0.0

        return A.tocsr(), b

    def solve(self, source: np.ndarray) -> np.ndarray:
        """
        Solve ∇² u = source on the structured grid.

        Args:
            source: array of shape (resolution, resolution)

        Returns:
            u: array of shape (resolution, resolution)
        """
        if source.shape != (self.resolution, self.resolution):
            raise ValueError(
                f"source must be shape ({self.resolution}, {self.resolution}), got {source.shape}"
            )

        # For Neumann, enforce compatibility by removing mean from source
        f = np.asarray(source, dtype=np.float64)
        if self.bc_type == 'neumann':
            f = f - f.mean()

        if self.bc_type == 'dirichlet':
            A, b = self._assemble_dirichlet(f)
            u_vec = spsolve(A, b)
            # map interior back to full grid with zeros on boundary
            u = np.zeros_like(f)
            n = self.resolution
            counter = 0
            for i in range(1, n - 1):
                for j in range(1, n - 1):
                    u[i, j] = u_vec[counter]
                    counter += 1
        else:
            A, b = self._assemble_neumann(f)
            u_vec = spsolve(A, b)
            u = u_vec.reshape(self.resolution, self.resolution)
            # Remove mean to enforce mean-zero representative
            u = u - u.mean()

        return u