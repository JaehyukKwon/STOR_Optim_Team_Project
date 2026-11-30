"""Small Hock-Schittkowski problems with an S2MPJ-style interface, for testing only.

Conventions copied from S2MPJ: x is an (n,1) column, gradients/constraints are
columns, Jacobians and Hessians are scipy.sparse, and the Lagrangian is
L(x,y) = f(x) + y^T c(x).  Constraint constants live in clower/cupper.
"""
import numpy as np
import scipy.sparse as sp

BIG = 1e20


class _Base:
    def _x(self, x):
        return np.asarray(x, float).reshape(-1)

    def fx(self, x):
        return self.f(self._x(x))

    def fgx(self, x):
        x = self._x(x)
        return self.f(x), self.g(x).reshape(-1, 1)

    def fgHx(self, x):
        x = self._x(x)
        return self.f(x), self.g(x).reshape(-1, 1), sp.csr_matrix(self.H(x))

    def fHxv(self, x, v):
        return (self.H(self._x(x)) @ np.asarray(v, float).reshape(-1)).reshape(-1, 1)

    def cx(self, x):
        return self.c(self._x(x)).reshape(-1, 1)

    def cJx(self, x):
        x = self._x(x)
        return self.c(x).reshape(-1, 1), sp.csr_matrix(self.J(x))

    def cJHx(self, x):
        x = self._x(x)
        return self.c(x).reshape(-1, 1), sp.csr_matrix(self.J(x)), [sp.csr_matrix(Hi) for Hi in self.cH(x)]

    def LgHxy(self, x, y):
        x = self._x(x); y = np.asarray(y, float).reshape(-1)
        L = self.f(x) + y @ self.c(x)
        gL = self.g(x) + self.J(x).T @ y
        HL = self.H(x) + sum(yi * Hi for yi, Hi in zip(y, self.cH(x)))
        return L, gL.reshape(-1, 1), sp.csr_matrix(HL)


class HS6(_Base):
    """min (1-x1)^2  s.t. 10(x2 - x1^2) = 0.  f* = 0 at (1,1).  Equality only."""
    name, fstar = "HS6", 0.0
    def __init__(self):
        self.n, self.m = 2, 1
        self.x0 = np.array([[-1.2], [1.0]])
        self.xlower = np.full((2, 1), -np.inf); self.xupper = np.full((2, 1), np.inf)
        self.clower = np.zeros((1, 1)); self.cupper = np.zeros((1, 1))
    f = staticmethod(lambda x: (1 - x[0])**2)
    g = staticmethod(lambda x: np.array([-2 * (1 - x[0]), 0.0]))
    H = staticmethod(lambda x: np.array([[2.0, 0], [0, 0]]))
    c = staticmethod(lambda x: np.array([10 * (x[1] - x[0]**2)]))
    J = staticmethod(lambda x: np.array([[-20 * x[0], 10.0]]))
    cH = staticmethod(lambda x: [np.array([[-20.0, 0], [0, 0]])])


class HS7(_Base):
    """min log(1+x1^2) - x2  s.t. (1+x1^2)^2 + x2^2 = 4.  f* = -sqrt(3).
    Equality with a nonzero right-hand side (stored in clower = cupper = 4)."""
    name, fstar = "HS7", -np.sqrt(3)
    def __init__(self):
        self.n, self.m = 2, 1
        self.x0 = np.array([[2.0], [2.0]])
        self.xlower = np.full((2, 1), -np.inf); self.xupper = np.full((2, 1), np.inf)
        self.clower = np.full((1, 1), 4.0); self.cupper = np.full((1, 1), 4.0)
    f = staticmethod(lambda x: np.log(1 + x[0]**2) - x[1])
    g = staticmethod(lambda x: np.array([2 * x[0] / (1 + x[0]**2), -1.0]))
    H = staticmethod(lambda x: np.array([[2 * (1 - x[0]**2) / (1 + x[0]**2)**2, 0], [0, 0]]))
    c = staticmethod(lambda x: np.array([(1 + x[0]**2)**2 + x[1]**2]))
    J = staticmethod(lambda x: np.array([[4 * x[0] * (1 + x[0]**2), 2 * x[1]]]))
    cH = staticmethod(lambda x: [np.array([[4 + 12 * x[0]**2, 0], [0, 2.0]])])


class HS35(_Base):
    """Convex QP with x >= 0 and x1 + x2 + 2 x3 <= 3.  f* = 1/9."""
    name, fstar = "HS35", 1 / 9
    def __init__(self):
        self.n, self.m = 3, 1
        self.x0 = np.full((3, 1), 0.5)
        self.xlower = np.zeros((3, 1)); self.xupper = np.full((3, 1), np.inf)
        self.clower = np.full((1, 1), -BIG); self.cupper = np.full((1, 1), 3.0)
    Q = np.array([[4.0, 2, 2], [2, 4, 0], [2, 0, 2]])
    def f(self, x): return 9 - 8 * x[0] - 6 * x[1] - 4 * x[2] + 0.5 * x @ self.Q @ x
    def g(self, x): return np.array([-8.0, -6, -4]) + self.Q @ x
    def H(self, x): return self.Q
    c = staticmethod(lambda x: np.array([x[0] + x[1] + 2 * x[2]]))
    J = staticmethod(lambda x: np.array([[1.0, 1, 2]]))
    cH = staticmethod(lambda x: [np.zeros((3, 3))])


class HS43(_Base):
    """Rosen-Suzuki: 3 nonlinear inequalities.  f* = -44 at (0,1,2,-1)."""
    name, fstar = "HS43", -44.0
    def __init__(self):
        self.n, self.m = 4, 3
        self.x0 = np.zeros((4, 1))
        self.xlower = np.full((4, 1), -np.inf); self.xupper = np.full((4, 1), np.inf)
        self.clower = np.full((3, 1), -BIG); self.cupper = np.array([[8.0], [10.0], [5.0]])
    D = np.diag([2.0, 2, 4, 2]); b = np.array([-5.0, -5, -21, 7])
    def f(self, x): return 0.5 * x @ self.D @ x + self.b @ x
    def g(self, x): return self.D @ x + self.b
    def H(self, x): return self.D
    # written as  q_i(x) <= rhs_i
    A2 = [np.diag([2.0, 2, 2, 2]), np.diag([2.0, 4, 2, 4]), np.diag([4.0, 2, 2, 0])]
    lin = [np.array([1.0, -1, 1, -1]), np.array([-1.0, 0, 0, -1]), np.array([2.0, -1, 0, -1])]
    def c(self, x): return np.array([0.5 * x @ A @ x + l @ x for A, l in zip(self.A2, self.lin)])
    def J(self, x): return np.array([A @ x + l for A, l in zip(self.A2, self.lin)])
    def cH(self, x): return list(self.A2)


class HS71(_Base):
    """min x1 x4 (x1+x2+x3) + x3  s.t. x1x2x3x4 >= 25, sum x^2 = 40, 1 <= x <= 5.
    f* = 17.0140173.  Equality + inequality + bounds."""
    name, fstar = "HS71", 17.0140172892
    def __init__(self):
        self.n, self.m = 4, 2
        self.x0 = np.array([[1.0], [5], [5], [1]])
        self.xlower = np.ones((4, 1)); self.xupper = np.full((4, 1), 5.0)
        self.clower = np.array([[25.0], [40.0]]); self.cupper = np.array([[BIG], [40.0]])
    def f(self, x): return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
    def g(self, x):
        s = x[0] + x[1] + x[2]
        return np.array([x[3] * (s + x[0]), x[0] * x[3], x[0] * x[3] + 1, x[0] * s])
    def H(self, x):
        s = x[0] + x[1] + x[2]
        return np.array([[2 * x[3], x[3], x[3], 2 * x[0] + x[1] + x[2]],
                         [x[3], 0, 0, x[0]],
                         [x[3], 0, 0, x[0]],
                         [2 * x[0] + x[1] + x[2], x[0], x[0], 0]])
    def c(self, x): return np.array([np.prod(x), x @ x])
    def J(self, x):
        p = [x[1] * x[2] * x[3], x[0] * x[2] * x[3], x[0] * x[1] * x[3], x[0] * x[1] * x[2]]
        return np.array([p, 2 * x])
    def cH(self, x):
        a, b, c, d = x
        H1 = np.array([[0, c * d, b * d, b * c], [c * d, 0, a * d, a * c],
                       [b * d, a * d, 0, a * b], [b * c, a * c, a * b, 0]])
        return [H1, 2 * np.eye(4)]


ALL = [HS6, HS7, HS35, HS43, HS71]


def check_derivatives(P, seed=0, h=1e-6):
    """Central finite-difference check of g, J and the Lagrangian Hessian."""
    rng = np.random.default_rng(seed)
    x = P._x(P.x0) + 0.3 * rng.standard_normal(P.n) + 1.0
    y = rng.standard_normal(P.m)
    E = np.eye(P.n)
    gfd = np.array([(P.f(x + h * e) - P.f(x - h * e)) / (2 * h) for e in E])
    Jfd = np.array([(P.c(x + h * e) - P.c(x - h * e)) / (2 * h) for e in E]).T
    gl = lambda z: P.g(z) + P.J(z).T @ y
    Hfd = np.array([(gl(x + h * e) - gl(x - h * e)) / (2 * h) for e in E])
    _, _, HL = P.LgHxy(x, y)
    return (np.abs(gfd - P.g(x)).max(), np.abs(Jfd - P.J(x)).max(), np.abs(Hfd - HL.toarray()).max())


if __name__ == "__main__":
    for cls in ALL:
        print(cls.name, ["%.1e" % e for e in check_derivatives(cls())])
