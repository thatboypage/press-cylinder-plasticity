"""Small-strain elastoplastic finite element solver (von Mises plasticity, linear isotropic hardening).

Written from scratch in NumPy/SciPy. Two-dimensional problems:
  * 'plane_strain'  (x, y)            strain vector [exx, eyy, ezz(=0), gxy]
  * 'axisym'        (r, z), about z    strain vector [err, ezz, ett(=u_r/r), grz]
Elements: 8-node serendipity quadrilaterals (Q8), 2x2 Gauss points (reduced integration, which avoids volumetric
locking under nearly incompressible plastic flow), or 4-node quadrilaterals (Q4) with full 2x2 integration.
Material update: radial return mapping (fully implicit backward Euler) with the consistent elastoplastic tangent,
so the global Newton-Raphson iterations converge quadratically.
Units: N, mm, MPa.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

M = np.array([1.0, 1.0, 1.0, 0.0])                      # volumetric projector (Voigt)
IDEV = np.diag([1.0, 1.0, 1.0, 0.5]) - np.outer(M, M) / 3  # deviatoric projector: engineering strain -> tensor strain


# --------------------------------------------------------------------------------------------- material
class VonMises:
    def __init__(self, E, nu, sy, H=0.0):
        self.E, self.nu, self.sy, self.H = E, nu, sy, H
        self.G = E / (2 * (1 + nu))
        self.K = E / (3 * (1 - 2 * nu))
        self.De = self.K * np.outer(M, M) + 2 * self.G * IDEV

    def update(self, eps, eps_p, alpha):
        """Return mapping. eps, eps_p: engineering-shear Voigt strains. Returns stress, eps_p_new, alpha_new, D_alg, yielded."""
        G, H = self.G, self.H
        sig_tr = self.De @ (eps - eps_p)
        p = sig_tr[:3].mean()
        s = sig_tr - p * M
        norm_s = np.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2 + 2 * s[3] ** 2)
        q = np.sqrt(1.5) * norm_s
        f = q - (self.sy + H * alpha)
        if f <= 1e-10 * self.sy:
            return sig_tr, eps_p, alpha, self.De, False
        dg = f / (3 * G + H)                                     # plastic multiplier (equivalent plastic strain increment)
        n = s / norm_s                                            # unit flow direction (tensor components)
        sig = sig_tr - 2 * G * dg * np.sqrt(1.5) * n
        flow_eng = np.sqrt(1.5) * n * np.array([1, 1, 1, 2])      # plastic strain direction in engineering components
        eps_p_new = eps_p + dg * flow_eng
        D = (self.K * np.outer(M, M) + 2 * G * (1 - 3 * G * dg / q) * IDEV
             + 6 * G ** 2 * (dg / q - 1 / (3 * G + H)) * np.outer(n, n))
        return sig, eps_p_new, alpha + dg, D, True


def von_mises(sig):
    s = sig[..., :3] - sig[..., :3].mean(-1, keepdims=True)
    return np.sqrt(1.5 * ((s ** 2).sum(-1) + 2 * sig[..., 3] ** 2))


# --------------------------------------------------------------------------------------------- elements
def shape(etype, xi, eta):
    if etype == 'Q4':
        xs, es = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
        N = 0.25 * (1 + xs * xi) * (1 + es * eta)
        dN = np.vstack([0.25 * xs * (1 + es * eta), 0.25 * es * (1 + xs * xi)])
        return N, dN
    xs = np.array([-1, 1, 1, -1, 0, 1, 0, -1]); es = np.array([-1, -1, 1, 1, -1, 0, 1, 0])
    N = np.zeros(8); dN = np.zeros((2, 8))
    for i in range(4):
        N[i] = 0.25 * (1 + xs[i] * xi) * (1 + es[i] * eta) * (xs[i] * xi + es[i] * eta - 1)
        dN[0, i] = 0.25 * xs[i] * (1 + es[i] * eta) * (2 * xs[i] * xi + es[i] * eta)
        dN[1, i] = 0.25 * es[i] * (1 + xs[i] * xi) * (xs[i] * xi + 2 * es[i] * eta)
    for i in (4, 6):
        N[i] = 0.5 * (1 - xi ** 2) * (1 + es[i] * eta)
        dN[0, i] = -xi * (1 + es[i] * eta); dN[1, i] = 0.5 * es[i] * (1 - xi ** 2)
    for i in (5, 7):
        N[i] = 0.5 * (1 + xs[i] * xi) * (1 - eta ** 2)
        dN[0, i] = 0.5 * xs[i] * (1 - eta ** 2); dN[1, i] = -eta * (1 + xs[i] * xi)
    return N, dN


GP2 = [(-1 / np.sqrt(3), -1 / np.sqrt(3)), (1 / np.sqrt(3), -1 / np.sqrt(3)),
       (1 / np.sqrt(3), 1 / np.sqrt(3)), (-1 / np.sqrt(3), 1 / np.sqrt(3))]


# --------------------------------------------------------------------------------------------- model
class Model:
    """nodes (n,2), elems (ne, 4|8) node indices. dofmap (n,2) maps each node dof to a global equation number, which lets
    several dofs share one unknown (used to keep the top of an axisymmetric strip plane)."""

    def __init__(self, nodes, elems, mat, kind='plane_strain', etype='Q8', dofmap=None):
        self.X, self.E, self.mat, self.kind, self.etype = np.asarray(nodes, float), np.asarray(elems), mat, kind, etype
        self.dofmap = np.arange(2 * len(nodes)).reshape(-1, 2) if dofmap is None else dofmap
        self.ndof = int(self.dofmap.max()) + 1
        ng = len(GP2)
        self.B, self.w, self.gx = [], [], []                       # precomputed B matrices, weights, gauss point coords
        for el in self.E:
            Xe = self.X[el]
            Bs, ws, xs = [], [], []
            for xi, eta in GP2:
                N, dN = shape(etype, xi, eta)
                J = dN @ Xe
                dNx = np.linalg.solve(J, dN)
                x = N @ Xe
                B = np.zeros((4, 2 * len(el)))
                B[0, 0::2] = dNx[0]; B[1, 1::2] = dNx[1]
                B[3, 0::2] = dNx[1]; B[3, 1::2] = dNx[0]
                w = np.linalg.det(J)
                if kind == 'axisym':
                    B[2, 0::2] = N / x[0]; w *= x[0]               # per radian of circumference
                Bs.append(B); ws.append(w); xs.append(x)
            self.B.append(Bs); self.w.append(ws); self.gx.append(xs)
        self.B, self.w, self.gx = np.array(self.B), np.array(self.w), np.array(self.gx)
        ne = len(self.E)
        self.eps_p = np.zeros((ne, ng, 4)); self.alpha = np.zeros((ne, ng))
        self.sig = np.zeros((ne, ng, 4)); self.yielded = np.zeros((ne, ng), bool)
        self.edofs = np.array([self.dofmap[el].ravel() for el in self.E])

    def internal(self, u, commit=False):
        ne, ng = self.alpha.shape
        nd = self.edofs.shape[1]
        rows, cols, vals = [], [], []
        f = np.zeros(self.ndof)
        new = (np.zeros_like(self.eps_p), np.zeros_like(self.alpha), np.zeros_like(self.sig), np.zeros_like(self.yielded))
        for e in range(ne):
            ue = u[self.edofs[e]]
            Ke = np.zeros((nd, nd)); fe = np.zeros(nd)
            for g in range(ng):
                B, w = self.B[e, g], self.w[e, g]
                s, ep, al, D, y = self.mat.update(B @ ue, self.eps_p[e, g], self.alpha[e, g])
                Ke += w * B.T @ D @ B; fe += w * B.T @ s
                new[0][e, g], new[1][e, g], new[2][e, g], new[3][e, g] = ep, al, s, y
            np.add.at(f, self.edofs[e], fe)
            rows.append(np.repeat(self.edofs[e], nd)); cols.append(np.tile(self.edofs[e], nd)); vals.append(Ke.ravel())
        K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.ndof, self.ndof))
        if commit:
            self.eps_p, self.alpha, self.sig, self.yielded = new
        return f, K, new

    def solve_increment(self, u, fext, fixed, tol=1e-10, maxit=25):
        """Newton-Raphson for one load level. Returns u and the list of relative residual norms."""
        free = np.setdiff1d(np.arange(self.ndof), fixed)
        hist = []
        self.fref = max(getattr(self, 'fref', 0.0), np.linalg.norm(fext[free]))   # largest load so far (unloading to 0)
        for it in range(maxit):
            fint, K, _ = self.internal(u)
            r = fext - fint
            nr = np.linalg.norm(r[free]) / max(self.fref, 1e-30)
            hist.append(nr)
            if nr < tol:
                break
            du = spla.spsolve(K[free][:, free].tocsc(), r[free])
            u[free] += du
        else:
            raise RuntimeError(f'Newton did not converge: {hist[-3:]}')
        self.internal(u, commit=True)
        return u, hist


# --------------------------------------------------------------------------------------------- meshes and loads
def quad_mesh(nx, ny, mapping, etype='Q8'):
    """Structured mesh of the unit square (s, t) in [0,1]^2 mapped by mapping(s, t) -> (x, y)."""
    if etype == 'Q4':
        S, T = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1), indexing='ij')
        idx = np.arange(S.size).reshape(S.shape)
        el = [[idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]] for i in range(nx) for j in range(ny)]
    else:
        S, T = np.meshgrid(np.linspace(0, 1, 2 * nx + 1), np.linspace(0, 1, 2 * ny + 1), indexing='ij')
        full = np.arange(S.size).reshape(S.shape)
        keep = ~((np.arange(2 * nx + 1)[:, None] % 2 == 1) & (np.arange(2 * ny + 1)[None, :] % 2 == 1))
        idx = -np.ones_like(full); idx[keep] = np.arange(keep.sum())
        S, T = S[keep], T[keep]
        el = []
        for i in range(nx):
            for j in range(ny):
                a, b = 2 * i, 2 * j
                el.append([idx[a, b], idx[a + 2, b], idx[a + 2, b + 2], idx[a, b + 2],
                           idx[a + 1, b], idx[a + 2, b + 1], idx[a + 1, b + 2], idx[a, b + 1]])
        S, T = S.ravel(), T.ravel()
    x, y = mapping(S.ravel(), T.ravel())
    return np.c_[x, y], np.array(el), S.ravel(), T.ravel()


def edge_pressure(model, edge_nodes_list, p, sign=1.0):
    """Consistent nodal forces for a normal pressure p on element edges. Each entry lists the edge's nodes in order
    (2 for Q4, 3 for Q8 with the mid-side node in the middle). Force acts along the edge normal (rotated tangent)
    times sign; in axisymmetry the integrand is weighted by r."""
    f = np.zeros(model.ndof)
    g, w = np.array([-np.sqrt(0.6), 0, np.sqrt(0.6)]), np.array([5, 8, 5]) / 9
    for nodes in edge_nodes_list:
        Xe = model.X[nodes]
        for xi, wi in zip(g, w):
            if len(nodes) == 3:
                N = np.array([xi * (xi - 1) / 2, xi * (xi + 1) / 2, 1 - xi ** 2])[[0, 2, 1]]
                dN = np.array([xi - 0.5, xi + 0.5, -2 * xi])[[0, 2, 1]]
            else:
                N = np.array([(1 - xi) / 2, (1 + xi) / 2]); dN = np.array([-0.5, 0.5])
            x, t = N @ Xe, dN @ Xe
            n = sign * np.array([t[1], -t[0]])                     # |n| = |t| = ds/dxi
            weight = wi * (x[0] if model.kind == 'axisym' else 1.0)
            for a, node in enumerate(nodes):
                f[model.dofmap[node]] += p * N[a] * n * weight
    return f
