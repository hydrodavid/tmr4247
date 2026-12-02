"""
Radiation + diffraction for a 2D floating body (infinite depth), built on
bem2d_greens.py.  Time dependence exp(-i w t).

DOFs (index): 0 = sway (x), 1 = heave (z), 2 = roll (about ref point, +ve CCW).
Generalised normal  N = (n_bx, n_bz, x' n_bz - z' n_bx),  n_b = out of body,
(x', z') measured from the reference point.

Incident wave (elevation  eta = amp * exp(iKx - i w t)):
    phi_I = c * exp(K z + i K x),   c = -i g amp / w
(c is purely imaginary so that eta = (i w/g) phi_I = amp exp(iKx).  If you use
phi_I = (g amp/w) exp(Kz+iKx) as written, the wave elevation is shifted by 90
degrees: multiply c by i.  Force magnitudes are unaffected, phases shift.)

BVPs on the body (n = into body = -n_b, the solver's convention):
    radiation  phi_j :  d phi_j/dn_b = -i w N_j
    diffraction phi_D:  d phi_D/dn_b = - d phi_I/dn_b
all with   pi phi - D phi = -S dphi/dn.
"""
import numpy as np
from bem2d_greens import assemble, midship_section


def far_field(phi, phin, mid, n, L, K):
    """
    Far-field coefficients of a potential that radiates outward:
        phi -> C+ exp(Kz + iKx)  (x -> +inf),   C- exp(Kz - iKx)  (x -> -inf)
    phi, phin : phi and dphi/dn (n = into body) on the panels.
    """
    x, z = mid[:, 0], mid[:, 1]
    out = {}
    for name, s in (("+", +1), ("-", -1)):
        integrand = (np.exp(K*z)*np.exp(-1j*s*K*x) *
                     (phi*(-1j*s*K*n[:, 0] + K*n[:, 1]) - phin) * L)
        out[name] = -1j*np.sum(integrand)
    return out["+"], out["-"]


def radiation_diffraction(nodes, omega, g=9.81, rho=1000.0, amp=1.0,
                          ref=(0.0, 0.0), ngauss=8):
    K = omega**2/g  # Non-dimensional wavenumber
    S, D, (A, B, L, t, n, mid) = assemble(nodes, K, ngauss)
    M = len(L)
    x, z = mid[:, 0], mid[:, 1] # Panel collocation point (midpoint)
    nbx, nbz = -n[:, 0], -n[:, 1] # Panel normals
    xr, zr = x - ref[0], z - ref[1] # Panel relative coordinates
    N = np.vstack((nbx, nbz, xr*nbz - zr*nbx))   # Generalized panel normal vector (sway,heave,roll), (3, M)

    # incident wave on the body
    c = -1j*g*amp/omega  # phi ~ sin(k*x-omega*t)
    phiI = c*np.exp(K*z)*np.exp(1j*K*x)
    phiI_n = phiI*(1j*K*n[:, 0] + K*n[:, 1])                    # d/dn, n into body

    # right-hand sides: columns 0-2 radiation, column 3 diffraction
    phin = np.column_stack(((1j*omega*N).T, -phiI_n))           # dphi/dn (our n)
    lhs = np.pi*np.eye(M) - D                                   # Left hand side
    phi = np.linalg.solve(lhs, -S @ phin)                       # (M, 4)
    phiR, phiD = phi[:, :3], phi[:, 3]

    # added mass / damping matrices:  A + iB/w = -(i rho/w) int phi_j N_i dS
    Zm = -(1j*rho/omega)*np.einsum("mj,im,m->ij", phiR, N, L)
    Amat, Bmat = Zm.real, omega*Zm.imag

    # excitation (Froude-Krylov + diffraction), per unit amplitude if amp=1
    F_FK = -1j*omega*rho*(N*phiI*L).sum(axis=1)
    F_D = -1j*omega*rho*(N*phiD*L).sum(axis=1)
    F = F_FK + F_D

    # Haskind: X_i = rho int (phi_I dphi_i/dn_b - phi_i dphi_I/dn_b) dS
    phiI_nb = -phiI_n
    F_haskind = rho*np.array([
        np.sum((phiI*(-1j*omega*N[i]) - phiR[:, i]*phiI_nb)*L) for i in range(3)])

    # reflection / transmission from the diffraction potential
    Cp, Cm = far_field(phiD, -phiI_n, mid, n, L, K)
    R_coef = Cm/c
    T_coef = 1 + Cp/c

    return dict(K=K, omega=omega, A=Amat, B=Bmat, F=F, F_FK=F_FK, F_D=F_D,
                F_haskind=F_haskind, R=R_coef, T=T_coef, phiD=phiD, phiR=phiR,
                phiI=phiI, mid=mid)


if __name__ == "__main__":
    import pandas as pd

    Bm, T, r = 2.0, 1.0, 0.3
    nodes = midship_section(Bm, T, r, dl=0.05)
    g, rho = 9.81, 1000.0

    rows = []
    for K in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0):
        res = radiation_diffraction(nodes, np.sqrt(g*K), g, rho)
        rows.append(dict(
            K=K,
            F_sway=abs(res["F"][0]), F_heave=abs(res["F"][1]), F_roll=abs(res["F"][2]),
            Haskind_heave=abs(res["F_haskind"][1]),
            R=abs(res["R"]), T=abs(res["T"]),
            energy=abs(res["R"])**2 + abs(res["T"])**2,
            A33=res["A"][1, 1], B33=res["B"][1, 1],
        ))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(df.round(4).to_string(index=False))
    print("\nA matrix at K=1:\n", np.round(radiation_diffraction(nodes, np.sqrt(g), g, rho)["A"], 1))
