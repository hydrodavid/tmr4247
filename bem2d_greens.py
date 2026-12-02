"""
2D frequency-domain BEM for a floating body using the infinite-depth
free-surface Green function (Mackay 2020, Eq. 31). Constant panels,
collocation at panel midpoints. Time dependence exp(-i w t).

Green function (normalised so that G ~ log r):
    G = log r1 + log r3 + Greg
    Greg = -2*pi*i*exp(-Z) - 2*Re[exp(-Z) E1(-Z)] - 2*log r3
         = log(r1/r3) - 2 Re[exp(-Z)E1(-Z)] - 2 pi i exp(-Z) - (log r1 + log r3)
with Z = K|z+zeta| - i K|x-xi|.  r1 = |Q-P|, r3 = |Q-P''| (P'' = image of P
in z=0).  log r1 and log r3 are integrated analytically over each panel; Greg
is smooth (bounded) and integrated with Gauss-Legendre.

Boundary integral equation (n points OUT of the fluid, i.e. into the body):
    pi*phi(P) - int phi dG/dn dS = - int G dphi/dn dS
"""
import numpy as np
import pandas as pd
from scipy.special import exp1

# ----------------------------------------------------------------- geometry
def semicircle(R=1.0, N=80):
    """Half-immersed circle, nodes ordered counter-clockwise (left WL -> right WL)."""
    th = np.linspace(np.pi, 2*np.pi, N + 1)
    return np.column_stack((R*np.cos(th), R*np.sin(th)))

def midship_section(B=2.0, T=1.0, r=0.3, dl=0.1):
    """
    Rectangular mid-ship section with rounded bilges (submerged part only).
    B  : full beam,  T : draft,  r : bilge radius (r <= min(B/2, T))
    dl : target panel length (arcs and straight segments are subdivided to ~dl).
    Nodes run counter-clockwise: left waterline -> keel -> right waterline,
    so the panel normal (-t_z, t_x) points into the body, as the solver expects.
    """
    b = B/2
    assert 0 <= r <= min(b, T), "bilge radius too large"
    def line(p0, p1):
        n = max(1, int(np.ceil(np.hypot(*(np.subtract(p1, p0)))/dl)))
        f = np.linspace(0, 1, n + 1)[:-1]
        return np.column_stack((p0[0] + f*(p1[0]-p0[0]), p0[1] + f*(p1[1]-p0[1])))
    def arc(c, a0, a1):
        n = max(2, int(np.ceil(r*abs(a1-a0)/dl)))
        a = np.linspace(a0, a1, n + 1)[:-1]
        return np.column_stack((c[0] + r*np.cos(a), c[1] + r*np.sin(a)))
    parts = [line((-b, 0), (-b, -T + r))]
    if r > 0:
        parts.append(arc((-b + r, -T + r), np.pi, 1.5*np.pi))
    parts.append(line((-b + r, -T), (b - r, -T)))
    if r > 0:
        parts.append(arc((b - r, -T + r), 1.5*np.pi, 2*np.pi))
    parts.append(line((b, -T + r), (b, 0)))
    nodes = np.vstack(parts + [np.array([[b, 0.0]])])
    return nodes

def panel_geometry(nodes):
    A, B = nodes[:-1], nodes[1:]
    d = B - A # Tangent vector
    L = np.hypot(d[:, 0], d[:, 1]) # compute panel lengths
    t = d / L[:, None]      # Unit tangent vector
    n = np.column_stack((-t[:, 1], t[:, 0]))      # into the body (out of fluid)
    mid = 0.5*(A + B)
    return A, B, L, t, n, mid

# ------------------------------------------- analytic integrals of log r
def log_panel_integrals(P, A, t, n, L):
    """
    For a point P and a straight panel (start A, tangent t, normal n, length L):
      I_G  = int log r dS
      I_Gn = int d(log r)/dn_Q dS      (n = panel normal)
    """
    s0 = (P[0]-A[0])*t[0] + (P[1]-A[1])*t[1] # Field point in local panel tangent coordinate
    d = (P[0]-A[0])*n[0] + (P[1]-A[1])*n[1] # Field point in local panel normal coordinate
    u1, u2 = -s0, L - s0
    ad = abs(d) # Unsigned normal distance to fieldpoint
    def prim(u):
        q = u*u + ad*ad
        val = 0.5*u*np.log(q) - u if q > 0 else 0.0
        if ad > 1e-14*max(L, 1.0):
            val += ad*np.arctan(u/ad)
        return val
    I_G = prim(u2) - prim(u1)
    if ad > 1e-14*max(L, 1.0):
        I_Gn = -(np.arctan(u2/d) - np.arctan(u1/d))
    else:
        I_Gn = 0.0
    return I_G, I_Gn

# ------------------------------------------------- regular part (deep water)
def Greg_and_grad(x, z, xi, zeta, K):
    """
    Greg and its gradient w.r.t. field point (x, z), vectorised in (x, z).
    Greg = -2 pi i e^{-Z} - 2 Re[e^{-Z}E1(-Z)] - 2 log r3,   Z = Y - iX
    """
    R = np.abs(x - xi)
    v = z + zeta
    r3 = np.hypot(R, v)
    X = K*R
    Y = K*np.abs(v)
    Z = Y - 1j*X
    Z = np.where(Z == 0, 1e-300 + 0j, Z)
    eZ = np.exp(-Z)
    Phi = eZ*exp1(-Z)
    G = -2j*np.pi*eZ - 2*np.real(Phi) - 2*np.log(np.maximum(r3, 1e-300))
    # dZ/dx, dZ/dz
    Zx = -1j*K*np.sign(x - xi)
    Zz = K*np.sign(v)
    # d/dq [2 pi i e^{-Z}*(-1)] = 2 pi i Z_q e^{-Z}; d/dq[-2Re Phi] = +2Re[Phi Z_q] + 2Re[1/Z Z_q]
    # and d/dq[-2 log|Z|]-type term handled below via -2 log r3 (exact grad)
    gx = 2j*np.pi*Zx*eZ + 2*np.real(Phi*Zx) + 2*np.real(Zx/Z) - 2*(x - xi)/np.maximum(r3, 1e-300)**2
    gz = 2j*np.pi*Zz*eZ + 2*np.real(Phi*Zz) + 2*np.real(Zz/Z) - 2*v/np.maximum(r3, 1e-300)**2
    return G, gx, gz

# --------------------------------------------------------------- assembly
def assemble(nodes, K, ngauss=8):
    A, B, L, t, n, mid = panel_geometry(nodes)
    M = len(L)
    xg, wg = np.polynomial.legendre.leggauss(ngauss)
    S = np.zeros((M, M), complex)     # int G dS
    D = np.zeros((M, M), complex)     # int dG/dn dS
    for j in range(M):
        s = 0.5*L[j]*(xg + 1)
        w = 0.5*L[j]*wg
        qx = A[j, 0] + s*t[j, 0]
        qz = A[j, 1] + s*t[j, 1]
        for i in range(M):
            P = mid[i]                    # Collocation point, panel i
            Pim = np.array([P[0], -P[1]]) # Image point about z=0
            g1, g1n = log_panel_integrals(P, A[j], t[j], n[j], L[j])
            g3, g3n = log_panel_integrals(Pim, A[j], t[j], n[j], L[j])
            G, gx, gz = Greg_and_grad(qx, qz, P[0], P[1], K)
            Gn = gx*n[j, 0] + gz*n[j, 1]  # Normal derivative n dot grad(G)
            S[i, j] = g1 + g3 + np.sum(w*G) # Source influence matrix
            D[i, j] = g1n + g3n + np.sum(w*Gn) # Dipole influence matrix
    return S, D, (A, B, L, t, n, mid)

def solve_heave(nodes, omega, g=9.81, rho=1000.0, ngauss=8):
    K = omega**2/g
    S, D, (A, B, L, t, n, mid) = assemble(nodes, K, ngauss)
    M = len(L)
    # heave unit displacement: dphi/dn_body-out = -i w n_b,z ; ours n = -n_b
    # dphi/dn_body-out = -i w n_b,z, and our n = -n_b  ->  dphi/dn = -i w n_z
    phin = -1j*omega*n[:, 1]
    lhs = np.pi*np.eye(M) - D
    rhs = -S @ phin
    phi = np.linalg.solve(lhs, rhs)
    # hydrodynamic coefficients: A + iB/w = -(i rho / w) int phi n_bz dS,  n_bz = -n_z
    I = np.sum(phi*(-n[:, 1])*L)
    Z = -(1j*rho/omega)*I
    A33, B33 = Z.real, omega*Z.imag
    # far-field amplitude (for energy check): phi ~ C exp(Kz + iK|x|)
    xi, ze = mid[:, 0], mid[:, 1]
    C = -1j*np.sum(np.exp(K*ze)*np.exp(-1j*K*xi) *
                   (phi*(-1j*K*n[:, 0] + K*n[:, 1]) - phin)*L)
    B_energy = rho*abs(C)**2/omega
    return dict(K=K, A33=A33, B33=B33, B33_energy=B_energy, phi=phi, mid=mid)

def solve_sway(nodes, omega, g=9.81, rho=1000.0, ngauss=8): ### NB Verification needed!!!!!
    #print("This method needs verification")
    K = omega**2/g
    S, D, (A, B, L, t, n, mid) = assemble(nodes, K, ngauss)
    M = len(L)
    # heave unit displacement: dphi/dn_body-out = -i w n_b,z ; ours n = -n_b
    # dphi/dn_body-out = -i w n_b,z, and our n = -n_b  ->  dphi/dn = -i w n_z
    phin = -1j*omega*n[:, 0]
    lhs = np.pi*np.eye(M) - D
    rhs = -S @ phin
    phi = np.linalg.solve(lhs, rhs)
    # hydrodynamic coefficients: A + iB/w = -(i rho / w) int phi n_bz dS,  n_bz = -n_z
    I = np.sum(phi*(-n[:, 0])*L)
    Z = -(1j*rho/omega)*I
    A22, B22 = Z.real, omega*Z.imag
    # far-field amplitude (for energy check): phi ~ C exp(Kz + iK|x|)
    xi, ze = mid[:, 0], mid[:, 1]
    C = -1j*np.sum(np.exp(K*ze)*np.exp(-1j*K*xi) *
                   (phi*(-1j*K*n[:, 0] + K*n[:, 1]) - phin)*L)
    B_energy = rho*abs(C)**2/omega
    return dict(K=K, A22=A22, B22=B22, B22_energy=B_energy, phi=phi, mid=mid)

def solve_diffraction(nodes, omega, g=9.81, rho=1000.0, ngauss=8): ### NB Verification needed!!!!!
    print("This method needs verification")
    K = omega**2/g
    S, D, (A, B, L, t, n, mid) = assemble(nodes, K, ngauss)
    M = len(L)
    # heave unit displacement: dphi/dn_body-out = -i w n_b,z ; ours n = -n_b
    # dphi/dn_body-out = -i w n_b,z, and our n = -n_b  ->  dphi/dn = -i w n_z
    phin = -1j*omega*np.exp(K*ze)*np.exp(1j*K*xi)*n[:, 0] + omega*np.exp(K*ze)*np.exp(1j*K*xi)*n[:, 1]
    lhs = np.pi*np.eye(M) - D
    rhs = -S @ phin
    phi = np.linalg.solve(lhs, rhs)
    # hydrodynamic coefficients: A + iB/w = -(i rho / w) int phi n_bz dS,  n_bz = -n_z
    I = np.sum(phi*(-n[:, 0])*L)
    Z = -(1j*rho/omega)*I
    Fd = Z.real, Z.imag
    # far-field amplitude (for energy check): phi ~ C exp(Kz + iK|x|)
    xi, ze = mid[:, 0], mid[:, 1]
    C = -1j*np.sum(np.exp(K*ze)*np.exp(-1j*K*xi) *
                   (phi*(-1j*K*n[:, 0] + K*n[:, 1]) - phin)*L)
    B_energy = rho*abs(C)**2/omega
    return dict(K=K, Ffk=Ffk, Fd=Fd, phi=phi, mid=mid)



# ------------------------------------------------------------------ tests
if __name__ == "__main__":
    # 1. free-surface condition dG/dz = K G at z = 0 (field point on free surface)
    K = 0.7 # Non-dimensional wavenumber
    xi, ze = 0.3, -0.5
    for x in (-2.0, 1.5):
        h = 1e-6
        G0, _, gz = Greg_and_grad(np.array([x]), np.array([0.0]), xi, ze, K)
        r1 = lambda z: np.hypot(x-xi, z-ze)
        r3 = lambda z: np.hypot(x-xi, z+ze)
        Gtot = lambda z: np.log(r1(z)) + np.log(r3(z)) + Greg_and_grad(
            np.array([x]), np.array([z]), xi, ze, K)[0][0]
        # z-derivative from analytic log terms + analytic Greg gradient (z<=0 side)
        dG = (( (0-ze)/r1(0)**2) + ((0+ze)/r3(0)**2) + gz[0])
        print(f"FS condition x={x}: dG/dz={dG:.6f}   K*G={K*Gtot(0.0):.6f}")

    # 2. heaving semicircle: damping from pressure vs. from radiated wave
    #nodes = semicircle(1.0, 80)

    # 2. heaving mid-ship section: damping from pressure vs. from radiated wave
    B = 0.4
    d = 0.1
    rb = 0.051
    dl = B/40
    nodes = midship_section(B, d, rb, dl)
    #print("\n  KR      A33/(rho*pi*R^2/2)   B33 (pressure)   B33 (far field)")
    print("\n  omega    KR      A33/(rho*B*d)   B33 (pressure)   B33 (far field)")
    rows = []
    for omega in np.sqrt(2*9.81 / B)*np.linspace(0.01, 2.0, 50):

        #r = solve_heave(nodes, omega)
        #rows.append({"omega": omega, "K": r["K"], "A33": r["A33"], "B33": r["B33"], "B33_energy": r["B33_energy"]})
        #print(f"{omega:5.2f}    {r['K']:5.2f}   {r['A33']/(1000*B*d):10.4f}   "
        #      f"{r['B33']*np.sqrt(B/(2*9.81))/(1000*B*d):14.2f}   {r['B33_energy']:14.2f}")

        r2 = solve_sway(nodes, omega)
        rows.append({"omega": omega, "K": r2["K"], "A22": r2["A22"], "B22": r2["B22"], "B22_energy": r2["B22_energy"]})
        print(f"{omega:5.2f}    {r2['K']:5.2f}   {r2['A22']/(1000*B*d):10.4f}   "
              f"{r2['B22']*np.sqrt(B/(2*9.81))/(1000*B*d):14.2f}   {r2['B22_energy']:14.2f}")

        #print(f"{r['K']:5.2f}   {r['A33']/(1000*np.pi/2):10.4f}   "
        #      f"{r['B33']:14.2f}   {r['B33_energy']:14.2f}")


    df = pd.DataFrame(rows)
    df.to_csv("radiation_forces_Bd2T-2_sway.csv", index=False)

    #np.savez("phi.npz", mid=r["mid"], phi=r["phi"])
