"""
Produces figures (PNG) that match the report:
 - fig1_bloch_sphere_baseline.png
 - fig2_time_series.png
 - fig3_phase_uv.png
 - fig4_eig_sweep.png
 - fig5_compare_T2_norm.png
 - fig6_compare_omega_uv.png
 - fig7_off_resonant.png
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import os

#Helper functions
def A_matrix(T1, T2, omega0, Delta):
    """System matrix A for Bloch ODEs."""
    return np.array([
        [-1.0/T2,  Delta,       0.0],
        [-Delta,   -1.0/T2,    -omega0],
        [0.0,       omega0,    -1.0/T1]
    ])

def c_vector(w0, T1):
    """Affine term c."""
    return np.array([0.0, 0.0, w0 / T1])

def bloch_rhs(t, r, T1, T2, omega0, Delta, w0):
    """Right-hand side for solve_ivp."""
    A = A_matrix(T1, T2, omega0, Delta)
    c = c_vector(w0, T1)
    return A.dot(r) + c

def steady_state(T1, T2, omega0, Delta, w0):
    """Compute steady state r* = -A^{-1} c."""
    A = A_matrix(T1, T2, omega0, Delta)
    c = c_vector(w0, T1)
    return -np.linalg.solve(A, c)

def purity_from_r(r):
    """Purity gamma = Tr(rho^2) = (1 + |r|^2)/2."""
    normsq = np.sum(r**2, axis=0) if r.ndim==2 else np.sum(r**2)
    return 0.5*(1.0 + normsq)

#Simulation
def simulate_bloch(r0, t_span, t_eval, T1=1.0, T2=0.5, omega0=2.0, Delta=0.0, w0=1.0,
                   method='RK45', rtol=1e-8, atol=1e-10):
    sol = solve_ivp(
        fun=lambda t,y: bloch_rhs(t, y, T1, T2, omega0, Delta, w0),
        t_span=t_span,
        y0=r0,
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol
    )
    return sol

#Plots
def plot_bloch_sphere(sol, r_star, r0, fname):
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    # sphere
    u = np.linspace(0, 2*np.pi, 80)
    v = np.linspace(0, np.pi, 40)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, alpha=0.12, linewidth=0, antialiased=True)
    # trajectory
    ax.plot(sol.y[0], sol.y[1], sol.y[2], lw=1.2)
    # markers
    ax.scatter([r0[0]],[r0[1]],[r0[2]], s=60, marker='o', label='start')
    ax.scatter([r_star[0]],[r_star[1]],[r_star[2]], s=60, marker='^', label='steady state')
    ax.set_xlabel('$u$'); ax.set_ylabel('$v$'); ax.set_zlabel('$w$')
    ax.set_title('Bloch sphere trajectory (baseline)')
    ax.legend(loc='upper left')
    ax.view_init(elev=25., azim=30)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)

def plot_time_series(sol, fname):
    fig, axs = plt.subplots(3,1, figsize=(6,8), sharex=True)
    axs[0].plot(sol.t, sol.y[0]); axs[0].set_ylabel('u')
    axs[1].plot(sol.t, sol.y[1]); axs[1].set_ylabel('v')
    axs[2].plot(sol.t, sol.y[2]); axs[2].set_ylabel('w'); axs[2].set_xlabel('time')
    fig.suptitle('Time evolution of Bloch components (baseline)')
    fig.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(fname, dpi=300)
    plt.close(fig)

def plot_phase_uv(sol, r_star, fname):
    fig, ax = plt.subplots(figsize=(6,6))
    ax.plot(sol.y[0], sol.y[1], lw=1.0)
    ax.scatter([sol.y[0,0]],[sol.y[1,0]], label='start')
    ax.scatter([r_star[0]],[r_star[1]], label='steady')
    # vector field
    U = np.linspace(-1,1,20); V = np.linspace(-1,1,20)
    UU, VV = np.meshgrid(U, V)
    DX = np.zeros_like(UU); DY = np.zeros_like(UU)
    A = A_matrix(T1, T2, omega0, Delta)  # will be set in caller scope
    for i in range(UU.shape[0]):
        for j in range(UU.shape[1]):
            rvec = np.array([UU[i,j], VV[i,j], r_star[2]])
            dr = A.dot(rvec) + c_vector(1.0, T1)  # w0=1 used for vector field slice
            DX[i,j] = dr[0]; DY[i,j] = dr[1]
    ax.quiver(UU, VV, DX, DY, angles='xy', scale=30, width=0.003)
    ax.set_xlabel('u'); ax.set_ylabel('v'); ax.set_title('Phase portrait (u vs v)')
    ax.set_aspect('equal')
    ax.legend()
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)

def plot_eig_sweep(T1, T2, Delta, omega_grid, fname):
    eigs = np.array([np.linalg.eigvals(A_matrix(T1, T2, w, Delta)) for w in omega_grid])
    fig, axs = plt.subplots(2,1, figsize=(6,8), sharex=True)
    for k in range(3):
        axs[0].plot(omega_grid, eigs[:,k].real, label=f'eig {k+1} real')
        axs[1].plot(omega_grid, eigs[:,k].imag, label=f'eig {k+1} imag')
    axs[0].set_ylabel('Real parts'); axs[1].set_ylabel('Imag parts'); axs[1].set_xlabel('$\\omega_0$')
    axs[0].legend(); axs[1].legend()
    fig.suptitle('Eigenvalues vs $\\omega_0$')
    fig.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(fname, dpi=300)
    plt.close(fig)

#main
def run_all(output_dir='figures'):
    os.makedirs(output_dir, exist_ok=True)

    # baseline parameters
    global T1, T2, omega0, Delta  # these globals are used by some plotting helpers
    T1 = 1.0; T2 = 0.5; omega0 = 2.0; Delta = 0.0; w0 = 1.0
    t_span = (0.0, 8.0)
    t_eval = np.linspace(t_span[0], t_span[1], 3000)
    # initial pure state on sphere
    theta0 = np.pi/3; phi0 = np.pi/6
    r0 = np.array([np.sin(theta0)*np.cos(phi0),
                   np.sin(theta0)*np.sin(phi0),
                   np.cos(theta0)])

    sol = simulate_bloch(r0, t_span, t_eval, T1=T1, T2=T2, omega0=omega0, Delta=Delta, w0=w0)
    r_star = steady_state(T1,T2,omega0,Delta,w0)

    # fig1: bloch sphere
    plot_bloch_sphere(sol, r_star, r0, os.path.join(output_dir, 'fig1_bloch_sphere_baseline.png'))
    # fig2: time series
    plot_time_series(sol, os.path.join(output_dir, 'fig2_time_series.png'))
    # fig3: phase uv
    plot_phase_uv(sol, r_star, os.path.join(output_dir, 'fig3_phase_uv.png'))
    # fig4: eigenvalue sweep
    omega_grid = np.linspace(0.0, 6.0, 121)
    plot_eig_sweep(T1, T2, Delta, omega_grid, os.path.join(output_dir, 'fig4_eig_sweep.png'))

    # fig5: compare T2 (norm)
    T2_list = [0.2, 0.5, 1.5]
    fig, axs = plt.subplots(len(T2_list),1, figsize=(6,9))
    for i, T2v in enumerate(T2_list):
        solT = simulate_bloch(r0, t_span, t_eval, T1=T1, T2=T2v, omega0=omega0, Delta=Delta, w0=w0)
        normr = np.linalg.norm(solT.y, axis=0)
        axs[i].plot(solT.t, normr)
        axs[i].set_ylabel('|r|')
        axs[i].set_title(f'Trajectory norm |r(t)| for T2={T2v}')
    axs[-1].set_xlabel('time')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig5_compare_T2_norm.png'), dpi=300)
    plt.close(fig)

    # fig6: compare omega uv
    omega_list = [0.0, 1.0, 4.0]
    fig, axs = plt.subplots(1, len(omega_list), figsize=(15,4))
    for i, wv in enumerate(omega_list):
        solw = simulate_bloch(r0, t_span, t_eval, T1=T1, T2=T2, omega0=wv, Delta=Delta, w0=w0)
        axs[i].plot(solw.y[0], solw.y[1])
        axs[i].set_title(f'uv trajectory, omega0={wv}')
        axs[i].set_xlabel('u'); axs[i].set_ylabel('v'); axs[i].set_aspect('equal')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig6_compare_omega_uv.png'), dpi=300)
    plt.close(fig)

    # fig7: off-resonant Delta != 0
    Delta_off = 2.0
    sol_off = simulate_bloch(r0, t_span, t_eval, T1=T1, T2=T2, omega0=omega0, Delta=Delta_off, w0=w0)
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(sol_off.y[0], sol_off.y[1], sol_off.y[2])
    ax.set_title('Bloch sphere trajectory (off-resonant, Delta=2.0)')
    ax.set_xlabel('u'); ax.set_ylabel('v'); ax.set_zlabel('w')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig7_off_resonant.png'), dpi=300)
    plt.close(fig)

    print("All figures saved to:", output_dir)

#Checking Convergence 
def convergence_test():
    T1 = 1.0; T2 = 0.5; omega0 = 2.0; Delta = 0.0; w0 = 1.0
    t_span = (0.0, 8.0); t_eval = np.linspace(0,8,1001)
    theta0 = np.pi/3; phi0 = np.pi/6
    r0 = np.array([np.sin(theta0)*np.cos(phi0),
                   np.sin(theta0)*np.sin(phi0),
                   np.cos(theta0)])
    sol_rk = simulate_bloch(r0, t_span, t_eval, T1=T1, T2=T2, omega0=omega0, Delta=Delta, w0=w0, method='RK45')
    sol_lsoda = simulate_bloch(r0, t_span, t_eval, T1=T1, T2=T2, omega0=omega0, Delta=Delta, w0=w0, method='LSODA')
    # RMS difference
    diff = np.sqrt(np.mean((sol_rk.y - sol_lsoda.y)**2))
    print("Convergence test RK45 vs LSODA RMS diff:", diff)
    return diff


if __name__ == '__main__':
    run_all(output_dir='figures')
    diff = convergence_test()
    if diff < 1e-8:
        print("Convergence test passed.")
    else:
        print("Convergence warning: RMS diff =", diff)
