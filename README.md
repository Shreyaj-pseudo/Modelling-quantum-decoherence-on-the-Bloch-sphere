# Bloch Equation Simulation and Figure Generation

This repository contains a single Python script that **simulates the Bloch equations** for a driven two-level quantum system and **generates all figures used in the report**. The script numerically integrates the Bloch ODEs, computes steady states and eigenvalues, and visualizes the system’s dynamics under different physical parameters.

The code is fully self-contained: running the script will automatically generate all figures and perform a numerical convergence check.

---

## Overview of the Code

The Bloch equations describe the evolution of the Bloch vector  
\[
\mathbf{r}(t) = (u(t), v(t), w(t))^T
\]
under relaxation, dephasing, and coherent driving. In this implementation, the equations are written in affine matrix form:

\[
\dot{\mathbf{r}} = A \mathbf{r} + \mathbf{c}
\]

where:
- \(T_1\) is the longitudinal (energy relaxation) time  
- \(T_2\) is the transverse (dephasing) time  
- \(\omega_0\) is the driving frequency  
- \(\Delta\) is the detuning  
- \(\mathbf{c}\) enforces relaxation toward equilibrium  

---

## Code Structure (Top to Bottom)

### 1. Imports
The script uses standard scientific Python libraries:
- `numpy` for numerical computation
- `scipy.integrate.solve_ivp` for ODE integration
- `matplotlib` for plotting
- `mpl_toolkits.mplot3d` for 3D Bloch sphere visualization
- `os` for file handling

---

### 2. Helper Functions (Model Definition)

#### `A_matrix(T1, T2, omega0, Delta)`
Constructs the **system matrix \(A\)** for the Bloch equations.  
This matrix encodes:
- dephasing through \(-1/T_2\)
- energy relaxation through \(-1/T_1\)
- coherent rotations through \(\omega_0\) and \(\Delta\)

#### `c_vector(w0, T1)`
Returns the **affine term** \(\mathbf{c}\), which drives the system toward its thermal steady state.

#### `bloch_rhs(t, r, T1, T2, omega0, Delta, w0)`
Defines the **right-hand side** of the Bloch ODEs in a form compatible with `solve_ivp`.

#### `steady_state(T1, T2, omega0, Delta, w0)`
Computes the **steady-state Bloch vector** analytically using:
\[
\mathbf{r}^* = -A^{-1}\mathbf{c}
\]

#### `purity_from_r(r)`
Computes the quantum state purity:
\[
\gamma = \mathrm{Tr}(\rho^2) = \frac{1 + |\mathbf{r}|^2}{2}
\]

---

### 3. Numerical Simulation

#### `simulate_bloch(...)`
Numerically integrates the Bloch equations using `scipy.solve_ivp`.  
Key features:
- Adjustable solver (`RK45`, `LSODA`, etc.)
- High-accuracy tolerances
- Flexible parameter control for \(T_1\), \(T_2\), \(\omega_0\), and \(\Delta\)

Returns the full time evolution of the Bloch vector.

---

### 4. Plotting Functions

Each plotting function produces one figure used in the report:

#### `plot_bloch_sphere(...)`
- Draws the Bloch sphere
- Plots the full 3D trajectory
- Marks the initial state and steady state

#### `plot_time_series(...)`
- Plots \(u(t)\), \(v(t)\), and \(w(t)\) versus time

#### `plot_phase_uv(...)`
- Plots the trajectory in the \(u\)–\(v\) plane
- Overlays a vector field slice at fixed \(w\)
- Highlights fixed points

#### `plot_eig_sweep(...)`
- Computes eigenvalues of the system matrix \(A\)
- Plots real and imaginary parts vs driving frequency \(\omega_0\)

---

### 5. Main Figure Generation Pipeline

#### `run_all(output_dir='figures')`
This is the **main driver function**. It:

1. Defines baseline physical parameters  
2. Sets a pure initial state on the Bloch sphere  
3. Runs the Bloch simulation  
4. Computes the steady state  
5. Generates **seven figures**:
   - Bloch sphere trajectory
   - Time series
   - Phase portrait
   - Eigenvalue sweep
   - Comparison of different \(T_2\) values
   - Comparison of different \(\omega_0\) values
   - Off-resonant dynamics (\(\Delta \neq 0\))

All figures are saved automatically to the `figures/` directory.

---

### 6. Convergence Testing

#### `convergence_test()`
To verify numerical reliability, the same problem is solved using:
- `RK45`
- `LSODA`

The **root-mean-square difference** between the two solutions is computed and printed.  
A tolerance of `1e-8` is used to confirm convergence.

---

### 7. Script Entry Point

```python
if __name__ == '__main__':
