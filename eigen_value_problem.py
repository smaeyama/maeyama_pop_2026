"""Utilities for electrostatic gyrokinetic eigenvalue problems.

Includes special functions, dielectric responses, and root-finding routines.
"""

import numpy as np
from numpy.lib.scimath import sqrt
from scipy.special import iv, ive, wofz
from scipy.optimize import newton, root_scalar
from functools import partial
from scipy.stats.qmc import Sobol

def findroot_nearby(
    func,
    xinit,
    param,
    method="muller",
    tol=1.e-8,
    maxiter=50,
    num_candidates=64,
    sigma=0.1,
    max_relative_distance=None,
):
    """
    Search for a root of func(x, param) near xinit using multiple Sobol candidates.

    Parameters
    ----------
    func : callable
        Function whose root is to be found.
    xinit : complex
        Initial guess around which candidates are generated.
    param : any
        Additional parameter passed to func.
    method : str, optional
        Root-finding method to use (passed to findroot).
        e.g., "muller", "newton".
    tol : float, optional
        Root-finder tolerance.
    maxiter : int, optional
        Maximum number of iterations per root-finding.
    num_candidates : int, optional
        Number of Sobol candidates (default 256).
    sigma : float, optional
        Candidate spread factor around xinit (default 0.1).
    max_relative_distance : float, optional
        Maximum fractional distance from xinit for candidate generation. (default None)

    Returns
    -------
    root : complex
        Nearest root to xinit if found, otherwise np.nan.
    ier : int
        0 if converged, 1 otherwise.
    """
    # --- generate Sobol candidates in polar coordinates
    sampler = Sobol(d=2, scramble=True)
    u = sampler.random(num_candidates)
    r = sigma * u[:, 0]
    theta = 2 * np.pi * u[:, 1]
    z = r * np.exp(1j * theta)
    z[0] = 0.0+0j
    candidates = xinit * (1 + z)

    # --- try to find roots from each candidate
    roots = []
    for wc in candidates:
        root, ier = findroot(
            func=func,
            xinit=wc,
            param=param,
            method=method,
            tol=tol,
            maxiter=maxiter
        )
        if ier == 0:
            roots.append(root)

    if len(roots) == 0:
        return np.nan, 1

    # --- pick nearest root to xinit
    roots = np.array(roots)
    dist = np.abs(roots - xinit)
    idx = np.argmin(dist)
    nearest_root = roots[idx]

    # --- check distance threshold
    if max_relative_distance is not None:
        max_allowed_distance = max_relative_distance * abs(xinit)
        if dist[idx] > max_allowed_distance:
            return np.nan, 1

    return nearest_root, 0
    

def findroot(func,xinit,param,method="muller",tol=1.e-6,maxiter=200):
    """Find a complex root of ``func`` using the specified method.

    Parameters
    ----------
    func : callable
        Function of the form ``func(x, param)`` whose root is sought.
    xinit : complex
        Initial guess supplied to the root finding routine.
    param : Any
        Extra argument forwarded to ``func``.
    method : {"muller", "newton", "root_scalar"}, optional
        Numerical method that should be used.  ``"muller"`` is the default
        because it performs well for complex roots.  ``"newton"`` and
        ``"root_scalar"`` are provided for comparison or debugging.

    Returns
    -------
    tuple
        A pair ``(root, ier)`` where ``root`` is the solution and ``ier`` is
        zero if convergence was achieved and non-zero otherwise.
    """
    if method == "newton":
        func_fixed_param = partial(func, param=param)
        root, res = newton(func=func_fixed_param, x0=xinit, tol=tol, maxiter=maxiter, full_output=True, disp=False)
        ier = 0 if res.converged else 1
    elif method == "root_scalar":
        sol = root_scalar(f=func, x0=xinit, args=(param,), method='secant', xtol=tol, maxiter=maxiter)
        root = sol.x
        ier = 0 if sol.success else 1
    elif method == "muller":
        root, ier = muller(func,xinit,param,tol=tol,maxiter=maxiter)
    else:
        raise ValueError(f"Unknown method {method}")
    return root, ier

# def muller(func,xinit,param,tol=1.e-6,maxiter=200):
#     """
#     Muller's method for finding complex roots of func(x, param) = 0.

#     Parameters
#     ----------
#     func : callable
#         Function of the form func(x, param).
#     xinit : complex or float
#         Initial guess for the root.
#     param : any, optional
#         Additional parameter(s) passed to func.
#     tol : float, optional
#         Tolerance for convergence in both |Δx| and |f(x)| (default 1e-6).
#     maxiter : int, optional
#         Maximum number of iterations.

#     Returns
#     -------
#     xs : complex
#         Estimated root (NaN if no convergence).
#     ier : int
#         Convergence flag (0: success, 1: failure).
#     """
#     xtol = tol
#     if np.abs(xinit) < xtol:
#         x0 = (1.0+1.0j) * xtol
#         x1 = (1.0-1.0j) * xtol
#         x2 = 2.0 * xtol
#     else:
#         x0 = (1.0+xtol*1.0j) * xinit
#         x1 = (1.0-xtol*1.0j) * xinit
#         x2 = (1.0+xtol) * xinit
#     h1 = x1 - x0
#     h2 = x2 - x1
#     h1 = x1 - x0
#     h2 = x2 - x1
#     d1 = (func(x1,param) - func(x0,param)) / h1
#     d2 = (func(x2,param) - func(x1,param)) / h2
#     sd = (d2 - d1) / (h2 + h1)
#     ier = 1
#     for it in range(maxiter):
#         sb = d2 + h2 * sd
#         ld = np.sqrt(sb**2 - 4.0 * func(x2,param) * sd)
#         if np.abs(sb - ld) < np.abs(sb + ld):
#             le = sb + ld
#         else:
#             le = sb - ld
#         sh = - 2.0 * func(x2,param) / le
#         xs = x2 + sh
#         if np.abs(sh) < xtol and np.abs(func(xs,param)) < xtol:
#             ier = 0
#             break
#         x0 = x1
#         x1 = x2
#         x2 = xs
#         h1 = x1 - x0
#         h2 = x2 - x1
#         d1 = (func(x1,param) - func(x0,param)) / h1
#         d2 = (func(x2,param) - func(x1,param)) / h2
#         sd = (d2 - d1) / (h2 + h1)
#     if ier == 1:
#         xs = np.nan
#     return xs, ier


def muller(func, xinit, param, tol=1.e-6, maxiter=200):
    """
    Muller's method for finding complex roots of func(x, param) = 0.

    Parameters
    ----------
    func : callable
        Function of the form func(x, param).
    xinit : complex or float
        Initial guess for the root.
    param : any, optional
        Additional parameter(s) passed to func.
    tol : float, optional
        Tolerance for convergence in both |Δx| and |f(x)| (default 1e-6).
    maxiter : int, optional
        Maximum number of iterations.

    Returns
    -------
    xs : complex
        Estimated root (NaN if no convergence).
    ier : int
        Convergence flag (0: success, 1: failure).
    """
    machine_eps = np.finfo(float).eps  # machine epsilon for numerical zero check
    
    # --- Initialize 3 starting points
    if np.abs(xinit) < tol:
        x0 = (1.0+1.0j) * tol
        x1 = (1.0-1.0j) * tol
        x2 = 2.0 * tol
    else:
        x0 = (1.0+tol*1.0j) * xinit
        x1 = (1.0-tol*1.0j) * xinit
        x2 = (1.0+tol) * xinit
    
    try:
        # --- Evaluate function and differences at initial points
        f0 = func(x0, param)
        f1 = func(x1, param)
        f2 = func(x2, param)
        h1 = x1 - x0
        h2 = x2 - x1
        d1 = (f1 - f0) / h1
        d2 = (f2 - f1) / h2
        sd = (d2 - d1) / (h2 + h1)
    except ZeroDivisionError:
        return np.nan, 1

    ier = 1  # convergence flag (0: success, 1: failure)

    for it in range(maxiter):
        # --- Compute quadratic interpolation coefficients
        sb = d2 + h2 * sd
        ld = sqrt(sb**2 - 4.0 * f2 * sd)

        # choose denominator with larger magnitude for numerical stability
        if np.abs(sb - ld) < np.abs(sb + ld):
            le = sb + ld
        else:
            le = sb - ld

        # --- if le is too small, Muller becomes unstable → switch to Newton
        if np.abs(le) < 100 * machine_eps:
            print("Newton fall back. it={:}, abs(le)={:}".format(it, np.abs(le)))
            xs, res = newton(
                func=func,
                x0=x2,
                args=(param,),
                tol=tol,
                maxiter=maxiter - it,
                full_output=True,
                disp=False
            )
            ier = 0 if res.converged else 1
            break

        # --- Muller update step
        sh = - 2.0 * f2 / le
        xs = x2 + sh
        fs = func(xs, param)

        # --- Convergence check (step and residual)
        if np.abs(sh) < tol and np.abs(fs) < tol:
            ier = 0
            break

        # --- Shift points for next iteration
        x0, x1, x2 = x1, x2, xs
        f0, f1, f2 = f1, f2, fs
        h1 = x1 - x0
        h2 = x2 - x1
        d1 = (f1 - f0) / h1
        d2 = (f2 - f1) / h2
        sd = (d2 - d1) / (h2 + h1)
        
    if ier == 1:
        xs = np.nan  # return NaN if not converged
    
    return xs, ier

    
    
# def muller(func,xinit,param):
#     """Find a complex root of func(x, param) = 0 using Muller's method.

#     This function applies Muller's iterative method, which approximates the function by a quadratic interpolant
#     at each step. Muller's method is particularly suitable for finding complex roots where bracketing
#     is not applicable.

#     Inputs
#     ------
#     func : callable
#         Function of the form func(x, param) whose complex root is sought.
#     xinit : complex
#         Initial guess for the root.
#     param : Any
#         Additional parameter(s) passed to func.

#     Returns
#     -------
#     tuple
#         A pair (xs, ier) where xs is the located root (complex) and ier is an integer flag: 0 if convergence was achieved,
#         1 otherwise.
#     """
#     xtol = 1e-8
#     maxiter = 1000
#     if np.abs(xinit) < xtol:
#         x0 = (1.0+1.0j) * xtol
#         x1 = (1.0-1.0j) * xtol
#         x2 = 2.0 * xtol
#     else:
#         x0 = (1.0+xtol*1.0j) * xinit
#         x1 = (1.0-xtol*1.0j) * xinit
#         x2 = (1.0+xtol) * xinit
#     h1 = x1 - x0
#     h2 = x2 - x1
#     h1 = x1 - x0
#     h2 = x2 - x1
#     d1 = (func(x1,param) - func(x0,param)) / h1
#     d2 = (func(x2,param) - func(x1,param)) / h2
#     sd = (d2 - d1) / (h2 + h1)
#     ier = 1
#     for it in range(maxiter):
#         sb = d2 + h2 * sd
#         ld = np.sqrt(sb**2 - 4.0 * func(x2,param) * sd)
#         if np.abs(sb - ld) < np.abs(sb + ld):
#             le = sb + ld
#         else:
#             le = sb - ld

#         # sh = - 2.0 * func(x2,param) / le
#         # xs = x2 + sh
#         if np.abs(le) < 1e-20:
#             h = (xtol / 4.0) * (1.0 + 1.0j)
#             df = (func(x2 + h, param) - func(x2 - h, param)) / (2.0 * h)
#             if np.abs(df) > 1e-14:
#                 sh = - f2 / df
#                 xs = x2 + sh
#             else:
#                 xs = x2  # derivative too small → no move
#         else:
#             sh = - 2.0 * func(x2,param) / le
#             xs = x2 + sh
        
#         if np.abs(sh) < xtol and np.abs(func(xs,param)) < xtol:
#             ier = 0
#             break
#         x0 = x1
#         x1 = x2
#         x2 = xs
#         h1 = x1 - x0
#         h2 = x2 - x1
#         d1 = (func(x1,param) - func(x0,param)) / h1
#         d2 = (func(x2,param) - func(x1,param)) / h2
#         sd = (d2 - d1) / (h2 + h1)
#     if ier == 1:
#         xs = np.nan
#     return xs, ier

    
def plasma_dispersion_func(z):
    """Compute the standard plasma dispersion function Z(z).

    Inputs
    ------
    z : complex or array-like of complex
        Argument at which to evaluate the plasma dispersion function.

    Returns
    -------
    complex or ndarray of complex
        Value(s) of the plasma dispersion function Z(z) computed as i * sqrt(pi) * wofz(z).
    """
    return 1j * np.sqrt(np.pi) * wofz(z)

def Gamma(n, x):
    """Compute the finite Larmor radius factor Gamma_n(x).

    Inputs
    ------
    n : int
        Order of the modified Bessel function of the first kind.
    x : float or array-like of float
        Argument at which to evaluate the factor.

    Returns
    -------
    float or ndarray of float
        Value(s) of the finite Larmor radius factor Gamma_n(x), calculated as
        I_n(x) * exp(-x), where I_n is the modified Bessel function of the first kind.
    """
    return ive(n, x)

# def Gamma(n,x,asymptotic_max=10):
#     """
#     A function appearing in finite Larmor radius effect,
#       Gamma_n(x) = I_n(x) * exp(-x)
#     where I_n(x) is the modified Bessel function (iv in Scipy).
   
#     For large x, I_n can be too large to handle in floating-point operation.
#     Therefore, asymptotic expansion is used for large x, the approximation order is set in asymptotic_max.
#     Default asymptotic_max = 10, which is enough up to order n = 15.
#     If n is larger than 15, please increase asymptotic_max and check the convergence.
#     """
#     x = np.asarray(x)
#     Gn = np.empty_like(x)
#     mask_small = x<500
#     mask_large = ~mask_small
#     x_small = x[mask_small]
#     x_large = x[mask_large]
#     # Exact expression for small x
#     Gn_exact = iv(n,x_small) * np.exp(-x_small)
   
#     # Asymptotic expression for large x
#     a_nk = np.ones((asymptotic_max+1,*x_large.shape))
#     for k in range(1,asymptotic_max+1):
#         a_nk[k] = - (4*n**2-(2*k-1)**2)/(k*4) * a_nk[k-1]
#     Gn_asymp = np.ones_like(x_large)
#     for k in range(1,asymptotic_max+1):
#         Gn_asymp = Gn_asymp + a_nk[k] / (2*x_large)**k
#     Gn_asymp = Gn_asymp / np.sqrt(2*np.pi*x_large)

#     Gn[mask_small] = Gn_exact
#     Gn[mask_large] = Gn_asymp
#     return Gn

def adiabatic_density_perturbation(es,ns,Ts):
    """Returns the adiabatic response density perturbation.

    Inputs
    ------
    es : float or ndarray
        Charge of the species.
    ns : float or ndarray
        Equilibrium density of the species.
    Ts : float or ndarray
        Temperature of the species.

    Returns
    -------
    float or ndarray
        The value of -es*ns/Ts, representing the adiabatic density perturbation commonly used in the dispersion relation.
    """
    return -es*ns/Ts

def gyrokinetic_density_perturbation(omega,ky,kl,ms,es,ns,Ts,R_Ln,R_Lt):
    """Computes the gyrokinetic density perturbation for finite parallel wave number, including temperature and density gradient effects.

    Inputs
    ------
    omega : float or ndarray
        Mode frequency (normalized, e.g., in units of v_th / R).
    ky : float or ndarray
        Binormal (y) wavenumber.
    kl : float or ndarray
        Parallel (along B) wavenumber.
    ms : float or ndarray
        Particle mass of species.
    es : float or ndarray
        Charge of species.
    ns : float or ndarray
        Equilibrium density of species.
    Ts : float or ndarray
        Temperature of species.
    R_Ln : float or ndarray
        Density gradient scale length (1/L_n).
    R_Lt : float or ndarray
        Temperature gradient scale length (1/L_t).

    Returns
    -------
    float or ndarray
        The gyrokinetic density perturbation, including gradient drives and finite Larmor radius (FLR) effects, as implemented from Eq. (15) of the project notes.
    """
    bsk = ky**2 * ms*Ts/es**2
    G0 = Gamma(0,bsk) #iv(0,bsk) * np.exp(-bsk)
    G1 = Gamma(1,bsk) #iv(1,bsk) * np.exp(-bsk)
    alpha_0 = omega / (kl * np.sqrt(2*Ts/ms))
    Z0 = plasma_dispersion_func(alpha_0)
    alpha_n = (- ky*Ts*R_Ln/es) / (kl * np.sqrt(2*Ts/ms))
    alpha_T = (- ky*Ts*R_Lt/es) / (kl * np.sqrt(2*Ts/ms))
    W0 = G0 * (- alpha_0 * Z0
               + alpha_n * Z0
               + alpha_T * (alpha_0*(1+alpha_0*Z0) - bsk*(1-G1/G0)*Z0 - 0.5*Z0))
    return es*ns/Ts*(-1 + W0)

def gyrokinetic_density_perturbation_kl0(omega,ky,kl,ms,es,ns,Ts,R_Ln,R_Lt):
    """Long-wavelength limit of :func:`gyrokinetic_density_perturbation`."""
    bsk = ky**2 * ms*Ts/es**2
    omega_n = - ky*Ts*R_Ln/es
    omega_T = - ky*Ts*R_Lt/es
    G0 = Gamma(0,bsk) #iv(0,bsk) * np.exp(-bsk)
    G1 = Gamma(1,bsk) #iv(1,bsk) * np.exp(-bsk)
    W0 = (omega * G0 - omega_n * G0 - omega_T * (bsk * (G1 - G0))) / omega
    return es*ns/Ts*(-1 + W0)

def fullkinetic_density_perturbation(omega,rho_star,ky,kl,ms,es,ns,Ts,R_Ln,R_Lt):
    """Full kinetic density perturbation retaining cyclotron harmonics."""
    numax =12
    bsk = ky**2 * ms*Ts/es**2
    alpha_0 = omega / (kl * np.sqrt(2*Ts/ms))
    alpha_n = (- ky*Ts*R_Ln/es) / (kl * np.sqrt(2*Ts/ms))
    alpha_T = (- ky*Ts*R_Lt/es) / (kl * np.sqrt(2*Ts/ms))
    omega_cs = es/ms
    dens = - es*ns/Ts
    for nu in range(-numax,numax+1,1):
        Gnu = Gamma(nu,bsk) #iv(nu,bsk) * np.exp(-bsk)
        Gnu1 = Gamma(nu+1,bsk) #iv(nu+1,bsk) * np.exp(-bsk)
        alpha_nu = (omega - nu*omega_cs/rho_star) / (kl * np.sqrt(2*Ts/ms))
        Znu = plasma_dispersion_func(alpha_nu)
        Wnu = Gnu * (- alpha_0 * Znu
                     + alpha_n * Znu
                     + alpha_T * (alpha_nu*(1+alpha_nu*Znu) + nu*Znu - bsk*(1-Gnu1/Gnu)*Znu - 0.5*Znu))
        dens = dens + Wnu*es*ns/Ts
    return dens

def fullkinetic_density_perturbation_kl0(omega,rho_star,ky,kl,ms,es,ns,Ts,R_Ln,R_Lt):
    """Long-wavelength limit of the full kinetic density response."""
    numax = 12
    bsk = ky**2 * ms*Ts/es**2
    omega_n = - ky*Ts*R_Ln/es
    omega_T = - ky*Ts*R_Lt/es
    omega_cs = es/ms
    dens = - es*ns/Ts
    for nu in range(-numax,numax+1,1):
        Gnu = Gamma(nu,bsk) #iv(nu,bsk) * np.exp(-bsk)
        Gnu1 = Gamma(nu+1,bsk) #iv(nu+1,bsk) * np.exp(-bsk)
        Wnu = (omega * Gnu - omega_n * Gnu - omega_T * (nu*Gnu + bsk * (Gnu1 - Gnu))) / (omega - nu*omega_cs/rho_star) 
        dens = dens + Wnu*es*ns/Ts
    return dens

def fluid_long_wavelength_gyrokinetic(omega,ky,kl,ms,es,ns,Ts,R_Ln,R_Lt):
    """Fluid (omega>>kl*vts) and long wavelength (bsk<<1) approx of gyrokinetic density response."""
    # alpha_0 = omega / (kl * np.sqrt(2*Ts/ms))
    # Z0_i = 1.0j*np.sqrt(np.pi)*np.exp(-alpha_0**2)
    # alpha_T = (- ky*Ts*R_Lt/es) / (kl * np.sqrt(2*Ts/ms))
    # dens_r = -es*ns/Ts*(alpha_T/alpha_0)*(kl*kl*Ts*ms/(omega*omega))
    # dens_i = es*ns/Ts * alpha_T*alpha_0*alpha_0*Z0_i
    # dens = dens_r + dens_i
    # return dens

    bsk = ky**2 * ms*Ts/es**2
    omega_n = - ky*Ts*R_Ln/es
    omega_T = - ky*Ts*R_Lt/es
    dens_r = es*ns/Ts*(-omega_n/omega -(1-omega_n/omega-omega_T/omega)*(bsk - (kl**2*Ts/ms)/omega**2))
    alpha_0 = omega   / (kl * np.sqrt(2*Ts/ms))
    alpha_n = omega_n / (kl * np.sqrt(2*Ts/ms))
    alpha_T = omega_T / (kl * np.sqrt(2*Ts/ms))
    Z0_i = 1.0j*np.sqrt(np.pi)*np.exp(-alpha_0**2)
    dens_i = es*ns/Ts * (1 - bsk)*(-alpha_0 + alpha_n + alpha_T * (alpha_0**2 - bsk - 0.5))  *Z0_i
    return dens_r + dens_i

def small_alpha_long_wavelength_gyrokinetic(omega,ky,kl,ms,es,ns,Ts,R_Ln,R_Lt):
    """Small alpha (omega<<kl*vts) and long wavelength (bsk<<1) approx of gyrokinetic density response."""
    bsk = ky**2 * ms*Ts/es**2
    omega_n = - ky*Ts*R_Ln/es
    omega_T = - ky*Ts*R_Lt/es
    alpha_0 = omega   / (kl * np.sqrt(2*Ts/ms))
    alpha_n = omega_n / (kl * np.sqrt(2*Ts/ms))
    alpha_T = omega_T / (kl * np.sqrt(2*Ts/ms))
    Z0_r = -2*alpha_0*(1-2*alpha_0**2/3)
    Z0_i = 1.0j*np.sqrt(np.pi)*np.exp(-alpha_0**2)
    dens_r = -es*ns/Ts + es*ns/Ts*(1 - bsk)*(-alpha_0*Z0_r + alpha_n*Z0_r + alpha_T * (alpha_0*(1+alpha_0*Z0_r)-bsk*Z0_r-0.5*Z0_r))
    dens_i = es*ns/Ts * (1 - bsk)*(-alpha_0 + alpha_n + alpha_T * (alpha_0**2 - bsk - 0.5))  *Z0_i
    return dens_r + dens_i

def single_cyclotron_resonance_kl0(omega,rho_star,ky,kl,ms,es,ns,Ts,R_Ln,R_Lt,nu=1):
    """Single cyclotron resonance approximation with kl=0 of the full kinetic density response."""
    # bsk = ky**2 * ms*Ts/es**2
    # omega_n = - ky*Ts*R_Ln/es
    # omega_T = - ky*Ts*R_Lt/es
    # omega_cs = es/ms
    # dens = - es*ns/Ts
    # G0 = Gamma(0,bsk)
    # dens = dens + (es*ns/Ts)*G0
    # Gnu = Gamma(nu,bsk) #iv(nu,bsk) * np.exp(-bsk)
    # Gnu1 = Gamma(nu+1,bsk) #iv(nu+1,bsk) * np.exp(-bsk)
    # Wnu = (omega * Gnu - omega_n * Gnu - omega_T * (nu*Gnu + bsk * (Gnu1 - Gnu))) / (omega - nu*omega_cs/rho_star) 
    # dens = dens + Wnu*es*ns/Ts
    # return dens
    
    bsk = ky**2 * ms*Ts/es**2
    omega_cs = es/ms
    G0 = Gamma(0,bsk)
    Gnu = Gamma(nu,bsk)
    dens = -es*ns/Ts + (es*ns/Ts)*G0 + (es*ns/Ts)* (omega * Gnu) / (omega - nu*omega_cs/rho_star) 
    ### To treat small bsk, nu+1 branch should be included ###
    add_nu1_terms = False
    if add_nu1_terms:
        Gnu1 = Gamma(nu+1,bsk)
        dens = -es*ns/Ts + (es*ns/Ts)*G0 + (es*ns/Ts)* (omega * Gnu) / (omega - nu*omega_cs/rho_star) #+ (es*ns/Ts)* (omega * Gnu1) / (omega - (nu+1)*omega_cs/rho_star) 
    return dens


def dispersion_relation(omega,param):
    """Return the electrostatic dispersion relation ``D(omega)``.

    The tuple ``param`` collects all parameters describing the species, their
    equilibrium gradients and the choice of kinetic model for electrons and
    ions.  The function evaluates the quasi-neutrality condition for the given
    complex frequency ``omega`` and is designed to be passed to
    :func:`findroot` or :func:`muller`.
    """
    ky,kl,debye2,rho_star,ms,es,ns,Ts,R_Ln,R_Lt,flag_electron,flag_ion = param
    
    if flag_electron == "adiabatic":
        ne = adiabatic_density_perturbation(es[0],ns[0],Ts[0])*np.ones_like(omega)
    elif flag_electron == "gyrokinetic":
        # if kl * np.sqrt(2*Ts[0]/ms[0]) > 1e-8:
        #     ne = gyrokinetic_density_perturbation(omega,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
        # else:
        #     ne = gyrokinetic_density_perturbation_kl0(omega,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
        ne = gyrokinetic_density_perturbation(omega,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
    elif flag_electron == "gyrokinetic_kl0":
        ne = gyrokinetic_density_perturbation_kl0(omega,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
    elif flag_electron == "fullkinetic":
        # if kl * np.sqrt(2*Ts[0]/ms[0]) > 1e-8:
        #     ne = fullkinetic_density_perturbation(omega,rho_star,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
        # else:
        #     ne = fullkinetic_density_perturbation_kl0(omega,rho_star,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
        ne = fullkinetic_density_perturbation(omega,rho_star,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
    elif flag_electron == "fullkinetic_kl0":
        ne = fullkinetic_density_perturbation_kl0(omega,rho_star,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
    elif flag_electron == "fluid_long_wavelength_gyrokinetic":
        ne = fluid_long_wavelength_gyrokinetic(omega,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
    elif flag_electron == "small_alpha_long_wavelength_gyrokinetic":
        ne = small_alpha_long_wavelength_gyrokinetic(omega,ky,kl,ms[0],es[0],ns[0],Ts[0],R_Ln[0],R_Lt[0])
    else:
        print("Wrong flag_electron:", flag_electron)
        
    if flag_ion == "adiabatic":
        ni = adiabatic_density_perturbation(es[1],ns[1],Ts[1])*np.ones_like(omega)
    elif flag_ion == "gyrokinetic":
        # if kl * np.sqrt(2*Ts[1]/ms[1]) > 1e-8:
        #     ni = gyrokinetic_density_perturbation(omega,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
        # else:
        #     ni = gyrokinetic_density_perturbation_kl0(omega,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
        ni = gyrokinetic_density_perturbation(omega,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
    elif flag_ion == "gyrokinetic_kl0":
        ni = gyrokinetic_density_perturbation_kl0(omega,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
    elif flag_ion == "fullkinetic":
        # if kl * np.sqrt(2*Ts[1]/ms[1]) > 1e-8:
        #     ni = fullkinetic_density_perturbation(omega,rho_star,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
        # else:
        #     ni = fullkinetic_density_perturbation_kl0(omega,rho_star,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
        ni = fullkinetic_density_perturbation(omega,rho_star,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
    elif flag_ion == "fullkinetic_kl0":
        ni = fullkinetic_density_perturbation_kl0(omega,rho_star,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1])
    elif flag_ion == "single_cyclotron_resonance_kl0":
        ni = single_cyclotron_resonance_kl0(omega,rho_star,ky,kl,ms[1],es[1],ns[1],Ts[1],R_Ln[1],R_Lt[1],nu=1)
    else:
         print("Wrong flag_ion:", flag_ion)
            
    ksq = ky**2
    disp = - debye2 * ksq + es[0] * ne + es[1] * ni
    return disp



if __name__ == '__main__':
    import matplotlib.pyplot as plt

    ky = 0.5
    theta = 0.5
    kl = theta * ky 
    debye2 = 0.5**2
    ms = [1.0,3670.0]
    es = [-1.0,1.0]
    ns = [1.0,1.0]
    Ts = [1.0,1.0]
    R_Ln = [2.0,2.0]
    R_Lt = [8.0,8.0]
    rho_star = 0.01 / np.sqrt(ms[1]) # NOTE: rho_ref is electron
    flag_electron = "gyrokinetic"
    flag_ion = "fullkinetic"
    param = [ky,kl,debye2,rho_star,ms,es,ns,Ts,R_Ln,R_Lt,flag_electron,flag_ion]
    
    ### Find a root of D(w)=0 ###
    w0 = -1.65 - 7.e-8j
    eigenroot, ier = findroot(func=dispersion_relation,xinit=w0,param=param)
    if ier == 0:
        print("A root found. omega =", eigenroot)
    if ier == 1:
        print("Cannot find a root. ierr=", ier)
    
    #print("Electron cyclotron frequency: Omega_ce [v_te/R]",es[0]/ms[0]/rho_star)
    #print("Ion cyclotron frequency: Omega_ci [v_te/R]",es[1]/ms[1]/rho_star)
    #print("rho_star_e = rho_te / R =",rho_star * np.sqrt(ms[0]*Ts[0])/np.abs(es[0]))
    #print("rho_star_i = rho_ti / R =",rho_star * np.sqrt(ms[1]*Ts[1])/np.abs(es[1]))
