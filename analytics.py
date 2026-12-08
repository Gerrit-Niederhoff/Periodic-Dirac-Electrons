import numpy as np
from scipy.integrate import quad
from scipy.special import assoc_laguerre
import myBM as bm
from scipy.optimize import brentq
from cache import disk_cached

hbarvf = 0.6582
π = np.pi


def integrand(E, λ, m, sign=1):
    """
    A nice form of the integrand for the Bohr-Sommerfeld quantization condition, as well as the integration boundary.
    Returns f,Δ, such that ∫fdx from -Δ to Δ = nπ is the quantization condition.
    """
    # Define special points in dimensionless units
    x0 = E / 2 * 1 / np.sqrt(λ * hbarvf)
    Δ = np.sqrt(x0**2 - m)
    γ = np.sqrt(x0**2 + m)
    return (lambda x: np.sqrt(sign * ((x0 - x) ** 2 - m**2 / (x0 + x) ** 2)), Δ, γ)


def integral(wave="oscillating", **kwargs):
    if wave == "oscillating":
        f, Δ, γ = integrand(**kwargs)
        result, _ = quad(f, -Δ, Δ)
    elif wave == "evanescent":
        f, Δ, γ = integrand(**kwargs, sign=-1)
        result, _ = quad(f, Δ, γ)
    else:
        raise ValueError("wave should be oscillating or evanescent.")
    return result


def first_roots(f, a, b, n_roots=2, steps=1000):
    x = np.linspace(a, b, steps)
    y = f(x)
    roots = []
    for i in range(len(x) - 1):
        if y[i] == 0:
            roots.append(x[i])
        elif y[i] * y[i + 1] < 0:
            roots.append(brentq(f, x[i], x[i + 1]))
        if len(roots) == n_roots:
            break
    for j in range(n_roots - len(roots)):
        roots.append(None)
    return roots


def general_classical_regions(Vfunc, E, m, maxRadius=20):
    def Ekinsquared(r):
        return (E - Vfunc(r)) - m * hbarvf / r

    r0, r1 = first_roots(Ekinsquared, 1, maxRadius, n_roots=2)

    def Ehole(r):
        return (Vfunc(r) - E) - m * hbarvf / r

    r2 = first_roots(Ehole, r1, maxRadius + 5, n_roots=1)[0]

    def Etotkin(r):
        return E - Vfunc(r)

    first_zero = first_roots(Etotkin, 1, 30, n_roots=1)[0]
    if first_zero is None:
        valid = True
    elif r0 is not None:
        valid = first_zero > r0
    else:
        valid = False
    return (
        {"r0": r0, "r1": r1, "r2": r2}
        if valid
        else {"r0": None, "r1": None, "r2": None}
    )


def general_integral(Vfunc, E, m, **kwargs):
    # Radial momentum in units of nm^-1
    def p(r):
        return np.sqrt((E - Vfunc(r)) ** 2 / hbarvf**2 - m**2 / r**2)

    bounds = general_classical_regions(Vfunc, E, m, **kwargs)
    if bounds["r0"] is None or bounds["r1"] is None:
        raise ValueError(f"For E={E:.3f}, m={m}, no allowed region was found.")
    # Integrate momentum to dimensionless phase (Note that r1,r2 have to be in units of nm)
    result, _ = quad(p, bounds["r0"], bounds["r1"])
    return result


def classical_regions(E, λ, m):
    rm = E / 2 / λ
    mscaled = m * (hbarvf / λ)
    Δ = np.sqrt(rm**2 - mscaled)
    γ = np.sqrt(rm**2 + mscaled)
    return {"r0": rm - Δ, "r1": rm + Δ, "r2": rm + γ}


def decayrate(E, T, m, λ):
    Δr = np.sqrt(E**2 / 4 / λ**2 - m * hbarvf / λ)
    freq = hbarvf / 4 / Δr
    return T**2 * freq


@disk_cached("cache/analytics")
def quantization(n, Vfunc, m, N_iter=100, **kwargs):
    quant = 1 / 2 * (2 * π * n + π)
    E_min = Vfunc(0)
    for i in range(200):
        bounds = general_classical_regions(Vfunc, E_min, m)
        if None in bounds.values():
            E_min += 0.01
        else:
            break
    print(E_min)
    E_max = E_min + 0.5
    for i in range(50):
        bounds = general_classical_regions(Vfunc, E_max, m)
        if None in bounds.values():
            E_max -= 0.01
        else:
            break
    E = E_max / 2 + E_min / 2
    q_cond = general_integral(E=E, Vfunc=Vfunc, **kwargs, m=m)
    itercount = 0
    while not np.isclose(q_cond, quant):
        if itercount > N_iter:
            print("Not converged.")
            break
        if q_cond > quant:
            E_max = E
        else:
            E_min = E
        itercount += 1
        E = E_max / 2 + E_min / 2
        q_cond = general_integral(E=E, m=m, Vfunc=Vfunc, **kwargs)
    return {"E": E, "val": q_cond}


def hydrogen(r, n, l, a):
    ρ = r / a / n
    ν = assoc_laguerre(2 * ρ, n - l - 1, 2 * l + 1)
    return 1 / r * ρ ** (l + 1) * np.exp(-ρ) * ν


def linear_potential_fit(θ, w):
    """
    Returns the slope λ and offset c of a linear potential fitted to the hexagonal cosine from a twist angle θ and potential strength w.
    """
    kθ = bm.get_q(θ / 180 * np.pi)
    return np.pi * w * kθ, 0.84 / 0.11 * w


def potential(X, Y, w, θ):
    kθ = bm.get_q(θ * np.pi / 180)
    res = np.zeros_like(X, dtype=complex)
    for q in (bm.q1 * kθ, bm.q2 * kθ, bm.q3 * kθ):
        res += np.exp(1j * q[0] * X + 1j * q[1] * Y)
    return 2 * w * np.real(res)


def mean_potential(r, *args, **kwargs):
    rarr = np.asarray(r)
    single = len(np.shape(rarr)) == 0
    if single:
        rarr = rarr[None]
    φ = np.linspace(0, 1, 50) * 2 * np.pi
    X = rarr[None, :] * np.cos(φ[:, None])
    Y = rarr[None, :] * np.sin(φ[:, None])
    angular = potential(X, Y, *args, **kwargs)
    averaged = np.mean(angular, axis=0)
    return averaged[0] if single else averaged


def radial_wavefunction(r, E, Vfunc, m, n=0):
    quant = 1 / 2 * (2 * π * n + π)
    A = np.exp(1j * quant) * (1 - 1j)
    B = 1 - 1j
    classical_bounds = general_classical_regions(Vfunc, E, m)
    r0 = classical_bounds["r0"]
    r1 = classical_bounds["r1"]

    def p(r):
        return np.sqrt(abs(m**2 / r**2 - (E - Vfunc(r)) ** 2 / hbarvf**2))

    if r < r0:
        amp, _ = quad(p, r0, r)
        radial = B * np.exp(amp)
    elif r > r1:

        def ρ(r):
            return np.sqrt(m**2 / r**2 - (E - Vfunc(r)) ** 2 / hbarvf**2)

        amp, _ = quad(p, r1, r)
        radial = A * np.exp(-amp)
    else:
        phase, _ = quad(p, r0, r)
        radial = np.exp(1j * phase) - 1j * np.exp(1j * (2 * quant - phase))
    return radial


def angular_wavefunction(θ, m):
    angular = np.exp(-1j / 2 * θ) * (np.exp(1j * m * θ) + np.exp(-1j * m * θ))
    return angular


##From semi-analytical analysis:
quasibound_spectrum = np.array(
    [
        0.6845881210303729,
        0.6811472924578414,
        0.845450658250141,
        0.9751747626791805,
        1.0894806798625845,
        1.1901434398148298,
        1.288157063902264,
        1.3763026656257247,
        1.4487142595939735,
        1.5295601747060077,
        1.6067680129177182,
        1.6742933613989153,
    ]
)
quasi_bound_decayrates = np.array(
    [
        0.22836814704377942,
        0.20865156792438977,
        0.19942460738008314,
        0.18910012677752422,
        0.18129687446911047,
        0.17557872050660367,
        0.17091311907333967,
        0.16676100285836465,
        0.163663985588325,
        0.16019239322186876,
        0.15758232026909388,
        0.15518122935541992,
    ]
)
