import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path
from io import StringIO
from scipy.special import expit
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.optimize import minimize
from scipy.optimize import brentq

def read_grd(path, curve_number=1):
    text = Path(path).read_text(encoding="latin1")

    pattern = (
        rf"^#START Curve {curve_number}[ \t]+points=(\d+)[ \t]*\n"
        rf"^#START Curve Data[ \t]*\n"
        rf"(.*?)"
        rf"^#END Curve {curve_number}\b"
    )

    match = re.search(pattern, text, re.MULTILINE | re.DOTALL)

    if match is None:
        raise ValueError(f"Кривая {curve_number} не найдена в {path}")

    data = np.loadtxt(StringIO(match.group(2)), ndmin=2)
    x = data[:, 0]
    y = data[:, 1]
    return x, y

#Main parameter of the junction
k_B = 0.08617333
Tc1 = 9.2 #K
alpha1 = 1.85
alpha2 = 1.85
Tc2 = 9.2 #K
T = 4.2 #K

def Delta_BCS(Tc, T, alpha=1.76):
    return (alpha * k_B * Tc * np.tanh(1.74 * np.real(np.sqrt(Tc/T-1.0 + 0J))))

def f(E, T):
    return expit(-E / (k_B * T))

def N_d(E, Delta, Gamma):
    z = E + 1j * Gamma
    return np.abs(np.real(z / np.sqrt(z**2 - Delta**2)))

def integrand_d(E, V, T1, T2, Delta1, Delta2, Gamma):
    return (
        N_d(E, Delta1, Gamma)
        * N_d(E + V, Delta2, Gamma)
        * (f(E, T1) - f(E + V, T2))
    )


def I_qp_d(V, T1, T2, Gamma, Rn): # V[мВ], T[К]

    Delta1 = Delta_BCS(Tc1, T1, alpha1)
    Delta2 = Delta_BCS(Tc2, T2, alpha2)

    integral, error = quad(
        integrand_d,
        -30, 30,
        args=(V, T1, T2, Delta1, Delta2, Gamma),
        points=sorted([
            -Delta1, Delta1,
            -V - Delta2, -V + Delta2
        ]),
        epsabs=1e-10,
        epsrel=1e-8,
        limit=500
    )

    return integral / Rn # мА


def read_Rn(path):
    text = Path(path).read_text(encoding="latin1")
    match = re.search(r"\bRn\s*=\s*([\d.eE+-]+)", text)

    if match is None:
        raise ValueError(f"Rn не найдено в {path}")

    return float(match.group(1))


def S_d(T, Gamma, V_exp, I_exp, Rn):

    I_theor = np.array([
        I_qp_d(v, T, T, Gamma, Rn)
        for v in V_exp
    ])

    return np.sum((I_theor - I_exp)**2)




def fit_dynes(V_exp, I_exp, Rn):

    def objective(params):
        T, Gamma = params
        return S_d(T, Gamma, V_exp, I_exp, Rn) * 1e6

    result = minimize(
        objective,
        x0=[4.2, 0.0075],
        method="L-BFGS-B",
        bounds=[(0.1, 9.2), (1e-5, 0.2)],
        options={
            "ftol": 1e-12,
            "gtol": 1e-8
        }
    )

    if not result.success:
        raise RuntimeError(result.message)

    T_eff, Gamma = result.x

    return T_eff, Gamma

def find_T(dI, V, Rn, T0=4.2, Gamma=0.0075, T_max=6.0):

    # Начальный ток, мА
    I0 = I_qp_d(V, T0, T0, Gamma, Rn)

    # Уравнение относительно температуры
    def equation(T):
        I = I_qp_d(V, T, T, Gamma, Rn)
        return I - I0 - dI

    # Поиск первого корня при увеличении температуры
    temperatures = np.linspace(T0, T_max, 40)

    for a, b in zip(temperatures[:-1], temperatures[1:]):
        if equation(a) * equation(b) <= 0:
            T = brentq(equation, a, b, xtol=1e-8)
            return T

    raise ValueError("Решение не найдено в заданном диапазоне T")

