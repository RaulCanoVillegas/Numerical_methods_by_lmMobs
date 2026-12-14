"""verificacion.py: verificacion con soluciones exactas.
Problema A (pulso gaussiano) y problema B (solucion manufacturada con fuente), ambos en el
cuadrado unitario con Dirichlet a la izquierda y abajo y Neumann a la derecha y arriba.
Mide el error en t = T y el orden de convergencia en el espacio.
"""

import numpy as np
from adr2d import *


# ---------- Problema A: pulso gaussiano ----------
uA, vA, DA, kA = 0.5, 0.25, 0.01, 0.1

x0A, y0A, s0A = 0.3, 0.4, 0.08

TA = 0.4

def exacta_A(X, Y, t):
    s2 = s0A**2 + 2*DA*t
    return (s0A**2/s2)*np.exp(-kA*t)*np.exp(-((X - x0A - uA*t)**2 + (Y - y0A - vA*t)**2)/(2*s2))

def dCdx_A(X, Y, t):
    s2 = s0A**2 + 2*DA*t
    return -(X - x0A - uA*t)/s2*exacta_A(X, Y, t)

def dCdy_A(X, Y, t):
    s2 = s0A**2 + 2*DA*t
    return -(Y - y0A - vA*t)/s2*exacta_A(X, Y, t)

# Fronteras exactas: Dirichlet izq y abajo, Neumann (derivada normal hacia afuera) der y arriba
bc_A = {'izq':    ('D', lambda s, t: exacta_A(0*s, s, t)),
        'abajo':  ('D', lambda s, t: exacta_A(s, 0*s, t)),
        'der':    ('N', lambda s, t: dCdx_A(1 + 0*s, s, t)),
        'arriba': ('N', lambda s, t: dCdy_A(s, 1 + 0*s, t))}

prob_A = dict(nombre='A', par=dict(Lx=1.0, Ly=1.0, Nx=40, Ny=40, u=uA, v=vA, D=DA, k=kA, T=TA, nsteps=800),
              exacta=exacta_A, bc=bc_A, fuente=sin_fuente)

# ---------- Problema B: solucion manufacturada con fuente ----------
uB, vB, DB, kB = uA, vA, DA, kA

TB = TA

def exacta_B(X, Y, t):
    return np.exp(-t)*(2 + np.sin(np.pi*X)*np.cos(np.pi*Y))

def fuente_B(X, Y, t):
    phi  = np.sin(np.pi*X)*np.cos(np.pi*Y)
    phix = np.pi*np.cos(np.pi*X)*np.cos(np.pi*Y)
    phiy = -np.pi*np.sin(np.pi*X)*np.sin(np.pi*Y)
    return np.exp(-t)*(-(2 + phi) + uB*phix + vB*phiy + 2*np.pi**2*DB*phi + kB*(2 + phi))

# Neumann: der = C_x en x=1  ->  -pi e^{-t} cos(pi y);  arriba = C_y en y=1  ->  0
bc_B = {'izq':    ('D', lambda s, t: exacta_B(0*s, s, t)),
        'abajo':  ('D', lambda s, t: exacta_B(s, 0*s, t)),
        'der':    ('N', lambda s, t: -np.pi*np.exp(-t)*np.cos(np.pi*s)),
        'arriba': ('N', lambda s, t: 0*s)}

prob_B = dict(nombre='B', par=dict(Lx=1.0, Ly=1.0, Nx=40, Ny=40, u=uB, v=vB, D=DB, k=kB, T=TB, nsteps=800),
              exacta=exacta_B, bc=bc_B, fuente=fuente_B)

PROBLEMAS = [prob_A, prob_B]


# Residuo de la EDP evaluado sobre la solucion exacta (con diferencias centrales muy finas)
def residuo(prob, X, Y, t, h=1e-4):
    ex, p = prob['exacta'], prob['par']
    Ct  = (ex(X, Y, t + h) - ex(X, Y, t - h))/(2*h)
    Cx  = (ex(X + h, Y, t) - ex(X - h, Y, t))/(2*h)
    Cy  = (ex(X, Y + h, t) - ex(X, Y - h, t))/(2*h)
    Cxx = (ex(X + h, Y, t) - 2*ex(X, Y, t) + ex(X - h, Y, t))/h**2
    Cyy = (ex(X, Y + h, t) - 2*ex(X, Y, t) + ex(X, Y - h, t))/h**2
    S = prob['fuente'](X, Y, t)
    return Ct + p['u']*Cx + p['v']*Cy - p['D']*(Cxx + Cyy) + p['k']*ex(X, Y, t) - S


# Corre un metodo en una malla N x N y mide el error contra la solucion exacta en t = T
cache = {}

def correr(prob, metodo, N, nsteps, orden_neu=2):
    clave = (prob['nombre'], metodo, N, nsteps, orden_neu)
    if clave in cache:
        return cache[clave]
    par = dict(prob['par']); par['Nx'] = N; par['Ny'] = N; par['nsteps'] = nsteps
    x, y, dx, dy, X, Y = crear_malla(par['Lx'], par['Ly'], N, N)
    C0 = prob['exacta'](X, Y, 0.0)
    r = resolver(metodo, par, prob['bc'], prob['fuente'], C0, orden_neu=orden_neu)
    if r['explota'] is not None:
        r['emax'] = r['el2'] = np.nan
    else:
        e = r['C'] - prob['exacta'](X, Y, par['T'])
        r['emax'] = np.max(np.abs(e))
        r['el2'] = np.sqrt(dx*dy*np.sum(e**2))
    cache[clave] = r
    return r

def orden(e1, e2, N1, N2):
    return np.log(e1/e2)/np.log(N2/N1)       # h = 1/N

NS_H = [20, 40, 80, 160]

NSTEPS_H = 800


def err_extrap(prob, metodo, N, n):
    r1 = correr(prob, metodo, N, n)
    r2 = correr(prob, metodo, N, 2*n)
    Cext = 2*r2['C'] - r1['C']
    x, y, dx, dy, X, Y = crear_malla(prob['par']['Lx'], prob['par']['Ly'], N, N)
    return np.max(np.abs(Cext - prob['exacta'](X, Y, prob['par']['T'])))


if __name__ == '__main__':
    # Error en norma maxima y orden observado en el espacio (dt = T/800)
    err_h = {}
    for prob in PROBLEMAS:
        for m in METODOS:
            for N in NS_H:
                err_h[(prob['nombre'], m, N)] = correr(prob, m, N, NSTEPS_H)['emax']
    for prob in PROBLEMAS:
        nom = prob['nombre']
        print(f"\n=== Problema {nom}: error en norma maxima, dt = T/{NSTEPS_H} ===")
        print(f"{'N':>5}" + ''.join(f"{NOMBRE[m]:>18}" for m in METODOS))
        for N in NS_H:
            print(f"{N:>5}" + ''.join(f"{err_h[(nom, m, N)]:>18.3e}" for m in METODOS))
        print("Orden observado (norma maxima)")
        for N1, N2 in zip(NS_H[:-1], NS_H[1:]):
            print(f"{str(N1) + '->' + str(N2):>9}" + ''.join(f"{orden(err_h[(nom, m, N1)], err_h[(nom, m, N2)], N1, N2):>18.2f}" for m in METODOS))
