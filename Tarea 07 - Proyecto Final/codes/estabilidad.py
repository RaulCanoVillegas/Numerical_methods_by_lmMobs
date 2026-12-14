"""estabilidad.py: estabilidad (von Neumann) y oscilaciones espurias.
Factores de amplificacion de los cuatro esquemas, paso critico dt_c de FTCS y upwind,
y corridas con una fuente puntual para ver valores negativos al variar el Peclet de celda.
"""

import numpy as np
from adr2d import *


# ---------- Factores de amplificacion (von Neumann) ----------
# p: diccionario con dx, dy, u, v, D, k
def G_ftcs(tx, ty, dt, p):
    Fx, Fy = p['D']*dt/p['dx']**2, p['D']*dt/p['dy']**2
    cx, cy = p['u']*dt/p['dx'], p['v']*dt/p['dy']
    return (1 - p['k']*dt - 2*Fx*(1 - np.cos(tx)) - 2*Fy*(1 - np.cos(ty))
            - 1j*(cx*np.sin(tx) + cy*np.sin(ty)))

def G_upwind(tx, ty, dt, p):
    Fx, Fy = p['D']*dt/p['dx']**2, p['D']*dt/p['dy']**2
    cx, cy = p['u']*dt/p['dx'], p['v']*dt/p['dy']
    return (1 - p['k']*dt - 2*Fx*(1 - np.cos(tx)) - 2*Fy*(1 - np.cos(ty))
            - cx*(1 - np.cos(tx) + 1j*np.sin(tx)) - cy*(1 - np.cos(ty) + 1j*np.sin(ty)))

def lam_1d(t, h, a, d, kk):
    return -1j*a*np.sin(t)/h - 2*d*(1 - np.cos(t))/h**2 - kk

def G_cn(tx, ty, dt, p):
    l = lam_1d(tx, p['dx'], p['u'], p['D'], p['k']/2) + lam_1d(ty, p['dy'], p['v'], p['D'], p['k']/2)
    return (1 + dt*l/2)/(1 - dt*l/2)

def G_adi(tx, ty, dt, p):
    lx = lam_1d(tx, p['dx'], p['u'], p['D'], p['k']/2)
    ly = lam_1d(ty, p['dy'], p['v'], p['D'], p['k']/2)
    a = dt/2
    return (1 + a*lx)*(1 + a*ly)/((1 - a*lx)*(1 - a*ly))

FACTOR_G = {'ftcs': G_ftcs, 'upwind': G_upwind, 'cn': G_cn, 'adi': G_adi}

# malla de numeros de onda en [-pi, pi]^2
th = np.linspace(-np.pi, np.pi, 241)

TX, TY = np.meshgrid(th, th, indexing='ij')

def gmax(G, dt, p):
    return np.max(np.abs(G(TX, TY, dt, p)))

# mayor dt con |G| <= 1 (barrido en escala log y luego biseccion)
def dt_critico(G, p, dt_lo=1e-6, dt_hi=1e3):
    dts = np.logspace(np.log10(dt_lo), np.log10(dt_hi), 400)
    estable = [gmax(G, d, p) <= 1 + 1e-9 for d in dts]
    if all(estable):
        return np.inf
    i = estable.index(False)
    lo, hi = dts[i - 1], dts[i]
    for _ in range(60):
        mid = np.sqrt(lo*hi)
        if gmax(G, mid, p) <= 1 + 1e-9:
            lo = mid
        else:
            hi = mid
    return lo

# ---------- Parametros del articulo: dx = 5, dy = 0.25, D = 0.1, k = 0.001 ----------
dx_a, dy_a = par_base['Lx']/par_base['Nx'], par_base['Ly']/par_base['Ny']

def param_vn(u):
    return dict(dx=dx_a, dy=dy_a, u=u, v=0.0, D=par_base['D'], k=par_base['k'])

lista_u = [0.1, 0.2, 0.5, 0.7, 1.0, 1.5]       # velocidades del articulo

dt_Fo05 = 0.5/(D*(1/dx_a**2 + 1/dy_a**2))       # limite clasico Fo <= 0.5

dt_Fo025 = 0.25/(D*(1/dx_a**2 + 1/dy_a**2))     # limite del articulo (Ec. 9)

def dt_articulo(u):                              # Ec. 10 con C_CFL = 0.5
    return min(0.5/(abs(u)/dx_a), dt_Fo025)

def dt_pos_upwind(p):                            # diagonal de upwind >= 0
    return 1/(2*p['D']/p['dx']**2 + 2*p['D']/p['dy']**2 + abs(p['u'])/p['dx'] + abs(p['v'])/p['dy'] + p['k'])


# Fuente puntual (UNIDADES ARBITRARIAS): un solo nodo, S = Q/(dx*dy)
def fuente_puntual(xs, ys, Q):
    def S(X, Y, t):
        dx, dy = X[1, 0] - X[0, 0], Y[0, 1] - Y[0, 0]
        i, j = int(round(xs/dx)), int(round(ys/dy))
        out = np.zeros_like(X)
        out[i, j] = Q/(dx*dy)
        return out
    return S

def correr_fuente(metodo, Nx, Ny, u, T=100.0, dt=0.05):
    par = dict(Lx=200.0, Ly=10.0, Nx=Nx, Ny=Ny, u=u, v=0.0, D=0.1, k=0.001, T=T, nsteps=int(round(T/dt)))
    x, y, dx, dy, X, Y = crear_malla(par['Lx'], par['Ly'], Nx, Ny)
    r = resolver(metodo, par, bc_base, fuente_puntual(10.0, 5.0, 1.0), np.zeros_like(X), tope=1e6)
    r['x'], r['Ny'] = x, Ny
    return r

razon = lambda C: C.min()/C.max()


if __name__ == '__main__':
    # Malla de numeros de onda (la misma del notebook)
    print(f"Limite Fo <= 0.5: {dt_Fo05:.4f} s   |   limite del articulo Fo <= 0.25: {dt_Fo025:.4f} s")
    print(f"\n{'u':>5}{'Pe_x':>6}{'Ec.10 art.':>12}{'dt_c FTCS':>12}{'dt_c upwind':>13}{'dt_pos upw':>12}")
    for u in [0.1, 0.2, 0.5, 0.7, 1.0, 1.5]:
        p = param_vn(u)
        print(f"{u:>5}{u*dx_a/D:>6.0f}{dt_articulo(u):>12.4f}{dt_critico(G_ftcs, p):>12.4f}{dt_critico(G_upwind, p):>13.4f}{dt_pos_upwind(p):>12.4f}")
