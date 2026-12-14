"""riesgo.py: mapas de riesgo ecologico.
Fuente gaussiana (Q en mg/s, profundidad H), clasificacion en riesgo bajo / medio / alto
con los umbrales CCC y CMC (valores ILUSTRATIVOS) y comparacion de cada esquema contra una
referencia ADI en malla fina.
"""

import numpy as np
from adr2d import *


# ---------- SUPUESTOS de la fuente (no vienen en el articulo, se pueden editar) ----------
H = 1.0               # profundidad [m]  <- SUPUESTO ILUSTRATIVO

Q_desc = 200.0        # descarga [mg/s]  (nivel 'media' del articulo)

xs_f, ys_f = 15.0, 5.0        # posicion de la fuente [m]  ('centro-izquierda')

sigx_f, sigy_f = 5.0, 1.0     # ancho de la emision gaussiana [m]

# Fuente gaussiana normalizada: S = Q / (1000 H) * g(x, y), con g de integral 1  [mg/(L s)]
def fuente_gauss(xs, ys, sx, sy, Q, H):
    def S(X, Y, t):
        g = np.exp(-(X - xs)**2/(2*sx**2) - (Y - ys)**2/(2*sy**2))/(2*np.pi*sx*sy)
        return Q/(1000*H)*g
    return S

fuente_esc = fuente_gauss(xs_f, ys_f, sigx_f, sigy_f, Q_desc, H)

# ---------- Clasificacion de riesgo (como en el articulo) ----------
def clasificar(C):
    cls = np.zeros(C.shape, dtype=int)     # 0 = bajo
    cls[C > CCC] = 1                       # 1 = medio
    cls[C > CMC] = 2                       # 2 = alto
    return cls


# Corre el escenario con un metodo y una malla; guarda la solucion en los tiempos pedidos
def correr_escenario(metodo, u, Nx, Ny=40, dt=0.05, T=300.0, tiempos=(100.0, 300.0)):
    par = dict(par_base); par.update(Nx=Nx, Ny=Ny, u=u, T=T, nsteps=int(round(T/dt)))
    x, y, dx, dy, X, Y = crear_malla(par['Lx'], par['Ly'], Nx, Ny)
    pasos = [int(round(t/dt)) for t in tiempos]
    r = resolver(metodo, par, bc_base, fuente_esc, np.zeros_like(X), guardar=pasos)
    return dict(x=x, y=y, dx=dx, dy=dy, explota=r['explota'], cpu=r['cpu'],
                snaps={t: r['snaps'][p] for t, p in zip(tiempos, pasos)})

U_ESC = [0.5, 1.5]

TIEMPOS = (100.0, 300.0)


def frente(C, x):
    idx = np.where((C > CCC).any(axis=1))[0]
    return x[idx.max()] if len(idx) > 0 else np.nan


if __name__ == '__main__':
    # Escenario con u = 0.5 m/s: cada esquema (malla 41 x 41) contra la referencia ADI (801 x 41)
    u = 0.5
    ref = correr_escenario('adi', u, 800)
    esquemas = {m: correr_escenario(m, u, 40) for m in METODOS}
    dx_c, dy_c = esquemas['ftcs']['dx'], esquemas['ftcs']['dy']
    x_c = esquemas['ftcs']['x']
    for t in TIEMPOS:
        Cref = ref['snaps'][t][::20, :]          # referencia en los nodos de la malla gruesa
        cr = clasificar(Cref)
        print(f"\nt = {t:.0f} s   area afectada de la referencia = {np.sum(Cref > CCC)*dx_c*dy_c:.0f} m2")
        print(f"{'metodo':<16}{'otra clase %':>14}{'subestima %':>13}{'sobrestima %':>14}{'area [m2]':>12}{'frente x [m]':>14}")
        for m in METODOS:
            Cn = esquemas[m]['snaps'][t]
            cn = clasificar(Cn)
            print(f"{NOMBRE[m]:<16}{np.mean(cn != cr)*100:>14.1f}{np.mean(cn < cr)*100:>13.1f}{np.mean(cn > cr)*100:>14.1f}"
                  f"{np.sum(Cn > CCC)*dx_c*dy_c:>12.0f}{frente(Cn, x_c):>14.1f}")
