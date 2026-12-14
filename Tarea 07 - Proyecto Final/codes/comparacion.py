"""comparacion.py: comparacion de esquemas con la geometria del articulo.
Pulso gaussiano anisotropico con solucion exacta (dominio 200 x 10 m) y medida del error
y del tiempo de CPU de cada esquema.
"""

import numpy as np
from adr2d import *
from estabilidad import lista_u


# ---------- Problema con la geometria del articulo y solucion exacta (pulso gaussiano anisotropico) ----------
x0R, y0R, sxR, syR, C00 = 50.0, 5.0, 10.0, 1.5, 10.0

def crear_prob_R(u, T=100.0, nsteps=2000):
    Lx_, Ly_ = par_base['Lx'], par_base['Ly']
    def exacta(X, Y, t):
        sx2, sy2 = sxR**2 + 2*D*t, syR**2 + 2*D*t
        return (C00*sxR/np.sqrt(sx2)*syR/np.sqrt(sy2)*np.exp(-k*t)
                *np.exp(-(X - x0R - u*t)**2/(2*sx2) - (Y - y0R)**2/(2*sy2)))
    def dCdx(X, Y, t):
        return -(X - x0R - u*t)/(sxR**2 + 2*D*t)*exacta(X, Y, t)
    def dCdy(X, Y, t):
        return -(Y - y0R)/(syR**2 + 2*D*t)*exacta(X, Y, t)
    bc = {'izq':    ('D', lambda s, t: exacta(0*s, s, t)),
          'abajo':  ('D', lambda s, t: exacta(s, 0*s, t)),
          'der':    ('N', lambda s, t: dCdx(Lx_ + 0*s, s, t)),
          'arriba': ('N', lambda s, t: dCdy(s, Ly_ + 0*s, t))}
    par = dict(par_base); par.update(u=u, T=T, nsteps=nsteps)
    return dict(nombre=f'R{u}', par=par, exacta=exacta, bc=bc, fuente=sin_fuente)


# Corre un metodo con nsteps pasos; mide el error contra la exacta y el mejor tiempo de reps corridas
def correr_t(prob, metodo, N, nsteps, orden_neu=2, reps=3):
    par = dict(prob['par']); par['Nx'] = N; par['Ny'] = N; par['nsteps'] = nsteps
    x, y, dx, dy, X, Y = crear_malla(par['Lx'], par['Ly'], N, N)
    C0 = prob['exacta'](X, Y, 0.0)
    cpus = []
    for _ in range(reps):
        r = resolver(metodo, par, prob['bc'], prob['fuente'], C0, orden_neu=orden_neu)
        cpus.append(r['cpu'])
    if r['explota'] is not None:
        emax = el2 = np.nan
    else:
        e = r['C'] - prob['exacta'](X, Y, par['T'])
        emax, el2 = np.max(np.abs(e)), np.sqrt(dx*dy*np.sum(e**2))
    return dict(emax=emax, el2=el2, cpu=min(cpus), nsteps=nsteps, dt=par['T']/nsteps, explota=r['explota'], C=r['C'])


if __name__ == '__main__':
    # Error maximo relativo (%) con dt = 0.05 s, malla de 41 x 41 y T = 100 s
    x, y, dx, dy, X, Y = crear_malla(par_base['Lx'], par_base['Ly'], par_base['Nx'], par_base['Ny'])
    print(f"{'u':>5}" + ''.join(f"{NOMBRE[m]:>16}" for m in METODOS))
    for u in lista_u:
        prob = crear_prob_R(u)
        cmax = np.max(prob['exacta'](X, Y, 100.0))
        errs = [100*correr_t(prob, m, 40, 2000, reps=1)['emax']/cmax for m in METODOS]
        print(f"{u:>5}" + ''.join(f"{e:>16.2f}" for e in errs))
