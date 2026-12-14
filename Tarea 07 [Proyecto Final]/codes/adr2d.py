"""adr2d.py: nucleo del proyecto.
Ecuacion de adveccion-difusion-reaccion 2D  C_t + u C_x + v C_y = D (C_xx + C_yy) + S - k C
resuelta con diferencias finitas: FTCS, upwind, Crank-Nicolson y ADI (Peaceman-Rachford).
Incluye parametros del articulo, fronteras de Dirichlet y Neumann (1o y 2o orden),
y la funcion resolver().
"""

import os
import time
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla


# Carpeta para las tablas del reporte de LaTeX
os.makedirs('tablas', exist_ok=True)

# ---------- Utilidades para las tablas del reporte ----------
# Notacion cientifica para las tablas
def sci(v, d=2):
    if v == 0:
        return '$0$'
    m, e = f"{v:.{d}e}".split('e')
    return f"${m}\\times10^{{{int(e)}}}$"

# Guardar tablas (latex)
def guardar_tabla(nombre, encabezado, filas, alin):
    L = ['\\begin{tabular}{' + alin + '}', '\\toprule',
         '\\rowcolor{Azul1!50}', ' & '.join(encabezado) + ' \\\\', '\\midrule']
    L += [' & '.join(f) + ' \\\\' for f in filas]
    L += ['\\bottomrule', '\\end{tabular}']
    with open(f'tablas/{nombre}.tex', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')
    print(f'Guardada: tablas/{nombre}.tex')


# ---------- Parametros del articulo y supuestos (editables) ----------
# ---- Parametros del articulo ----
Lx, Ly = 200.0, 10.0                   # dominio [m]

dx_art, dy_art = 5.0, 0.25             # espaciamientos [m]

Nx_art = int(round(Lx/dx_art))         # intervalos en x (40)

Ny_art = int(round(Ly/dy_art))         # intervalos en y (40)

dt_art = 0.05                          # paso de tiempo [s]

T_art = 300.0                          # tiempo total [s]

nsteps_art = int(round(T_art/dt_art))  # pasos (6000)

D = 0.1                                # difusion [m^2/s]

k = 0.001                              # decaimiento [1/s]

# ---- SUPUESTOS (no vienen en el articulo, se pueden editar) ----
u_base = 0.5    # velocidad en x [m/s]

v_base = 0.0    # velocidad en y [m/s]

# Frontera: 'D' = Dirichlet (valor de C), 'N' = Neumann (dC/dn con n hacia afuera)
bc_base = {'izq':   ('D', 0.0),
           'der':   ('N', 0.0),
           'abajo': ('N', 0.0),
           'arriba':('N', 0.0)}

# ---- Umbrales de riesgo: VALORES ILUSTRATIVOS (no son del articulo ni de la EPA) ----
CCC = 0.01   # [mg/L]  riesgo bajo si C <= CCC      (del orden de ug/L, que el articulo menciona como relevante)

CMC = 0.05   # [mg/L]  riesgo medio si CCC < C <= CMC, alto si C > CMC

# Diccionario con los parametros del problema base
par_base = dict(Lx=Lx, Ly=Ly, Nx=Nx_art, Ny=Ny_art,
                u=u_base, v=v_base, D=D, k=k, T=T_art, nsteps=nsteps_art)

# Fuente nula (se cambia mas adelante)
sin_fuente = lambda X, Y, t: np.zeros_like(X)


# ---------- Malla ----------
def crear_malla(Lx, Ly, Nx, Ny):
    x = np.linspace(0, Lx, Nx + 1)
    y = np.linspace(0, Ly, Ny + 1)
    dx, dy = Lx/Nx, Ly/Ny
    X, Y = np.meshgrid(x, y, indexing='ij')    # X[i,j] = x_i, Y[i,j] = y_j
    return x, y, dx, dy, X, Y

# ---------- Condiciones de frontera ----------
# valor de la frontera: puede ser un numero o una funcion g(s, t)
def valor_frontera(val, s, t):
    if callable(val):
        return val(s, t)*np.ones_like(s)
    return val*np.ones_like(s)

# Pone las fronteras en C (modifica C). orden = 1 o 2 para Neumann.
def aplicar_fronteras(C, bc, x, y, t, dx, dy, orden=1):
    # primero abajo y arriba, despues izq y der (en las esquinas manda izq/der)
    for lado in ['abajo', 'arriba', 'izq', 'der']:
        tipo, val = bc[lado]
        # fr = nodos de la frontera, v1 y v2 = la primera y segunda fila hacia adentro
        if lado == 'abajo':
            fr, v1, v2 = C[:, 0],  C[:, 1],  C[:, 2]
            g, h = valor_frontera(val, x, t), dy
        elif lado == 'arriba':
            fr, v1, v2 = C[:, -1], C[:, -2], C[:, -3]
            g, h = valor_frontera(val, x, t), dy
        elif lado == 'izq':
            fr, v1, v2 = C[0, :],  C[1, :],  C[2, :]
            g, h = valor_frontera(val, y, t), dx
        else:
            fr, v1, v2 = C[-1, :], C[-2, :], C[-3, :]
            g, h = valor_frontera(val, y, t), dx
        if tipo == 'D':
            fr[:] = g
        elif orden == 1:
            fr[:] = v1 + h*g                      # (fr - v1)/h = q
        else:
            fr[:] = (4*v1 - v2 + 2*h*g)/3         # (3 fr - 4 v1 + v2)/(2h) = q

# ---------- Pasos de los esquemas explicitos ----------
# FTCS: Euler hacia adelante, advección y difusión centradas
def paso_ftcs(C, S, dt, dx, dy, u, v, D, k):
    Cn = C.copy()
    c = C[1:-1, 1:-1]
    adv_x = u*(C[2:, 1:-1] - C[:-2, 1:-1])/(2*dx)
    adv_y = v*(C[1:-1, 2:] - C[1:-1, :-2])/(2*dy)
    dif = D*((C[2:, 1:-1] - 2*c + C[:-2, 1:-1])/dx**2 +
             (C[1:-1, 2:] - 2*c + C[1:-1, :-2])/dy**2)
    Cn[1:-1, 1:-1] = c + dt*(-adv_x - adv_y + dif + S[1:-1, 1:-1] - k*c)
    return Cn

# Upwind: igual que FTCS pero la advección usa la diferencia del lado de donde viene el flujo
def paso_upwind(C, S, dt, dx, dy, u, v, D, k):
    Cn = C.copy()
    c = C[1:-1, 1:-1]
    if u >= 0:
        adv_x = u*(c - C[:-2, 1:-1])/dx
    else:
        adv_x = u*(C[2:, 1:-1] - c)/dx
    if v >= 0:
        adv_y = v*(c - C[1:-1, :-2])/dy
    else:
        adv_y = v*(C[1:-1, 2:] - c)/dy
    dif = D*((C[2:, 1:-1] - 2*c + C[:-2, 1:-1])/dx**2 +
             (C[1:-1, 2:] - 2*c + C[1:-1, :-2])/dy**2)
    Cn[1:-1, 1:-1] = c + dt*(-adv_x - adv_y + dif + S[1:-1, 1:-1] - k*c)
    return Cn


# ---------- Piezas para los esquemas implicitos (CN y ADI) ----------
# Operador 1D en los nodos interiores:  -a*C_x + d*C_xx - kk*C   (filas de frontera en cero)
def operador_1d(n, h, a, d, kk):
    inf = (a/(2*h) + d/h**2)*np.ones(n - 1)     # coeficiente de C_{i-1}
    dia = (-2*d/h**2 - kk)*np.ones(n)           # coeficiente de C_i
    sup = (-a/(2*h) + d/h**2)*np.ones(n - 1)    # coeficiente de C_{i+1}
    L = sps.diags([inf, dia, sup], [-1, 0, 1], format='csr')
    m = np.ones(n); m[0] = 0; m[-1] = 0         # 0 en los nodos de frontera
    return sps.diags(m) @ L

# Matriz n x n con solo las filas 0 y n-1: la ecuacion de frontera
def filas_frontera_1d(n, tipo_ini, tipo_fin, orden):
    B = sps.lil_matrix((n, n))
    for fila, tipo, v1, v2 in [(0, tipo_ini, 1, 2), (n - 1, tipo_fin, n - 2, n - 3)]:
        if tipo == 'D':
            B[fila, fila] = 1.0
        elif orden == 1:
            B[fila, fila] = 1.0;  B[fila, v1] = -1.0
        else:
            B[fila, fila] = 3.0;  B[fila, v1] = -4.0;  B[fila, v2] = 1.0
    return B.tocsr()

# Factor que multiplica al valor de frontera en el lado derecho del sistema
def fac_frontera(tipo, h, orden):
    if tipo == 'D':
        return 1.0
    return h if orden == 1 else 2*h

# Arreglo G con los valores del lado derecho en los nodos de frontera (cero adentro)
def valores_frontera(bc, x, y, t, dx, dy, orden):
    G = np.zeros((len(x), len(y)))
    for lado in ['abajo', 'arriba', 'izq', 'der']:
        tipo, val = bc[lado]
        if lado in ('abajo', 'arriba'):
            g = fac_frontera(tipo, dy, orden)*valor_frontera(val, x, t)
        else:
            g = fac_frontera(tipo, dx, orden)*valor_frontera(val, y, t)
        if lado == 'abajo':    G[:, 0] = g
        elif lado == 'arriba': G[:, -1] = g
        elif lado == 'izq':    G[0, :] = g
        else:                  G[-1, :] = g
    return G

# ---------- Numeros adimensionales del problema ----------
def numeros(par):
    dx, dy = par['Lx']/par['Nx'], par['Ly']/par['Ny']
    dt = par['T']/par['nsteps']
    u, v, D = par['u'], par['v'], par['D']
    return dict(dt=dt, dx=dx, dy=dy,
                CFL=max(abs(u)*dt/dx, abs(v)*dt/dy),      # como en la Ec. 8 del articulo
                Fo=D*dt*(1/dx**2 + 1/dy**2),               # como en la Ec. 9 del articulo
                Pe_x=abs(u)*dx/D, Pe_y=abs(v)*dy/D)        # Peclet de celda


# ---------- Resolver: avanza de t = 0 a t = T con el metodo elegido ----------
# metodo: 'ftcs', 'upwind', 'cn' o 'adi'
# par: diccionario de parametros;  bc: fronteras;  fuente(X, Y, t);  C0: condicion inicial
# orden_neu: orden de la frontera Neumann (1 o 2)
# tope: si max|C| lo pasa (o hay valores no finitos) se detiene y se marca como divergente
# guardar: lista de pasos en los que se guarda una copia de la solucion
def resolver(metodo, par, bc, fuente, C0, orden_neu=1, tope=1e6, guardar=()):
    u, v, D, k = par['u'], par['v'], par['D'], par['k']
    nsteps = par['nsteps']
    x, y, dx, dy, X, Y = crear_malla(par['Lx'], par['Ly'], par['Nx'], par['Ny'])
    nx, ny = len(x), len(y)
    dt = par['T']/nsteps

    C = C0.copy().astype(float)
    aplicar_fronteras(C, bc, x, y, 0.0, dx, dy, orden_neu)
    snaps = {}
    if 0 in guardar:
        snaps[0] = C.copy()
    explota = None

    t_ini = time.perf_counter()

    # ----- preparacion (se hace una sola vez) -----
    if metodo in ('cn', 'adi'):
        a = dt/2
        # la reaccion se reparte mitad y mitad entre Lx y Ly
        Lx1 = operador_1d(nx, dx, u, D, k/2)
        Ly1 = operador_1d(ny, dy, v, D, k/2)
        Ix, Iy = sps.identity(nx, format='csr'), sps.identity(ny, format='csr')
        Bx = filas_frontera_1d(nx, bc['izq'][0], bc['der'][0], orden_neu)
        By = filas_frontera_1d(ny, bc['abajo'][0], bc['arriba'][0], orden_neu)
        mx = np.ones(nx); mx[[0, -1]] = 0
        my = np.ones(ny); my[[0, -1]] = 0

    if metodo == 'cn':
        # sistema completo de (nx*ny) incognitas, con C.ravel() (indice = i*ny + j)
        L2 = sps.kron(Lx1, Iy) + sps.kron(Ix, Ly1)
        I2 = sps.identity(nx*ny, format='csr')
        interior = np.outer(mx, my).ravel()                  # 1 en nodos interiores, 0 en frontera
        B2 = sps.kron(Bx, Iy) + sps.kron(sps.diags(mx), By)  # filas de frontera (izq/der mandan en esquinas)
        LHS = sps.diags(interior) @ (I2 - a*L2) + B2
        Mder = (I2 + a*L2).tocsr()
        lu = spla.splu(LHS.tocsc())

    if metodo == 'adi':
        # un sistema tridiagonal por direccion, se factoriza una sola vez
        lu_x = spla.splu((sps.diags(mx) @ (Ix - a*Lx1) + Bx).tocsc())
        lu_y = spla.splu((sps.diags(my) @ (Iy - a*Ly1) + By).tocsc())

    # ----- bucle en el tiempo -----
    with np.errstate(all='ignore'):
        for n in range(nsteps):
            t = n*dt

            if metodo == 'ftcs':
                C = paso_ftcs(C, fuente(X, Y, t), dt, dx, dy, u, v, D, k)
                aplicar_fronteras(C, bc, x, y, t + dt, dx, dy, orden_neu)

            elif metodo == 'upwind':
                C = paso_upwind(C, fuente(X, Y, t), dt, dx, dy, u, v, D, k)
                aplicar_fronteras(C, bc, x, y, t + dt, dx, dy, orden_neu)

            elif metodo == 'cn':
                S = fuente(X, Y, t + dt/2)
                G = valores_frontera(bc, x, y, t + dt, dx, dy, orden_neu)
                rhs = interior*(Mder @ C.ravel() + dt*S.ravel()) + G.ravel()
                C = lu.solve(rhs).reshape(nx, ny)

            elif metodo == 'adi':
                S = fuente(X, Y, t + dt/2)
                # medio paso: implicito en x
                rhs = C + a*(Ly1 @ C.T).T + a*S
                G = valores_frontera(bc, x, y, t + dt/2, dx, dy, orden_neu)
                rhs[0, :], rhs[-1, :] = G[0, :], G[-1, :]
                Cs = lu_x.solve(rhs)
                # medio paso: implicito en y
                rhs = Cs + a*(Lx1 @ Cs) + a*S
                G = valores_frontera(bc, x, y, t + dt, dx, dy, orden_neu)
                rhs[:, 0], rhs[:, -1] = G[:, 0], G[:, -1]
                C = lu_y.solve(np.ascontiguousarray(rhs.T)).T
                aplicar_fronteras(C, bc, x, y, t + dt, dx, dy, orden_neu)

            else:
                raise ValueError(metodo)

            if (n + 1) in guardar:
                snaps[n + 1] = C.copy()
            if (not np.all(np.isfinite(C))) or np.max(np.abs(C)) > tope:
                explota = n + 1
                break

    cpu = time.perf_counter() - t_ini
    return dict(C=C, cpu=cpu, snaps=snaps, explota=explota, dt=dt, nsteps=nsteps)

METODOS = ['ftcs', 'upwind', 'cn', 'adi']

NOMBRE = {'ftcs': 'FTCS', 'upwind': 'Upwind', 'cn': 'Crank-Nicolson', 'adi': 'ADI'}


if __name__ == '__main__':
    # Prueba rapida: pulso gaussiano con los parametros del articulo durante 20 s
    par = dict(par_base)
    par['T'] = 20.0
    par['nsteps'] = 400
    x, y, dx, dy, X, Y = crear_malla(par['Lx'], par['Ly'], par['Nx'], par['Ny'])
    C0 = 10*np.exp(-((X - 50)**2/(2*10**2) + (Y - 5)**2/(2*1.5**2)))
    nm = numeros(par)
    print(f"CFL = {nm['CFL']:.3f}   Fo = {nm['Fo']:.4f}   Pe_x = {nm['Pe_x']:.1f}   Pe_y = {nm['Pe_y']:.1f}")
    for m in METODOS:
        r = resolver(m, par, bc_base, sin_fuente, C0)
        print(f"{NOMBRE[m]:<16} max C = {r['C'].max():8.4f}   min C = {r['C'].min():10.2e}   CPU = {r['cpu']:.3f} s")
