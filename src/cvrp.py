"""
cvrp.py - Nucleo del proyecto: lectura de instancias Augerat, decodificador Split,
AG estandar, PSO discreto (listas de intercambio) e hibrido AG-PSO.

Convencion de distancia: euclidiana redondeada al entero mas cercano (nint),
que es la usada por CVRPLIB para publicar los optimos de las instancias Augerat.
Solo se usa la biblioteca estandar de Python (reproducible en cualquier equipo).
"""
import math
import random
import time

# ----------------------------------------------------------------------------
# Instancias
# ----------------------------------------------------------------------------

class Instance:
    def __init__(self, name, coords, demand, capacity):
        self.name = name
        self.coords = coords
        self.demand = demand
        self.Q = capacity
        self.N = len(coords)            # nodos incluyendo el deposito (indice 0)
        self.n = self.N - 1             # clientes
        self.d = [[int(math.floor(math.hypot(a[0] - b[0], a[1] - b[1]) + 0.5))
                   for b in coords] for a in coords]


def read_vrp(path):
    name, cap, coords, demand = None, None, {}, {}
    section = None
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            up = line.upper()
            if up.startswith("NAME"):
                name = line.split(":")[1].strip()
            elif up.startswith("CAPACITY"):
                cap = int(line.split(":")[1])
            elif up.startswith("NODE_COORD_SECTION"):
                section = "coord"
            elif up.startswith("DEMAND_SECTION"):
                section = "demand"
            elif up.startswith("DEPOT_SECTION") or up.startswith("EOF"):
                section = None
            elif section == "coord":
                i, x, y = line.split()[:3]
                coords[int(i)] = (float(x), float(y))
            elif section == "demand":
                i, q = line.split()[:2]
                demand[int(i)] = int(q)
    ids = sorted(coords)
    return Instance(name, [coords[i] for i in ids], [demand[i] for i in ids], cap)


# ----------------------------------------------------------------------------
# Decodificador Split (Prins, 2004): tour gigante -> rutas factibles optimas
# ----------------------------------------------------------------------------

def split_cost(perm, inst):
    """Costo de la particion optima del tour gigante `perm` (flota ilimitada)."""
    d, dem, Q = inst.d, inst.demand, inst.Q
    d0 = d[0]
    n = len(perm)
    INF = float("inf")
    V = [INF] * (n + 1)
    V[0] = 0
    for i in range(n):
        vi = V[i]
        load = 0
        path = 0
        prev = 0
        for j in range(i, n):
            c = perm[j]
            load += dem[c]
            if load > Q:
                break
            path += d0[c] if j == i else d[prev][c]
            prev = c
            tot = vi + path + d0[c]
            if tot < V[j + 1]:
                V[j + 1] = tot
    return V[n]


def split_routes(perm, inst):
    """Igual que split_cost pero devuelve (costo, lista de rutas)."""
    d, dem, Q = inst.d, inst.demand, inst.Q
    d0 = d[0]
    n = len(perm)
    INF = float("inf")
    V = [INF] * (n + 1)
    P = [0] * (n + 1)
    V[0] = 0
    for i in range(n):
        vi = V[i]
        load = 0
        path = 0
        prev = 0
        for j in range(i, n):
            c = perm[j]
            load += dem[c]
            if load > Q:
                break
            path += d0[c] if j == i else d[prev][c]
            prev = c
            tot = vi + path + d0[c]
            if tot < V[j + 1]:
                V[j + 1] = tot
                P[j + 1] = i
    routes, j = [], n
    while j > 0:
        i = P[j]
        routes.append(list(perm[i:j]))
        j = i
    routes.reverse()
    return V[n], routes


def route_cost(routes, inst):
    d = inst.d
    tot = 0
    for r in routes:
        tot += d[0][r[0]] + d[r[-1]][0] + sum(d[r[k]][r[k + 1]] for k in range(len(r) - 1))
    return tot


# ----------------------------------------------------------------------------
# Operadores
# ----------------------------------------------------------------------------

def tournament(pop, cost, k, rng):
    best = None
    for _ in range(k):
        i = rng.randrange(len(pop))
        if best is None or cost[i] < cost[best]:
            best = i
    return best


def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    seg = set(p1[a:b + 1])
    fill = [g for g in (p2[b + 1:] + p2[:b + 1]) if g not in seg]
    positions = list(range(b + 1, n)) + list(range(0, a))
    for pos, g in zip(positions, fill):
        child[pos] = g
    return child


def swap_mutation(p, rng):
    i, j = rng.sample(range(len(p)), 2)
    p[i], p[j] = p[j], p[i]


def swap_sequence(x, target):
    """Lista de intercambios de posiciones que transforma x en target."""
    x = x[:]
    pos = [0] * (len(x) + 1)
    for k, g in enumerate(x):
        pos[g] = k
    seq = []
    for i in range(len(x)):
        if x[i] != target[i]:
            j = pos[target[i]]
            seq.append((i, j))
            gi, gj = x[i], x[j]
            x[i], x[j] = gj, gi
            pos[gj], pos[gi] = i, j
    return seq


def apply_swaps(x, seq):
    for i, j in seq:
        x[i], x[j] = x[j], x[i]


def pso_move(x, v, pbest, gbest, w, c1, c2, rng):
    """Actualiza (x, v) in situ con la regla de listas de intercambio."""
    new_v = [s for s in v if rng.random() < w]
    p1 = min(1.0, c1 * rng.random())
    p2 = min(1.0, c2 * rng.random())
    new_v += [s for s in swap_sequence(x, pbest) if rng.random() < p1]
    new_v += [s for s in swap_sequence(x, gbest) if rng.random() < p2]
    if len(new_v) > len(x):                      # acota la longitud de la velocidad
        new_v = new_v[-len(x):]
    apply_swaps(x, new_v)
    return new_v


# ----------------------------------------------------------------------------
# Utilidades de experimento
# ----------------------------------------------------------------------------

def initial_population(inst, pop_size, seed_key):
    """Poblacion inicial identica para los tres algoritmos con la misma semilla
    (diseno pareado / numeros aleatorios comunes)."""
    rng = random.Random(seed_key)
    base = list(range(1, inst.n + 1))
    pop = []
    for _ in range(pop_size):
        p = base[:]
        rng.shuffle(p)
        pop.append(p)
    return pop


def t95(history):
    """Primera iteracion en la que se logra >=95 % de la mejora total
    (history[0] = mejor costo inicial, history[-1] = costo final)."""
    z0, zf = history[0], history[-1]
    if z0 == zf:
        return 0
    thr = z0 - 0.95 * (z0 - zf)
    for t, z in enumerate(history):
        if z <= thr:
            return t
    return len(history) - 1


# ----------------------------------------------------------------------------
# Algoritmos. Todos devuelven (mejor_perm, mejor_costo, historial, n_evaluaciones)
# ----------------------------------------------------------------------------

def run_ga(inst, pop0, iters, rng, pc=0.9, pm=0.2, k=3, elite=2, tlog=None):
    pop = [p[:] for p in pop0]
    cost = [split_cost(p, inst) for p in pop]
    evals = len(pop)
    N = len(pop)
    bi = min(range(N), key=cost.__getitem__)
    best, bestc = pop[bi][:], cost[bi]
    hist = [bestc]
    if tlog is not None: tlog.append(time.process_time())
    for _ in range(iters):
        order = sorted(range(N), key=cost.__getitem__)
        new_pop = [pop[i][:] for i in order[:elite]]
        new_cost = [cost[i] for i in order[:elite]]
        while len(new_pop) < N:
            a = pop[tournament(pop, cost, k, rng)]
            b = pop[tournament(pop, cost, k, rng)]
            child = order_crossover(a, b, rng) if rng.random() < pc else a[:]
            if rng.random() < pm:
                swap_mutation(child, rng)
            c = split_cost(child, inst)
            evals += 1
            new_pop.append(child)
            new_cost.append(c)
        pop, cost = new_pop, new_cost
        bi = min(range(N), key=cost.__getitem__)
        if cost[bi] < bestc:
            best, bestc = pop[bi][:], cost[bi]
        hist.append(bestc)
        if tlog is not None: tlog.append(time.process_time())
    return best, bestc, hist, evals


def run_pso(inst, pop0, iters, rng, w=0.5, c1=1.0, c2=1.0, tlog=None):
    X = [p[:] for p in pop0]
    N = len(X)
    V = [[] for _ in range(N)]
    cost = [split_cost(p, inst) for p in X]
    evals = N
    PB = [p[:] for p in X]
    pbc = cost[:]
    gi = min(range(N), key=pbc.__getitem__)
    gbest, gbc = PB[gi][:], pbc[gi]
    hist = [gbc]
    if tlog is not None: tlog.append(time.process_time())
    for _ in range(iters):
        for i in range(N):
            V[i] = pso_move(X[i], V[i], PB[i], gbest, w, c1, c2, rng)
            c = split_cost(X[i], inst)
            evals += 1
            if c < pbc[i]:
                pbc[i], PB[i] = c, X[i][:]
                if c < gbc:
                    gbc, gbest = c, X[i][:]
        hist.append(gbc)
        if tlog is not None: tlog.append(time.process_time())
    return gbest, gbc, hist, evals


def run_hybrid(inst, pop0, iters, rng, w=0.5, c1=1.0, c2=1.0, pc=0.9, pm=0.2, k=3, tlog=None):
    """AG-PSO: la mitad de la poblacion se mueve con PSO (hacia pbest y gbest) y la
    otra mitad se renueva con operadores geneticos (torneo sobre las memorias pbest,
    cruce OX y mutacion por intercambio). Mismo presupuesto: N evaluaciones/iteracion."""
    X = [p[:] for p in pop0]
    N = len(X)
    half = N // 2
    V = [[] for _ in range(N)]
    cost = [split_cost(p, inst) for p in X]
    evals = N
    PB = [p[:] for p in X]
    pbc = cost[:]
    gi = min(range(N), key=pbc.__getitem__)
    gbest, gbc = PB[gi][:], pbc[gi]
    hist = [gbc]
    if tlog is not None: tlog.append(time.process_time())
    for _ in range(iters):
        for i in range(half):                               # grupo PSO
            V[i] = pso_move(X[i], V[i], PB[i], gbest, w, c1, c2, rng)
            c = split_cost(X[i], inst)
            evals += 1
            if c < pbc[i]:
                pbc[i], PB[i] = c, X[i][:]
                if c < gbc:
                    gbc, gbest = c, X[i][:]
        for i in range(half, N):                            # grupo genetico
            a = PB[tournament(PB, pbc, k, rng)]
            b = PB[tournament(PB, pbc, k, rng)]
            child = order_crossover(a, b, rng) if rng.random() < pc else a[:]
            if rng.random() < pm:
                swap_mutation(child, rng)
            c = split_cost(child, inst)
            evals += 1
            X[i], V[i] = child, []
            if c < pbc[i]:
                pbc[i], PB[i] = c, child[:]
                if c < gbc:
                    gbc, gbest = c, child[:]
        hist.append(gbc)
        if tlog is not None: tlog.append(time.process_time())
    return gbest, gbc, hist, evals


ALGOS = {"AG": run_ga, "PSO": run_pso, "AG-PSO": run_hybrid}


def timed_run(name, inst, pop0, iters, seed_key, **kw):
    rng = random.Random(seed_key)
    tlog = []
    t0 = time.process_time()
    best, bc, hist, evals = ALGOS[name](inst, pop0, iters, rng, tlog=tlog, **kw)
    cpu = time.process_time() - t0
    cum = [t - t0 for t in tlog]          # CPU acumulado tras cada iteracion (0..iters)
    return best, bc, hist, evals, cpu, cum
