"""Pruebas de validez: python -m pytest tests  (o: python tests/test_cvrp.py)"""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cvrp import *

HERE = os.path.dirname(__file__)
INST = os.path.join(HERE, "..", "instances")

def test_optimal_solution_cost():
    """La solucion optima publicada de A-n32-k5 debe costar 784 con nuestra distancia."""
    inst = read_vrp(os.path.join(INST, "A-n32-k5.vrp"))
    routes = []
    for line in open(os.path.join(HERE, "A-n32-k5.sol")):
        if line.startswith("Route"):
            routes.append([int(x) for x in line.split(":")[1].split()])
    assert sorted(c for r in routes for c in r) == list(range(1, inst.n + 1))
    assert all(sum(inst.demand[c] for c in r) <= inst.Q for r in routes)
    assert route_cost(routes, inst) == 784

def test_split_consistency_and_feasibility():
    inst = read_vrp(os.path.join(INST, "A-n32-k5.vrp"))
    rng = random.Random(1)
    for _ in range(50):
        p = list(range(1, inst.n + 1)); rng.shuffle(p)
        c, routes = split_routes(p, inst)
        assert c == split_cost(p, inst) == route_cost(routes, inst)
        assert all(sum(inst.demand[x] for x in r) <= inst.Q for r in routes)
        assert sorted(x for r in routes for x in r) == sorted(p)

def test_operators_return_permutations():
    rng = random.Random(2)
    base = list(range(1, 31))
    for _ in range(200):
        a, b = base[:], base[:]; rng.shuffle(a); rng.shuffle(b)
        ch = order_crossover(a, b, rng); swap_mutation(ch, rng)
        assert sorted(ch) == base
        x = a[:]; apply_swaps(x, swap_sequence(a, b)); assert x == b

def test_algorithms_run_and_are_monotone():
    inst = read_vrp(os.path.join(INST, "A-n32-k5.vrp"))
    pop0 = initial_population(inst, 20, "test")
    for name in ALGOS:
        best, bc, hist, evals, cpu, cum = timed_run(name, inst, pop0, 10, "t")
        assert bc == split_cost(best, inst) == hist[-1]
        assert all(hist[i] >= hist[i + 1] for i in range(len(hist) - 1))

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
