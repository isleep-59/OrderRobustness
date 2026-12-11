from .base import SolverResult, problem_fitness
from .random_solver import BudgetedRandomSolver, run_random_k_trials
from .sa_solver import SimulatedAnnealingSolver
from .hill_climbing_solver import HillClimbingSolver
from .pmx_repair_ga import PMXRepairGASolver
from .sparse_memetic_ga import SparseMemeticGASolver

__all__ = ["SolverResult", "problem_fitness", "BudgetedRandomSolver",
           "run_random_k_trials", "SimulatedAnnealingSolver", "PMXRepairGASolver",
           "SparseMemeticGASolver", "HillClimbingSolver", "build_solver"]


def build_solver(name: str, **kwargs):
    """Construct a solver; sparse aliases fix the local-search ablation."""
    factories = {
        "random": BudgetedRandomSolver, "budgeted_random": BudgetedRandomSolver,
        "sa": SimulatedAnnealingSolver, "simulated_annealing": SimulatedAnnealingSolver,
        "hill_climbing": HillClimbingSolver, "hc": HillClimbingSolver,
        "pmx_repair": PMXRepairGASolver, "pmx_ga": PMXRepairGASolver,
    }
    if name in ("sparse_ga", "sparse_memetic_ga"):
        enabled = name == "sparse_memetic_ga"
        if "enable_local_search" in kwargs and kwargs["enable_local_search"] != enabled:
            raise ValueError(f"{name} fixes enable_local_search={enabled}")
        kwargs["enable_local_search"] = enabled
        return SparseMemeticGASolver(**kwargs)
    if name not in factories:
        raise ValueError(f"Unknown solver: {name!r}")
    return factories[name](**kwargs)
