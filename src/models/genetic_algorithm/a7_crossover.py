
from .a1_helpers import copy_gene


def uniform_crossover(parent1, parent2, rng):
    child1 = []
    child2 = []

    for gene1, gene2 in zip(parent1, parent2):
        if rng.random() < 0.5:
            first, second = gene1, gene2
        else:
            first, second = gene2, gene1

        child1.append(copy_gene(first))
        child2.append(copy_gene(second))

    return child1, child2


def one_point_crossover(parent1, parent2, rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same chromosome length.")

    if len(parent1) < 2:
        return (
            [copy_gene(gene) for gene in parent1],
            [copy_gene(gene) for gene in parent2],
        )

    point = rng.randint(1, len(parent1) - 1)

    child1 = (
        [copy_gene(gene) for gene in parent1[:point]]
        + [copy_gene(gene) for gene in parent2[point:]]
    )

    child2 = (
        [copy_gene(gene) for gene in parent2[:point]]
        + [copy_gene(gene) for gene in parent1[point:]]
    )

    return child1, child2


def two_point_crossover(parent1, parent2, rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same chromosome length.")

    if len(parent1) < 3:
        return (
            [copy_gene(gene) for gene in parent1],
            [copy_gene(gene) for gene in parent2],
        )

    point1, point2 = sorted(
        rng.sample(range(1, len(parent1)), 2)
    )

    child1 = (
        [copy_gene(gene) for gene in parent1[:point1]]
        + [copy_gene(gene) for gene in parent2[point1:point2]]
        + [copy_gene(gene) for gene in parent1[point2:]]
    )

    child2 = (
        [copy_gene(gene) for gene in parent2[:point1]]
        + [copy_gene(gene) for gene in parent1[point1:point2]]
        + [copy_gene(gene) for gene in parent2[point2:]]
    )

    return child1, child2
