
from .a1_helpers import copy_gene


def crossover(parent1, parent2, rng):

    child1 = []
    child2 = []

    for gene1, gene2 in zip(parent1, parent2):

        if rng.random() < 0.5:
            first, second = gene1, gene2
        else:
            first, second = gene2, gene1

        child1.append(
            copy_gene(first)
        )

        child2.append(
            copy_gene(second)
        )

    return child1, child2
