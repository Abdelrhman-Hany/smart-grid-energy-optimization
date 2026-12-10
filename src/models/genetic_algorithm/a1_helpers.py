def is_unint(cycle_type):
    if cycle_type not in ("uninterruptible", "interruptible"):
        raise ValueError(f"Invalid cycle type: {cycle_type}")

    return cycle_type == "uninterruptible"


def copy_gene(gene):
    if gene and isinstance(gene[0], list):
        return [list(run) for run in gene]

    return list(gene)


def copy_individual(individual):
    return [copy_gene(gene) for gene in individual]


def normalize_gene(gene):
    if gene and isinstance(gene[0], list):
        return sorted(sorted(run) for run in gene)

    return sorted(gene)


def individual_key(individual):
    normalized = []

    for gene in individual:
        gene = normalize_gene(gene)

        if gene and isinstance(gene[0], list):
            normalized.append(
                tuple(tuple(run) for run in gene)
            )
        else:
            normalized.append(tuple(gene))

    return tuple(normalized)


def runs_overlap(start1, start2, duration):
    return (
        start1 < start2 + duration
        and start2 < start1 + duration
    )


def used_hours(gene):
    return {
        hour
        for run in gene
        for hour in run
    }
