"""Operator Evolutionary Permutation-Safe untuk Konstruksi S-Box 8-bit 100% From-Scratch.

Pemilik modul: Rozi (Machine Learning & Evolutionary Optimization).

Catatan penting (Kepatuhan Non-Aljabar):
- Inisialisasi populasi 100% acak murni (`random_scratch`) — TIDAK menggunakan
  polinomial ireduksibel, matriks affine, maupun seeding/variasi AES S-Box.
- Seluruh operator (inisialisasi, CX, PMX, OX, multi-swap, local swap) bersifat
  permutation-safe sehingga bijectivity & balance selalu terjaga 100%.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from src.sbox_core import get_aes_sbox


def is_valid_permutation(chrom: Sequence[int]) -> bool:
    """Pemeriksaan cepat apakah kromosom adalah permutasi lengkap 0..255."""
    return len(chrom) == 256 and len(set(chrom)) == 256 and min(chrom) == 0 and max(chrom) == 255


def apply_multi_swap(
    sbox: Sequence[int],
    num_swaps: int,
    rng: random.Random,
) -> list[int]:
    """Melakukan tepat `num_swaps` pertukaran posisi acak (i != j) pada salinan permutasi."""
    if num_swaps < 0:
        raise ValueError(f"num_swaps harus >= 0, diterima {num_swaps}.")
    out = list(sbox)
    n = len(out)
    for _ in range(num_swaps):
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        out[i], out[j] = out[j], out[i]
    return out


def create_random_sbox(rng: random.Random) -> list[int]:
    """Membuat satu permutasi acak seragam dari bilangan 0..255 (100% from-scratch)."""
    chrom = list(range(256))
    rng.shuffle(chrom)
    return chrom


def initialize_population_with_summary(
    config: dict[str, Any],
    rng: random.Random | None = None,
) -> tuple[list[list[int]], dict[str, int]]:
    """Membentuk populasi awal 100% acak murni (from-scratch) tanpa seeding AES S-Box."""
    rng = rng or random.Random(int(config.get("seed", 42)))
    ga_cfg = config.get("ga", {})
    init_cfg = config.get("initialization", {})

    mode = str(init_cfg.get("mode", "random_scratch")).lower().strip()
    if mode != "random_scratch":
        raise ValueError(
            f"Mode inisialisasi {mode!r} tidak diizinkan. "
            "Gunakan 'random_scratch' (100% acak murni tanpa seeding AES/aljabar)."
        )

    pop_size = int(ga_cfg.get("population_size", 40))
    if pop_size < 2:
        raise ValueError(f"population_size minimal 2, diterima {pop_size}.")

    ensure_unique = bool(ga_cfg.get("ensure_unique_initial", True))
    population: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    for _ in range(pop_size):
        cand = create_random_sbox(rng)
        while ensure_unique and tuple(cand) in seen:
            cand = create_random_sbox(rng)
        if not is_valid_permutation(cand):
            raise RuntimeError("Inisialisasi menghasilkan kromosom tidak valid.")
        seen.add(tuple(cand))
        population.append(cand)

    return population, {"random_scratch": pop_size}


def initialize_population(
    config: dict[str, Any],
    rng: random.Random | None = None,
) -> list[list[int]]:
    """Kontrak antarmuka: mengembalikan list populasi awal valid sepanjang population_size."""
    pop, _ = initialize_population_with_summary(config, rng=rng)
    return pop


def binary_tournament_selection(
    population: Sequence[list[int]],
    fitness_values: Sequence[float],
    rng: random.Random,
    tournament_size: int = 2,
) -> list[int]:
    """Seleksi Binary Tournament (atau k-tournament) berbasis fitness tertinggi."""
    n = len(population)
    if n < tournament_size:
        raise ValueError(f"Populasi ({n}) lebih kecil dari tournament_size ({tournament_size}).")
    competitors = rng.sample(range(n), tournament_size)
    best_idx = max(competitors, key=lambda idx: fitness_values[idx])
    return list(population[best_idx])


def cycle_crossover(
    parent1: Sequence[int],
    parent2: Sequence[int],
    rng: random.Random | None = None,
) -> tuple[list[int], list[int]]:
    """Cycle Crossover (CX) — menjaga posisi absolut siklus elemen & sifat permutasi."""
    del rng
    n = len(parent1)
    c1 = [-1] * n
    c2 = [-1] * n
    pos_in_p1 = {val: idx for idx, val in enumerate(parent1)}

    visited = [False] * n
    cycle_num = 0
    for start in range(n):
        if visited[start]:
            continue
        idx = start
        take_from_p1 = (cycle_num % 2) == 0
        while not visited[idx]:
            visited[idx] = True
            if take_from_p1:
                c1[idx] = parent1[idx]
                c2[idx] = parent2[idx]
            else:
                c1[idx] = parent2[idx]
                c2[idx] = parent1[idx]
            idx = pos_in_p1[parent2[idx]]
        cycle_num += 1

    return c1, c2


def pmx_crossover(
    parent1: Sequence[int],
    parent2: Sequence[int],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Partially Mapped Crossover (PMX) — operator permutasi pembanding."""
    n = len(parent1)
    a, b = sorted(rng.sample(range(n), 2))
    b += 1

    def _pmx_one(p_seg: Sequence[int], p_fill: Sequence[int]) -> list[int]:
        child = [-1] * n
        child[a:b] = p_seg[a:b]
        in_seg = set(p_seg[a:b])
        pos_in_fill = {val: idx for idx, val in enumerate(p_fill)}

        for i in range(a, b):
            val = p_fill[i]
            if val in in_seg:
                continue
            pos = i
            while a <= pos < b:
                mapped_val = p_seg[pos]
                pos = pos_in_fill[mapped_val]
            child[pos] = val

        for i in range(n):
            if child[i] == -1:
                child[i] = p_fill[i]
        return child

    return _pmx_one(parent1, parent2), _pmx_one(parent2, parent1)


def order_crossover(
    parent1: Sequence[int],
    parent2: Sequence[int],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Order Crossover (OX) — mempertahankan urutan relatif gen di luar segmen."""
    n = len(parent1)
    a, b = sorted(rng.sample(range(n), 2))
    b += 1

    def _ox_one(p_seg: Sequence[int], p_ord: Sequence[int]) -> list[int]:
        child = [-1] * n
        child[a:b] = p_seg[a:b]
        used = set(p_seg[a:b])
        order_stream = [
            p_ord[(b + offset) % n] for offset in range(n) if p_ord[(b + offset) % n] not in used
        ]
        fill_positions = [(b + offset) % n for offset in range(n - (b - a))]
        for pos, val in zip(fill_positions, order_stream):
            child[pos] = val
        return child

    return _ox_one(parent1, parent2), _ox_one(parent2, parent1)


def apply_crossover(
    operator_name: str,
    parent1: Sequence[int],
    parent2: Sequence[int],
    crossover_prob: float,
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Menjalankan operator crossover terpilih ('cx', 'pmx', atau 'ox') sesuai probabilitas."""
    if rng.random() > crossover_prob:
        return list(parent1), list(parent2)

    op = operator_name.lower().strip()
    if op == "cx":
        c1, c2 = cycle_crossover(parent1, parent2, rng)
    elif op == "pmx":
        c1, c2 = pmx_crossover(parent1, parent2, rng)
    elif op == "ox":
        c1, c2 = order_crossover(parent1, parent2, rng)
    else:
        raise ValueError(f"Operator crossover tidak dikenal: {operator_name!r}. Pilih: 'cx', 'pmx', 'ox'.")

    if not (is_valid_permutation(c1) and is_valid_permutation(c2)):
        raise RuntimeError(f"Operator crossover {op} menghasilkan offspring tidak valid!")
    return c1, c2


def multi_swap_mutation(
    individual: Sequence[int],
    mutation_prob: float,
    mutation_strength: int,
    rng: random.Random,
) -> tuple[list[int], bool]:
    """Multi-Swap Mutation: dengan probabilitas `mutation_prob` per individu, lakukan `k` swap."""
    if rng.random() < mutation_prob and mutation_strength > 0:
        mutated = apply_multi_swap(individual, mutation_strength, rng)
        return mutated, True
    return list(individual), False


def generate_local_swap_candidate(
    parent: Sequence[int],
    rng: random.Random,
    max_swaps: int = 2,
) -> list[int]:
    """Menghasilkan kandidat tetangga permutasi via 1..max_swaps swap untuk eksploitasi lokal ML."""
    k = 1 if max_swaps <= 1 else rng.randint(1, max_swaps)
    return apply_multi_swap(parent, k, rng)


def population_diversity(
    population: Sequence[Sequence[int]],
    reference_sbox: Sequence[int] | None = None,
) -> dict[str, float | int]:
    """Menghitung metrik keragaman populasi (unique count & Hamming distance ke benchmark eksternal)."""
    n = len(population)
    unique_count = len({tuple(ind) for ind in population})
    ref = list(reference_sbox) if reference_sbox is not None else get_aes_sbox()

    byte_diffs_ref = [sum(1 for a, b in zip(ind, ref) if a != b) for ind in population]
    avg_byte_diff_aes = sum(byte_diffs_ref) / n if n > 0 else 0.0

    if n >= 2:
        step_pairs = min(n, 30)
        pair_diffs = [
            sum(1 for a, b in zip(population[i], population[(i + 1) % n]) if a != b)
            for i in range(step_pairs)
        ]
        pairwise_byte_div = sum(pair_diffs) / len(pair_diffs)
    else:
        pairwise_byte_div = 0.0

    return {
        "population_size": n,
        "unique_count": unique_count,
        "unique_ratio": unique_count / n if n > 0 else 0.0,
        "avg_byte_diff_aes": avg_byte_diff_aes,
        "pairwise_byte_diversity": pairwise_byte_div,
    }
