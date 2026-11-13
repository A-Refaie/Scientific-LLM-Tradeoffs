"""
Shared calibration/coverage rater-assignment logic for the A13 human-eval scripts
(build_human_eval_sample.py, build_human_eval_sample_qapair.py).

Given a pool of items already grouped into strata (e.g. config x score-tercile), picks:
  - a calibration set: every rater rates these same items (enables IRR stats)
  - per-rater coverage sets: each item rated by one or more raters

Both sets are drawn proportionally across strata (largest-remainder rounding), so the
strata composition of the calibration set and of the coverage pool roughly matches the
overall pool's strata composition rather than being dominated by whichever stratum
happens to shuffle first.

Coverage pool size is fixed independent of n_raters (2026-08-25, by design
when scaling from 6 to 8 raters: "use from the same pool" - i.e. adding raters should
increase overlap on the already-selected items rather than pull in new, never-before-
seen ones). Each rater draws an independent random sample of coverage_per_rater items
from that fixed pool - no duplicates within one rater's own set, but overlap across
raters is expected (and desired: it's what makes the added raters strengthen reliability
on the existing sample rather than just widening it) once n_raters * coverage_per_rater
exceeds the pool size.
"""
import random


def _largest_remainder_allocation(stratum_sizes, total):
    """Proportionally allocate `total` slots across strata sized by stratum_sizes (dict),
    using largest-remainder rounding so allocations sum exactly to min(total, sum(sizes))."""
    pool_size = sum(stratum_sizes.values())
    total = min(total, pool_size)
    if pool_size == 0 or total == 0:
        return {k: 0 for k in stratum_sizes}

    raw = {k: total * n / pool_size for k, n in stratum_sizes.items()}
    alloc = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(alloc.values())
    # Give the leftover slots to the strata with the largest fractional remainder.
    fractional = sorted(raw.items(), key=lambda kv: kv[1] - alloc[kv[0]], reverse=True)
    for k, _ in fractional[:remainder]:
        alloc[k] += 1

    # Cap at each stratum's actual size and push any overflow to strata with spare room.
    overflow = 0
    for k in alloc:
        if alloc[k] > stratum_sizes[k]:
            overflow += alloc[k] - stratum_sizes[k]
            alloc[k] = stratum_sizes[k]
    while overflow > 0:
        moved = False
        for k in sorted(alloc, key=lambda k: stratum_sizes[k] - alloc[k], reverse=True):
            if stratum_sizes[k] - alloc[k] > 0:
                alloc[k] += 1
                overflow -= 1
                moved = True
                if overflow == 0:
                    break
        if not moved:
            break
    return alloc


def assign_raters(item_ids_by_stratum, n_raters, calibration_n, coverage_per_rater, seed,
                   coverage_pool_size=None, pinned_calibration_ids=None, reserved_ids=None):
    """
    item_ids_by_stratum: dict[stratum_key -> list of item_ids]
    coverage_pool_size: total distinct coverage items to select (independent of
        n_raters). Defaults to n_raters * coverage_per_rater (the original disjoint-
        assignment behavior, when the pool is exactly big enough for one pass with no
        reuse); pass an explicit value to keep the pool fixed while scaling n_raters.
    pinned_calibration_ids: use exactly these item ids as the calibration set instead of
        selecting a fresh one, for any that are still present somewhere in
        item_ids_by_stratum (silently topping up any that aren't, via the normal
        proportional selection, to still reach calibration_n). Calibration is meant to be
        a fixed shared reference set - without this, changing the eligible item universe
        at all (e.g. adding a new config) reshuffles the ENTIRE downstream RNG sequence
        (dict/list iteration order shifts), silently picking a different calibration set
        even for strata whose own data didn't change - confirmed directly (2026-09-07):
        adding 3 new roster configs changed 15/15 calibration items even though most of
        the original 15's own configs were untouched, despite all 15 still being eligible.
    reserved_ids: items already claimed by an external pin (e.g. a specific rater's
        preserved coverage set, applied by the caller AFTER this function returns) -
        removed from the pool up front so neither calibration top-up nor the general
        coverage selection can pick them too. Without this, confirmed directly
        (2026-09-08): a calibration top-up and a separately-pinned rater's coverage item
        collided on the exact same underlying item under two different sample_ids, which
        would have shown that rater the identical (question, answer_a, answer_b) content
        twice, once mislabeled as an independent calibration item.
    Returns: (calibration_ids: list[item_id], rater_coverage: dict[rater_idx(0-based) -> list[item_id]])
    """
    rng = random.Random(seed)
    reserved = set(reserved_ids or [])
    shuffled = {}
    for k, ids in item_ids_by_stratum.items():
        ids = [i for i in list(ids) if i not in reserved]
        rng.shuffle(ids)
        shuffled[k] = ids

    if pinned_calibration_ids is not None:
        all_ids = {i for ids in shuffled.values() for i in ids}
        calibration_ids = [i for i in pinned_calibration_ids if i in all_ids]
        pinned_set = set(calibration_ids)
        remaining = {k: [i for i in ids if i not in pinned_set] for k, ids in shuffled.items()}
        still_needed = calibration_n - len(calibration_ids)
        if still_needed > 0:
            remaining_sizes = {k: len(v) for k, v in remaining.items()}
            top_up_alloc = _largest_remainder_allocation(remaining_sizes, still_needed)
            for k, ids in remaining.items():
                n = top_up_alloc.get(k, 0)
                calibration_ids.extend(ids[:n])
                remaining[k] = ids[n:]
    else:
        stratum_sizes = {k: len(v) for k, v in shuffled.items()}
        calib_alloc = _largest_remainder_allocation(stratum_sizes, calibration_n)

        calibration_ids = []
        remaining = {}
        for k, ids in shuffled.items():
            n_calib = calib_alloc.get(k, 0)
            calibration_ids.extend(ids[:n_calib])
            remaining[k] = ids[n_calib:]

    if coverage_pool_size is None:
        coverage_pool_size = n_raters * coverage_per_rater
    remaining_sizes = {k: len(v) for k, v in remaining.items()}
    cov_alloc = _largest_remainder_allocation(remaining_sizes, coverage_pool_size)

    # Build one flat, stratum-interleaved coverage pool so it stays proportionally
    # stratified regardless of how it's later sampled per rater.
    per_stratum_coverage = {k: remaining[k][:cov_alloc.get(k, 0)] for k in remaining}
    coverage_pool = []
    cursors = {k: 0 for k in per_stratum_coverage}
    active = True
    while active:
        active = False
        for k in per_stratum_coverage:
            c = cursors[k]
            if c < len(per_stratum_coverage[k]):
                coverage_pool.append(per_stratum_coverage[k][c])
                cursors[k] += 1
                active = True

    # Deal the pool in two passes rather than sampling each rater independently:
    # independent per-rater sampling risks leaving a chunk of the pool completely
    # unrated by anyone whenever n_raters * coverage_per_rater isn't much bigger than
    # the pool (e.g. verified: 8 raters x 10 independently sampled from a 60-item pool
    # left ~18 items with zero raters). Pass 1 round-robins a shuffled pool once so
    # every item gets at least one rater; pass 2 tops each rater up to
    # coverage_per_rater with additional draws (no duplicates within one rater's own
    # list, but overlap across raters - the whole point once demand exceeds the pool).
    rng2 = random.Random(seed + 1)
    rater_coverage = {r: [] for r in range(n_raters)}

    pool_shuffled = list(coverage_pool)
    rng2.shuffle(pool_shuffled)
    for i, item in enumerate(pool_shuffled):
        rater_coverage[i % n_raters].append(item)

    for r in range(n_raters):
        have = set(rater_coverage[r])
        need = coverage_per_rater - len(rater_coverage[r])
        if need <= 0:
            continue
        candidates = [x for x in coverage_pool if x not in have]
        extra = candidates if len(candidates) <= need else rng2.sample(candidates, need)
        rater_coverage[r].extend(extra)

    return calibration_ids, rater_coverage
