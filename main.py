#!/usr/bin/env python3
"""0/1 Knapsack Blitz solver (make.fun, Python 3.13 stdlib only).

Reads the batch from /input/<id>.in, writes answers to /output/<id>.out.
(The harness passes those mounts as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
in the environment — honored here, falling back to /input and /output.
For local testing: `python3 main.py <infile> <outfile>`.)

Method picked per case (every case meets at least one of the four bounds):
  * all usable items fit            -> sum of values
  * n*W small                       -> DP over capacities
  * n*sum(values) small             -> DP over values (min weight per value)
  * n <= 30                         -> meet in the middle
  * otherwise                       -> Pareto-frontier DP (safety net)
Items with value 0 never help; items heavier than W never fit.
The DP inner loops use list comprehensions over slice copies (the old row),
which benchmarked ~2.6x faster than map(max, ...)/map(add, ...) here.
"""

import os
import sys
from bisect import bisect_right

INF = float("inf")  # replaced per case by a finite bound where needed


def solve_capacity(items, W):
    """DP over capacities. items: list of (w, v), w <= W, v > 0. Cost n*W."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[c] = max(dp[c], dp[c-w] + v) for c >= w, from the old row.
        # dp[w:] is a slice copy, so zip reads old values; the comprehension
        # body runs in the eval loop and beats map(max, ...)/map(add, ...).
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def solve_value(items, W, sum_v):
    """DP over values: dp[x] = min weight achieving value x. Cost n*sum_v."""
    INF_W = W + 1  # any weight > W is infeasible; weights only grow from here
    dp = [INF_W] * (sum_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    for x in range(sum_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _subsets(items, W):
    """All (weight, value) pairs of subsets with weight <= W."""
    res = [(0, 0)]
    for w, v in items:
        res += [(a + w, b + v) for a, b in res if a + w <= W]
    return res


def solve_mitm(items, W):
    """Meet in the middle, n <= 30."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort()
    # Pareto-filter right: increasing weight, strictly increasing value.
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_frontier(items, W):
    """Pareto-frontier DP: keep (weight, value) pairs no other pair beats."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(a + w, b + v) for a, b in frontier if a + w <= W]
        if not cand:
            continue
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for a, b in merged:
            if b > best:
                new.append((a, b))
                best = b
        frontier = new
    return frontier[-1][1] if frontier else 0


def solve_case(items, W):
    """items: raw (w, v) list. Returns the optimal total value."""
    # Keep only usable items; value-0 items can never improve the answer.
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable or W <= 0:
        return 0
    n = len(usable)
    if n == 1:
        return usable[0][1]
    sum_w = 0
    sum_v = 0
    for w, v in usable:
        sum_w += w
        sum_v += v
    if sum_w <= W:
        return sum_v

    # NOTE: no dominance pruning here. In 0/1 knapsack an item that is
    # lighter and more valuable than another can still be taken together
    # with it (e.g. W=10, (4,40)+(6,30)=70), so dropping the "dominated"
    # item would change the answer. Same-weight duplicates must stay too.

    cost_cap = n * (W + 1) if W <= 2_000_000 else None
    cost_val = n * (sum_v + 1)
    if cost_cap is not None and cost_cap <= 2_000_000 and (
        cost_val > 2_000_000 or cost_cap <= cost_val
    ):
        return solve_capacity(usable, W)
    if cost_val <= 2_000_000:
        return solve_value(usable, W, sum_v)
    if n <= 30:
        return solve_mitm(usable, W)
    if cost_cap is not None:
        return solve_capacity(usable, W)
    return solve_frontier(usable, W)


def main(argv):
    if len(argv) > 1:
        in_path = argv[1]
        out_path = argv[2] if len(argv) > 2 else None
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = os.listdir(in_dir)
        in_path = os.path.join(in_dir, names[0])
        out_path = None
    if out_path is None:
        base = os.path.basename(in_path)
        if base.endswith(".in"):
            base = base[:-3]
        out_path = os.path.join(out_dir, base + ".out")
        os.makedirs(out_dir, exist_ok=True)

    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    if not nums:
        answers = []
    else:
        t = nums[0]
        pos = 1
        answers = []
        for _ in range(t):
            n = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            answers.append(solve_case(items, W))

    with open(out_path, "wb") as f:
        f.write("\n".join(map(str, answers)).encode())
        if answers:
            f.write(b"\n")


if __name__ == "__main__":
    main(sys.argv)
