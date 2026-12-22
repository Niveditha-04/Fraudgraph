"""
Checks whether any wallet-graph edge connects wallets whose time_step puts
them in different splits (train 1-34, val 35-39, test 40-49). If so, a
split's GNN embeddings aggregate neighbor features from outside its own
time range during message passing.
"""
import torch

from data.prepare_elliptic_pp import validate_and_cache


def main():
    data = validate_and_cache()
    ts = data.time_step
    src, dst = data.edge_index

    def split_of(t):
        s = torch.full_like(t, -1)
        s[(t >= 1) & (t <= 34)] = 0
        s[(t >= 35) & (t <= 39)] = 1
        s[(t >= 40) & (t <= 49)] = 2
        return s

    s_src, s_dst = split_of(ts[src]), split_of(ts[dst])
    both_in_range = (s_src >= 0) & (s_dst >= 0)
    cross_split = (s_src != s_dst) & both_in_range

    n_total = data.edge_index.shape[1]
    n_cross = int(cross_split.sum())
    print(f"total directed edges: {n_total}")
    print(f"edges with both endpoints in a labeled split's time range: {int(both_in_range.sum())}")
    print(f"of those, edges crossing a split boundary: {n_cross} ({100 * n_cross / int(both_in_range.sum()):.1f}%)")

    names = {0: "train", 1: "val", 2: "test"}
    import collections
    pairs = collections.Counter()
    for a, b in zip(s_src[both_in_range].tolist(), s_dst[both_in_range].tolist()):
        pairs[tuple(sorted((a, b)))] += 1
    print("\nedge counts by split pair:")
    for k, c in sorted(pairs.items()):
        print(f"  {names[k[0]]:5s} -- {names[k[1]]:5s} : {c}")

    print(f"\nLEAKAGE {'FOUND' if n_cross > 0 else 'NOT FOUND'}")


if __name__ == "__main__":
    main()
