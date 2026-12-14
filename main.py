"""Exact minimum vertex cover for batches of small undirected graphs.

Reads the batch from the single file in /input and writes one integer per
graph to the matching file in /output (falls back to stdin/stdout locally).

Method: min vertex cover = n - (maximum independent set).  A leaf/isolated
kernel and connected-component splitting shrink each graph first; bipartite
components are solved exactly by Koenig's theorem (maximum matching);
the rest go to a bitmask branch-and-bound maximum-clique search on the
complement graph with a greedy colouring bound (BBMC style), seeded by a
minimum-degree greedy independent set.  Standard library only, deterministic.
"""
import os
import sys

sys.setrecursionlimit(10000)
BIT = [1 << i for i in range(64)]


def alpha_clique(n, adj):
    """Maximum independent set size, as a max clique of the complement."""
    full = (1 << n) - 1
    cadj = [full ^ adj[i] ^ BIT[i] for i in range(n)]
    # Greedy lower bound: repeatedly take a minimum-degree vertex.
    mask = full
    best = 0
    while mask:
        bv = -1
        bd = 99
        mm = mask
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm ^= lsb
            d = (adj[v] & mask).bit_count()
            if d < bd:
                bd = d
                bv = v
            if bd <= 1:
                break
        best += 1
        mask &= ~(adj[bv] | BIT[bv])
    best_box = [best]

    def expand(rsize, pmask):
        # Greedy colouring of the complement: colour classes are cliques of
        # the original graph, so the colour number bounds any independent
        # set inside pmask.  Vertices come out in nondecreasing colour.
        verts = []
        colors = []
        color = 0
        p = pmask
        while p:
            color += 1
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colors.append(color)
                p &= ~lsb
                avail &= ~lsb
                avail &= ~cadj[v]
        if rsize + color <= best_box[0]:
            return
        for i in range(len(verts) - 1, -1, -1):
            if rsize + colors[i] <= best_box[0]:
                return
            v = verts[i]
            newp = pmask & cadj[v]
            if newp:
                expand(rsize + 1, newp)
            elif rsize + 1 > best_box[0]:
                best_box[0] = rsize + 1
            pmask &= ~BIT[v]

    expand(0, full)
    return best_box[0]


def remap(adj, keep):
    pos = [-1] * len(adj)
    for i, v in enumerate(keep):
        pos[v] = i
    out = [0] * len(keep)
    for v in keep:
        mm = adj[v]
        nm = 0
        while mm:
            lsb = mm & -mm
            u = lsb.bit_length() - 1
            mm ^= lsb
            pu = pos[u]
            if pu >= 0:
                nm |= BIT[pu]
        out[pos[v]] = nm
    return out


def bipartite_vc(n, adj):
    """Maximum matching size if the graph is bipartite, else None.

    By Koenig's theorem that size is the minimum vertex cover.
    """
    visited = 0
    sides = []
    for s in range(n):
        if (visited >> s) & 1:
            continue
        if adj[s] == 0:
            visited |= BIT[s]
            continue
        side0 = BIT[s]
        side1 = 0
        frontier = BIT[s]
        comp = frontier
        lvl = 0
        while frontier:
            nxt = 0
            mm = frontier
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                mm ^= lsb
                if adj[v] & frontier:
                    return None
                nxt |= adj[v]
            nxt &= ~comp
            same_side = side0 if lvl else side1
            mm = nxt
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                mm ^= lsb
                if adj[v] & same_side:
                    return None
            if lvl:
                side0 |= nxt
            else:
                side1 |= nxt
            comp |= nxt
            frontier = nxt
            lvl ^= 1
        visited |= comp
        sides.append((side0, side1))
    left = []
    for a, b in sides:
        src = a if a.bit_count() <= b.bit_count() else b
        mm = src
        while mm:
            lsb = mm & -mm
            left.append(lsb.bit_length() - 1)
            mm ^= lsb
    adjl = {}
    for u in left:
        lst = []
        mm = adj[u]
        while mm:
            lsb = mm & -mm
            lst.append(lsb.bit_length() - 1)
            mm ^= lsb
        adjl[u] = lst
    left.sort(key=lambda u: len(adjl[u]))
    match_to = [-1] * n

    def try_k(u, seen):
        for v in adjl[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_to[v] < 0 or try_k(match_to[v], seen):
                match_to[v] = u
                return True
        return False

    return sum(1 for u in left if try_k(u, [False] * n))


def solve_graph(n, adj):
    # Kernel: a vertex of degree <= 1 belongs to some maximum independent
    # set; take it and delete it together with its neighbour (if any).
    mask = (1 << n) - 1
    alpha = 0
    while True:
        changed = False
        mm = mask
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm ^= lsb
            if not (mask & lsb):
                continue
            nb = adj[v] & mask
            if nb.bit_count() <= 1:
                alpha += 1
                mask &= ~(nb | lsb)
                changed = True
        if not changed:
            break
    if not mask:
        return n - alpha
    keep = [i for i in range(n) if (mask >> i) & 1]
    sub = adj if len(keep) == n else remap(adj, keep)
    m = len(keep)
    # Solve each connected component apart.
    unseen = (1 << m) - 1
    while unseen:
        lsb = unseen & -unseen
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            mm = frontier
            while mm:
                b = mm & -mm
                v = b.bit_length() - 1
                mm ^= b
                nxt |= sub[v]
            nxt &= ~comp
            comp |= nxt
            frontier = nxt
        unseen &= ~comp
        if comp == (1 << m) - 1:
            cadj_list = sub
            cn = m
        else:
            verts = [i for i in range(m) if (comp >> i) & 1]
            cadj_list = remap(sub, verts)
            cn = len(verts)
        degs = [a.bit_count() for a in cadj_list]
        deg_sum = sum(degs)
        if deg_sum <= 840:
            r = bipartite_vc(cn, cadj_list)
            if r is not None:
                alpha += cn - r
                continue
        # Low-degree vertices first sharpens the colouring bound on
        # irregular graphs; regular graphs keep their given order.
        if cn > 10 and deg_sum <= 640 and min(degs) < max(degs):
            order = sorted(range(cn), key=lambda v: degs[v])
            cadj_list = remap(cadj_list, order)
        alpha += alpha_clique(cn, cadj_list)
    return n - alpha


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if u != v:
                adj[u] |= BIT[v]
                adj[v] |= BIT[u]
        out.append(str(solve_graph(n, adj)))
    return "\n".join(out) + "\n"


def main():
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    names = [x for x in names if x.endswith(".in")] or names
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        result = solve(data)
        os.makedirs("/output", exist_ok=True)
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        with open("/output/" + out_name, "w") as f:
            f.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
