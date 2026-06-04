import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
import pygame
import numpy as np
import sys
import math
import heapq

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CELL_SIZES     = [1, 2, 4, 8]
DEFAULT_CS     = 4
HUD_H          = 24
SIDEBAR_W      = 162
PAD            = 5
SPAWN_INTERVAL = 8
SPAWN_RADIUS   = 3
N_LEVELS       = 5          # L1 lightest … L5 darkest; L3 shown as default

EMPTY = 0
WALL  = 1
FIRST_ACTIVE = 2

EMPTY_COLOR = (28,  28,  40 )
WALL_COLOR  = (130, 118, 102)

# Fractional speeds: value = steps-per-frame (< 1 means skip frames)
SPEEDS       = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16]
SPEED_LABELS = ["1/8x", "1/4x", "1/2x", "1x", "2x", "4x", "8x", "16x"]
DEFAULT_SPEED_IDX = 3   # 1x

def cell_val(t, l=0):
    return FIRST_ACTIVE + t * N_LEVELS + l


# ---------------------------------------------------------------------------
# Mode definitions
# ---------------------------------------------------------------------------

def _levels(base):
    """L1 brightest → L5 = base (normal non-shader color). Equal steps."""
    MAX = 0.60   # how much lighter L1 is vs L5 (reduce to tighten the range)
    return [[min(255, int(c + (255-c)*t)) for c in base]
            for t in [MAX - i*(MAX/4) for i in range(5)]]

def _mode(name, short, type_names, type_symbols, type_colors, colors_data, pred_dict):
    n     = len(type_names)
    full  = np.array([[18,18,26],[140,128,112]] + colors_data, dtype=np.uint8)
    beats = {j: [i for i in range(n) if j in pred_dict[i]] for j in range(n)}
    return dict(name=name, short=short, n_types=n,
                type_names=type_names, type_symbols=type_symbols,
                type_colors=type_colors,
                colors=full, pred_types=pred_dict, beats=beats)

MODES = [
    _mode("Rock Paper Scissors", "RPS",
          ["Rock", "Paper", "Scissors"],
          ["\U0001faa8", "\U0001f4c4", "✂"],
          [(55,115,185), (225,185,20), (205,55,65)],
          (_levels([55,115,185]) + _levels([225,185,20]) + _levels([205,55,65])),
          {0:[1], 1:[2], 2:[0]}),

    # Ke + exhaustion cycles: i beats (i+2)%5 and (i+4)%5
    _mode("Wu Xing 五行", "Wu Xing",
          ["Wood","Fire","Earth","Metal","Water"],
          ["木","火","土","金","水"],
          [(45,160,55),(225,95,15),(160,120,55),(148,152,163),(15,145,175)],
          (_levels([45,160,55]) + _levels([225,95,15]) + _levels([160,120,55]) +
           _levels([148,152,163]) + _levels([15,145,175])),
          {j:[(j+1)%5,(j+3)%5] for j in range(5)}),

    # Paley tournament (2-paradox): i beats j iff (j-i)%7 ∈ {1,2,4}
    _mode("Classical Planets", "Planets",
          ["Sun","Moon","Mars","Mercury","Jupiter","Venus","Saturn"],
          ["☉︎","☽︎","♂︎","☿︎","♃︎","♀︎","♄︎"],
          [(235,140,5),(170,170,190),(190,60,20),(100,130,155),
           (142,52,190),(32,155,115),(65,58,128)],
          (_levels([235,140,5]) + _levels([170,170,190]) + _levels([190,60,20]) +
           _levels([100,130,155]) + _levels([142,52,190]) +
           _levels([32,155,115]) + _levels([65,58,128])),
          {i:[(i-1)%7,(i-2)%7,(i-4)%7] for i in range(7)}),
]

MUTATION_RATES  = [0, 0.0002, 0.001, 0.005, 0.02]
MUTATION_LABELS = ["off", "0.02%", "0.1%", "0.5%", "2%"]

# ---------------------------------------------------------------------------
# Mode transition maps  {old_type: [new_type, ...]}  (random pick when >1)
#
# RPS types:     0=Rock   1=Paper   2=Scissors
# Wu Xing types: 0=Wood   1=Fire    2=Earth    3=Metal   4=Water
# Planets types: 0=Sun    1=Moon    2=Mars     3=Mercury 4=Jupiter 5=Venus 6=Saturn
#
# Canonical Chinese planet names encode the Wu↔Planet mapping directly:
#   木星=Jupiter  火星=Mars  土星=Saturn  金星=Venus  水星=Mercury
# Sun/Moon are luminaries with no Wu Xing equivalent → scatter randomly
# Fire/Water have no clean RPS counterpart → scatter randomly
# ---------------------------------------------------------------------------
MODE_MAPS = {
    # RPS → Wu Xing
    (0, 1): {
        0: [2],        # Rock    → Earth         (solid, immovable)
        1: [0, 4],     # Paper   → Wood or Water (spreading/flowing)
        2: [3, 1],     # Scissors→ Metal or Fire (sharp/destructive)
    },
    # Wu Xing → RPS
    (1, 0): {
        0: [1],        # Wood  → Paper    (spreading, growing)
        1: [0, 1, 2],  # Fire  → any     (transformative — no clean RPS home)
        2: [0],        # Earth → Rock    (solid, stable)
        3: [2],        # Metal → Scissors(sharp, cutting)
        4: [0, 1, 2],  # Water → any     (adaptive — no clean RPS home)
    },
    # RPS → Planets
    (0, 2): {
        0: [6, 0],     # Rock    → Saturn or Sun    (immovable authority/limitation)
        1: [4, 5, 1],  # Paper   → Jupiter, Venus, or Moon  (spreading/encompassing)
        2: [2, 3],     # Scissors→ Mars or Mercury  (force/precision)
    },
    # Planets → RPS
    (2, 0): {
        0: [0],        # Sun     → Rock    (immovable authority, solid identity)
        1: [1],        # Moon    → Paper   (imagination spreads, emotion flows)
        2: [2],        # Mars    → Scissors(action, conflict, force)
        3: [2],        # Mercury → Scissors(cunning precision, analytical cutting)
        4: [1],        # Jupiter → Paper   (wisdom and growth spread/encompass)
        5: [1],        # Venus   → Paper   (love spreads, beauty covers)
        6: [0],        # Saturn  → Rock    (limitation, solidity, reality)
    },
    # Wu Xing → Planets  (Chinese planet names ARE the elements; Sun/Moon absorb overflow)
    (1, 2): {
        0: [4],        # Wood  → Jupiter (木星)
        1: [2],        # Fire  → Mars    (火星)
        2: [6],        # Earth → Saturn  (土星)
        3: [5],        # Metal → Venus   (金星)
        4: [3],        # Water → Mercury (水星)
    },
    # Planets → Wu Xing  (Sun/Moon via yang/yin; rest via Chinese element names)
    (2, 1): {
        0: [1],        # Sun     → Fire  (Yang, warmth, vitality)
        1: [4],        # Moon    → Water (Yin, reflection, depths)
        2: [1],        # Mars    → Fire  (火星)
        3: [4],        # Mercury → Water (水星)
        4: [0],        # Jupiter → Wood  (木星)
        5: [3],        # Venus   → Metal (金星)
        6: [2],        # Saturn  → Earth     (土星)
    },
}


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def remap_grid(grid, old_idx, new_idx):
    """Transition the grid between modes using the thematic mapping."""
    key = (old_idx, new_idx)
    if key not in MODE_MAPS:
        return make_grid(grid.shape[0], grid.shape[1], MODES[new_idx]['n_types'])
    type_map = MODE_MAPS[key]
    new_grid  = grid.copy()
    active    = grid >= FIRST_ACTIVE
    raw       = grid.astype(np.int32) - FIRST_ACTIVE
    types_arr = np.where(active, raw // N_LEVELS, -1)
    for old_t, new_ts in type_map.items():
        mask = types_arr == old_t
        if not mask.any():
            continue
        n_ts = len(new_ts)
        if n_ts == 1:
            new_grid[mask] = cell_val(new_ts[0], 0)
        else:
            choices  = np.array(new_ts)[np.random.randint(0, n_ts, int(mask.sum()))]
            new_grid[mask] = (FIRST_ACTIVE + choices * N_LEVELS).astype(np.uint8)
    # Empty and Wall (types -1) are untouched by the loop above
    return new_grid

def make_grid(H, W, n_types):
    t = np.random.randint(0, n_types, (H, W))
    return (FIRST_ACTIVE + t * N_LEVELS).astype(np.uint8)

def make_empty_grid(H, W):
    return np.full((H, W), EMPTY, dtype=np.uint8)

def resize_array(arr, new_H, new_W, fill=0):
    old_H, old_W = arr.shape
    if new_H == old_H and new_W == old_W:
        return arr
    new = np.full((new_H, new_W), fill, dtype=arr.dtype)
    ch, cw = min(old_H, new_H), min(old_W, new_W)
    new[:ch, :cw] = arr[:ch, :cw]
    return new

def collapse_levels(grid, n_types):
    active = grid >= FIRST_ACTIVE
    raw    = grid.astype(np.int32) - FIRST_ACTIVE
    types  = np.where(active, raw // N_LEVELS, -1)
    out    = grid.copy()
    for t in range(n_types):
        m = types == t
        if m.any():
            out[m] = cell_val(t, 0)
    return out


# ---------------------------------------------------------------------------
# Graph board  (Galaxy / Atlas)
# ---------------------------------------------------------------------------

def _prim_mst(N, dists):
    """Minimum spanning tree via Prim's; returns list of (i, j) edges."""
    in_tree = np.zeros(N, dtype=bool)
    in_tree[0] = True
    edges, heap = [], [(float(dists[0, j]), 0, j) for j in range(1, N)]
    heapq.heapify(heap)
    while heap and len(edges) < N - 1:
        d, u, v = heapq.heappop(heap)
        if in_tree[v]:
            continue
        in_tree[v] = True
        edges.append((u, v))
        for w in range(N):
            if not in_tree[w]:
                heapq.heappush(heap, (float(dists[v, w]), v, w))
    return edges


def generate_galaxy(N, W, H, extra_frac=0.35, max_dist_frac=0.26):
    """Stars distributed in an ellipse. MST guarantees connectivity; extra edges add loops."""
    cx, cy     = W / 2, H / 2
    A, B       = W * 0.44, H * 0.44   # ellipse semi-axes
    n_clusters = max(3, N // 28)

    # Cluster centres — within the inner 65% of the ellipse
    centres = []
    while len(centres) < n_clusters:
        rx = np.random.randn() * A * 0.30
        ry = np.random.randn() * B * 0.30
        if (rx / A) ** 2 + (ry / B) ** 2 <= 0.65 ** 2:
            centres.append([cx + rx, cy + ry])
    centres = np.array(centres[:n_clusters])

    # Stars — rejection-sample within the ellipse
    pos_list = []
    while len(pos_list) < N:
        cid = np.random.randint(n_clusters)
        x   = centres[cid, 0] + np.random.randn() * A * 0.18
        y   = centres[cid, 1] + np.random.randn() * B * 0.18
        if ((x - cx) / A) ** 2 + ((y - cy) / B) ** 2 <= 1.0:
            pos_list.append([x, y])
    pos = np.clip(np.array(pos_list[:N]), [10, 10], [W - 10, H - 10])

    diff  = pos[:, np.newaxis] - pos[np.newaxis, :]
    dists = np.sqrt((diff ** 2).sum(axis=2))
    np.fill_diagonal(dists, np.inf)

    mst      = _prim_mst(N, dists)
    edge_set = {(min(i, j), max(i, j)) for i, j in mst}

    max_d  = max_dist_frac * max(W, H)
    n_extra = int(len(mst) * extra_frac)
    cands  = sorted(
        (float(dists[i, j]), i, j)
        for i in range(N) for j in range(i + 1, N)
        if dists[i, j] < max_d and (i, j) not in edge_set
    )
    for _, i, j in cands[:n_extra]:
        edge_set.add((i, j))

    edges = np.array(sorted(edge_set), dtype=np.int32) if edge_set else np.zeros((0, 2), dtype=np.int32)
    adj   = [[] for _ in range(N)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)

    return {
        'board_type': 'galaxy',
        'N':          N,
        'node_pos':   pos,
        'node_types': np.full(N, -1, dtype=np.int8),
        'adj':        [np.array(a, dtype=np.int32) for a in adj],
        'edges':      edges,
    }


def _mirror_pts(pts, W, H):
    """Reflect points across all 4 borders to bound Voronoi cells."""
    return np.vstack([
        pts,
        np.column_stack([-pts[:, 0],          pts[:, 1]]),
        np.column_stack([2*W - pts[:, 0],      pts[:, 1]]),
        np.column_stack([pts[:, 0],           -pts[:, 1]]),
        np.column_stack([pts[:, 0],    2*H - pts[:, 1]]),
    ])


def generate_voronoi(N, W, H, relax=5):
    """Lloyd-relaxed Voronoi atlas. Returns None if scipy is unavailable."""
    try:
        from scipy.spatial import Voronoi
    except ImportError:
        return None

    # Seed points within an ellipse
    ex, ey = W / 2, H / 2
    A,  B  = W * 0.46, H * 0.46
    pts_list = []
    while len(pts_list) < N:
        x = np.random.uniform(ex - A, ex + A)
        y = np.random.uniform(ey - B, ey + B)
        if ((x - ex) / A) ** 2 + ((y - ey) / B) ** 2 <= 1.0:
            pts_list.append([x, y])
    pts = np.array(pts_list[:N], dtype=np.float64)

    for _ in range(relax):
        vor     = Voronoi(_mirror_pts(pts, W, H))
        new_pts = pts.copy()
        for i in range(N):
            reg = vor.regions[vor.point_region[i]]
            if -1 in reg or not reg:
                continue
            vcx, vcy = vor.vertices[reg].mean(axis=0)
            # Keep centroid inside the ellipse
            if ((vcx - ex) / A) ** 2 + ((vcy - ey) / B) ** 2 <= 1.0:
                new_pts[i] = [vcx, vcy]
        pts = new_pts

    vor   = Voronoi(_mirror_pts(pts, W, H))
    polys = []
    for i in range(N):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or not reg:
            polys.append([np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)])
        else:
            verts = np.clip(vor.vertices[reg], [0, 0], [W, H])
            polys.append([verts.astype(np.float32)])

    adj = [[] for _ in range(N)]
    for rp in vor.ridge_points:
        a, b = int(rp[0]), int(rp[1])
        if a < N and b < N and b not in adj[a]:
            adj[a].append(b)
            adj[b].append(a)

    return {
        'board_type': 'atlas',
        'N':          N,
        'node_pos':   pts,
        'node_types': np.full(N, -1, dtype=np.int8),
        'adj':        [np.array(a, dtype=np.int32) for a in adj],
        'polys':      polys,
    }


def randomize_graph(graph, n_types):
    graph['node_types'][:] = np.random.randint(0, n_types, graph['N']).astype(np.int8)


def remap_graph(graph, old_idx, new_idx):
    key = (old_idx, new_idx)
    if key not in MODE_MAPS:
        randomize_graph(graph, MODES[new_idx]['n_types'])
        return
    old_t  = graph['node_types']
    new_t  = old_t.copy()
    for ot, nts in MODE_MAPS[key].items():
        mask = old_t == ot
        if not mask.any():
            continue
        if len(nts) == 1:
            new_t[mask] = nts[0]
        else:
            new_t[mask] = np.array(nts, dtype=np.int8)[
                np.random.randint(0, len(nts), int(mask.sum()))]
    graph['node_types'] = new_t


def step_graph(node_types, adj, threshold, mode):
    """One CA step on a graph.  Threshold is relative (threshold/8 of neighbours)."""
    n          = mode['n_types']
    pred_types = mode['pred_types']
    N          = len(node_types)
    new_types  = node_types.copy()
    degrees    = np.maximum(np.array([len(a) for a in adj], dtype=np.float32), 1.0)
    tf         = threshold / 8.0

    nbr_counts = np.zeros((N, n), dtype=np.int32)
    for i in range(N):
        nbrs = adj[i]
        if not len(nbrs):
            continue
        nt = node_types[nbrs]
        for t in range(n):
            nbr_counts[i, t] = int(np.sum(nt == t))

    for prey_t, preds in pred_types.items():
        prey_mask = node_types == prey_t
        if not prey_mask.any():
            continue
        bc = np.zeros(N, dtype=np.int32)
        bp = np.full(N, -1, dtype=np.int32)
        for pred_t in preds:
            cnt    = nbr_counts[:, pred_t]
            better = cnt > bc
            bc[better] = cnt[better]
            bp[better] = pred_t
        conv = prey_mask & ((bc / degrees) >= tf)
        if conv.any():
            new_types[conv] = bp[conv].astype(np.int8)

    empty = node_types < 0
    if empty.any():
        bc = np.zeros(N, dtype=np.int32)
        bt = np.full(N, -1, dtype=np.int32)
        for t in range(n):
            cnt    = nbr_counts[:, t]
            better = cnt > bc
            bc[better] = cnt[better]
            bt[better] = t
        col = empty & ((bc / degrees) >= tf)
        if col.any():
            new_types[col] = bt[col].astype(np.int8)

    return new_types


def paint_graph(graph, mx, my, brush_type, n_types, cam, gW, gH):
    """Convert the nearest node within snap distance (50 screen px) to the chosen type."""
    pos      = graph['node_pos']
    wx, wy   = s2w(mx, my, cam, gW, gH)
    d2       = (pos[:, 0] - wx) ** 2 + (pos[:, 1] - wy) ** 2
    near     = int(np.argmin(d2))
    snap_w2  = (50 / cam['zoom']) ** 2   # 50 screen-px in world units
    if d2[near] <= snap_w2:
        graph['node_types'][near] = brush_type if brush_type < n_types else -1


# ---------------------------------------------------------------------------
# World atlas  (real-country GeoJSON)
# ---------------------------------------------------------------------------

_WORLD_GEOJSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'ne_110m_countries.geojson')
_WORLD_URL = ('https://raw.githubusercontent.com/nvkelso/natural-earth-vector'
              '/master/geojson/ne_110m_admin_0_countries.geojson')


def world_data_available():
    return os.path.exists(_WORLD_GEOJSON)


def _fetch_world_data(status_cb=None):
    """Download Natural Earth 110m GeoJSON. Returns True on success."""
    try:
        import urllib.request
        if status_cb:
            status_cb("Downloading world map…")
        urllib.request.urlretrieve(_WORLD_URL, _WORLD_GEOJSON)
        return True
    except Exception as e:
        print(f"World data download failed: {e}")
        return False


def load_world_atlas(W, H):
    """Parse country GeoJSON → atlas graph dict.  Returns None on failure."""
    import json
    try:
        with open(_WORLD_GEOJSON, encoding='utf-8') as f:
            geo = json.load(f)
    except Exception:
        return None

    LON_MIN, LON_MAX = -180.0, 180.0
    LAT_MAX, LAT_MIN =   83.0, -60.0   # crop: exclude poles / Antarctica

    def proj(lon, lat):
        x = (lon - LON_MIN) / (LON_MAX - LON_MIN) * W
        y = (LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * H
        return float(x), float(y)

    def ring_pts(ring):
        coords = np.array(ring, dtype=np.float64)[:, :2]
        lons   = coords[:, 0]
        # Fix antimeridian-crossing polygons by wrapping negative lons to >180
        if lons.max() - lons.min() > 180:
            lons = np.where(lons < 0, lons + 360, lons)
        pts = np.array([proj(ln, coords[k, 1]) for k, ln in enumerate(lons)],
                       dtype=np.float32)
        return pts

    from collections import defaultdict
    vtx_map  = defaultdict(list)
    countries = []
    skip      = {'Antarctica'}

    for feat in geo.get('features', []):
        name = feat.get('properties', {}).get('NAME', '?')
        if name in skip:
            continue
        geom = feat.get('geometry')
        if not geom:
            continue
        gtype = geom['type']
        if gtype == 'Polygon':
            coord_rings = [geom['coordinates'][0]]
        elif gtype == 'MultiPolygon':
            coord_rings = [p[0] for p in geom['coordinates']]
        else:
            continue

        idx        = len(countries)
        proj_rings = [ring_pts(r) for r in coord_rings]
        largest    = max(proj_rings, key=lambda r: r.shape[0])
        centroid   = largest.mean(axis=0)

        countries.append({'name': name, 'polys': proj_rings, 'centroid': centroid})

        seen = set()
        for ring in coord_rings:
            for lon, lat in ring:
                key = (round(float(lon), 1), round(float(lat), 1))
                if key not in seen:
                    seen.add(key)
                    vtx_map[key].append(idx)

    N   = len(countries)
    adj = [set() for _ in range(N)]
    for sharing in vtx_map.values():
        uniq = list(dict.fromkeys(sharing))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                a, b = uniq[i], uniq[j]
                adj[a].add(b)
                adj[b].add(a)

    return {
        'board_type': 'world',
        'N':          N,
        'node_pos':   np.array([c['centroid'] for c in countries]),
        'node_types': np.full(N, -1, dtype=np.int8),
        'adj':        [np.array(sorted(a), dtype=np.int32) for a in adj],
        'polys':      [c['polys'] for c in countries],   # list of list of arrays
        'names':      [c['name'] for c in countries],
    }


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def step(grid, threshold, mode, level_mode, colonize_empty=True):
    H, W       = grid.shape
    n          = mode['n_types']
    pred_types = mode['pred_types']
    new_grid   = grid.copy()
    active = grid >= FIRST_ACTIVE
    raw    = grid.astype(np.int32) - FIRST_ACTIVE
    types  = np.where(active, raw // N_LEVELS, -1).astype(np.int8)
    levels = np.where(active, raw %  N_LEVELS,  0)

    # --- Precompute neighbour counts with minimal allocations ---
    # Pad types (int8) once; 8 direction slices are zero-copy views.
    # Accumulate counts in-place using a single reusable bool buffer (_eq),
    # eliminating the ~7×8=56 intermediate int32 arrays from chained addition.
    pt = np.pad(types, 1, mode='wrap')
    nbr_slices = (pt[:-2,:-2], pt[:-2,1:-1], pt[:-2,2:],
                  pt[1:-1,:-2],               pt[1:-1,2:],
                  pt[2:,:-2],  pt[2:,1:-1],   pt[2:,2:])
    nbr_counts = np.zeros((n, H, W), dtype=np.int32)
    _eq = np.empty((H, W), dtype=bool)          # reusable scratch bool buffer
    for t in range(n):
        nc = nbr_counts[t]
        for s in nbr_slices:
            np.equal(s, t, out=_eq)
            nc += _eq

    # Preallocated scratch arrays for best-count / best-pred tracking.
    # Using fill() + np.copyto avoids np.where (which allocates new arrays).
    converting = np.zeros((H, W), dtype=bool)
    _bc = np.empty((H, W), dtype=np.int32)      # best neighbour count
    _bp = np.empty((H, W), dtype=np.int32)      # best predator type

    for prey_t, preds in pred_types.items():
        prey_mask = types == prey_t
        if not prey_mask.any():
            continue
        _bc.fill(0); _bp.fill(-1)
        for pred_t in preds:
            np.greater(nbr_counts[pred_t], _bc, out=_eq)
            np.copyto(_bc, nbr_counts[pred_t], where=_eq)
            _bp[_eq] = pred_t
        convert = prey_mask & (_bc >= threshold)
        if convert.any():
            converting |= convert
            # Vectorised: one assignment instead of a per-pred_t loop.
            new_grid[convert] = (FIRST_ACTIVE + _bp[convert] * N_LEVELS).astype(np.uint8)

    if colonize_empty:
        empty_mask = grid == EMPTY
        if empty_mask.any():
            _bc.fill(0); _bp.fill(-1)
            for t in range(n):
                np.greater(nbr_counts[t], _bc, out=_eq)
                np.copyto(_bc, nbr_counts[t], where=_eq)
                _bp[_eq] = t
            colonize = empty_mask & (_bc >= threshold)
            if colonize.any():
                new_grid[colonize] = (FIRST_ACTIVE + _bp[colonize] * N_LEVELS).astype(np.uint8)

    if level_mode:
        # For each active cell, look up the nbr count of its own type once.
        # Then a single vectorised check replaces the n × (N_LEVELS-1) double-loop.
        # Level-up = adding 1 to the grid value (safe: values are far below uint8 max).
        same_count = np.zeros((H, W), dtype=np.int32)
        for t in range(n):
            np.equal(types, t, out=_eq)
            np.copyto(same_count, nbr_counts[t], where=_eq)
        can_up = active & (levels < N_LEVELS - 1) & ~converting & (same_count >= threshold)
        if can_up.any():
            new_grid[can_up] += 1

    return new_grid

def apply_gravity(grid):
    for y in range(grid.shape[0] - 2, -1, -1):
        fall = (grid[y] >= FIRST_ACTIVE) & (grid[y+1] == EMPTY)
        if not fall.any():
            continue
        grid[y+1, fall] = grid[y, fall]
        grid[y, fall]   = EMPTY
    return grid

def apply_spawners(grid, spawners, n_types):
    if not (spawners > 0).any():
        return grid
    H, W = grid.shape
    out  = grid.copy()
    ys_r = np.arange(-SPAWN_RADIUS, SPAWN_RADIUS + 1)
    xs_r = np.arange(-SPAWN_RADIUS, SPAWN_RADIUS + 1)
    dy, dx = np.meshgrid(ys_r, xs_r, indexing='ij')
    ic       = dy*dy + dx*dx <= SPAWN_RADIUS*SPAWN_RADIUS
    cdy, cdx = dy[ic], dx[ic]
    for t in range(n_types):
        for y, x in np.argwhere(spawners == t + 1):
            rows = (y + cdy) % H
            cols = (x + cdx) % W
            ok   = out[rows, cols] != WALL
            out[rows[ok], cols[ok]] = cell_val(t, 0)
    return out

def mutate(grid, rate, n_types):
    if rate == 0:
        return grid
    flip = (grid >= FIRST_ACTIVE) & (np.random.random(grid.shape) < rate)
    if not flip.any():
        return grid
    out   = grid.copy()
    new_t = np.random.randint(0, n_types, grid.shape)
    out[flip] = (FIRST_ACTIVE + new_t[flip] * N_LEVELS).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Brush / painting
# ---------------------------------------------------------------------------

def brush_cell(brush_type, brush_level, n_types):
    if brush_type == n_types:     return EMPTY
    if brush_type == n_types + 1: return WALL
    return cell_val(brush_type, brush_level)

def _circle_offsets(radius):
    ys = np.arange(-radius, radius + 1)
    xs = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(ys, xs, indexing='ij')
    m = dy*dy + dx*dx <= radius*radius
    return dy[m], dx[m]

def paint(grid, mx, my, brush_type, brush_level, radius, n_types, cam, gW, gH, spawners=None):
    H, W = grid.shape
    wx, wy = s2w(mx, my, cam, gW, gH)
    gx, gy = int(wx), int(wy)
    dy, dx = _circle_offsets(radius)
    rows = (gy + dy) % H
    cols = (gx + dx) % W
    grid[rows, cols] = brush_cell(brush_type, brush_level, n_types)
    if spawners is not None and brush_type >= n_types:
        spawners[rows, cols] = 0

def paint_spawner(spawners, grid, mx, my, faction, radius, cam, gW, gH):
    H, W = grid.shape
    wx, wy = s2w(mx, my, cam, gW, gH)
    gx, gy = int(wx), int(wy)
    dy, dx = _circle_offsets(radius)
    rows = (gy + dy) % H
    cols = (gx + dx) % W
    val  = 0 if faction is None else faction + 1
    spawners[rows, cols] = val
    if faction is not None:
        grid[rows, cols] = cell_val(faction, 0)


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def render_sym_label(sym_font, text_font, symbol, text, color=(230,230,230)):
    """Render symbol with sym_font and text with text_font side-by-side."""
    ss = sym_font.render(symbol, True, color)
    ts = text_font.render(" " + text, True, color)
    w  = ss.get_width() + ts.get_width()
    h  = max(ss.get_height(), ts.get_height())
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    surf.blit(ss, (0,               (h - ss.get_height()) // 2))
    surf.blit(ts, (ss.get_width(),  (h - ts.get_height()) // 2))
    return surf

def render_mixed(parts, color=(230,230,230)):
    """Render list of (font, text) tuples side-by-side into one surface."""
    surfs = [f.render(t, True, color) for f, t in parts if t]
    if not surfs:
        return pygame.Surface((1, 1), pygame.SRCALPHA)
    w = sum(s.get_width() for s in surfs)
    h = max(s.get_height() for s in surfs)
    out = pygame.Surface((w, h), pygame.SRCALPHA)
    x = 0
    for s in surfs:
        out.blit(s, (x, (h - s.get_height()) // 2))
        x += s.get_width()
    return out

def fit_text(font, text, max_w):
    """Truncate text with … so it fits within max_w pixels."""
    if font.size(text)[0] <= max_w:
        return text
    while len(text) > 1 and font.size(text + "…")[0] > max_w:
        text = text[:-1]
    return text + "…"

# ---------------------------------------------------------------------------
# Camera utilities  (world ↔ screen)
# ---------------------------------------------------------------------------

def w2s(wx, wy, cam, gW, gH):
    """World → screen coordinates.  Play area runs from SIDEBAR_W to SIDEBAR_W+gW."""
    sx = SIDEBAR_W + gW / 2 + (wx - cam['px']) * cam['zoom']
    sy = gH / 2 + (wy - cam['py']) * cam['zoom']
    return sx, sy

def s2w(sx, sy, cam, gW, gH):
    """Screen → world coordinates."""
    wx = (sx - SIDEBAR_W - gW / 2) / cam['zoom'] + cam['px']
    wy = (sy - gH / 2) / cam['zoom'] + cam['py']
    return wx, wy

def zoom_toward(cam, factor, mx, my, gW, gH, z_min=0.1, z_max=32.0):
    """Zoom around the point currently under the mouse cursor."""
    wx0, wy0 = s2w(mx, my, cam, gW, gH)
    cam['zoom'] = max(z_min, min(z_max, cam['zoom'] * factor))
    wx1, wy1 = s2w(mx, my, cam, gW, gH)
    cam['px'] -= wx1 - wx0
    cam['py'] -= wy1 - wy0


def draw_arrow(screen, color, p1, p2, width=2, head=9):
    """Line from p1 to p2 with a smooth filled arrowhead at p2."""
    pygame.draw.line(screen, color, p1, p2, width)
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return
    ux, uy = dx/length, dy/length   # unit vector along line
    px, py = -uy, ux                # perpendicular
    tip    = p2
    base1  = (int(p2[0] - ux*head + px*head*0.42),
              int(p2[1] - uy*head + py*head*0.42))
    base2  = (int(p2[0] - ux*head - px*head*0.42),
              int(p2[1] - uy*head - py*head*0.42))
    pygame.draw.polygon(screen, color, [tip, base1, base2])


# ---------------------------------------------------------------------------
# Sidebar  (scrollable; controls-first so positions stay consistent)
# ---------------------------------------------------------------------------

def draw_sidebar(screen, small_font, sym_fonts, title_font, state, mode):
    sw, sh = SIDEBAR_W, screen.get_height()
    scroll = state['sidebar_scroll']

    screen.set_clip(pygame.Rect(0, 0, sw, sh))
    pygame.draw.rect(screen, (22, 22, 34), (0, 0, sw, sh))
    pygame.draw.line(screen, (55, 55, 75), (sw-1, 0), (sw-1, sh))

    hits = []
    y    = [PAD - scroll]

    def visible():
        return -30 < y[0] < sh + 10

    def gap(n=5): y[0] += n

    def section(label):
        if visible():
            lbl = small_font.render(label, True, (110,110,140))
            screen.blit(lbl, (PAD, y[0]))
            y[0] += lbl.get_height() + 1
            pygame.draw.line(screen, (50,50,68), (PAD,y[0]), (sw-PAD,y[0]))
        else:
            y[0] += small_font.get_height() + 1
        y[0] += 4

    max_btn_w = sw - PAD*2

    def btn(label, action, bg, active=False, h=21, font=None, label_surf=None,
            left_align=False):
        f    = font or small_font
        rect = pygame.Rect(PAD, y[0], max_btn_w, h)
        if visible():
            col = tuple(min(255,c+45) for c in bg) if active else bg
            pygame.draw.rect(screen, col, rect, border_radius=4)
            if active:
                pygame.draw.rect(screen, (255,255,255), rect, 2, border_radius=4)
            if label_surf is not None:
                lbl = label_surf
                if lbl.get_width() > max_btn_w - 6:
                    lbl = pygame.transform.smoothscale(
                        lbl, (max_btn_w - 6, lbl.get_height()))
            else:
                txt = fit_text(f, label, max_btn_w - 6)
                lbl = f.render(txt, True, (230,230,230))
            if left_align:
                screen.blit(lbl, (rect.left + 5, rect.centery - lbl.get_height()//2))
            else:
                screen.blit(lbl, lbl.get_rect(center=rect.center))
        hits.append((rect, action))
        y[0] += h + 3

    def row_btns(items, h=19, left_align=False):
        ni = len(items)
        bw = (sw - PAD*2 - (ni-1)*2) // ni
        for i, (label, action, bg, active) in enumerate(items):
            rect = pygame.Rect(PAD + i*(bw+2), y[0], bw, h)
            if visible():
                col = tuple(min(255,c+45) for c in bg) if active else bg
                pygame.draw.rect(screen, col, rect, border_radius=4)
                if active:
                    pygame.draw.rect(screen, (255,255,255), rect, 2, border_radius=4)
                if isinstance(label, tuple):
                    sym, text, sf = label
                    lbl = render_sym_label(sf, small_font, sym,
                                           fit_text(small_font, text, bw - sf.size(sym)[0] - 10))
                else:
                    lbl = small_font.render(fit_text(small_font, label, bw-4), True, (230,230,230))
                if lbl.get_width() > bw - 4:
                    lbl = pygame.transform.smoothscale(lbl, (bw-4, lbl.get_height()))
                if left_align:
                    screen.blit(lbl, (rect.left + 5, rect.centery - lbl.get_height()//2))
                else:
                    screen.blit(lbl, lbl.get_rect(center=rect.center))
            hits.append((rect, action))
        y[0] += h + 3

    def inc_dec(label, val_str, dec_act, inc_act, h=19):
        bw    = 20
        lbl_w = small_font.size(label)[0] + 4
        mid   = sw - PAD*2 - bw*2 - 4 - lbl_w
        x0    = PAD
        if visible():
            lbl = small_font.render(label, True, (150,150,175))
            screen.blit(lbl, (x0, y[0] + (h - lbl.get_height())//2))
        x0 += lbl_w
        for r, c, t, act in [
            (pygame.Rect(x0,        y[0], bw,  h), (55,55,75), "-",     dec_act),
            (pygame.Rect(x0+bw+2,   y[0], mid, h), (35,35,50), val_str, None),
            (pygame.Rect(x0+bw+mid+4,y[0],bw,  h), (55,55,75), "+",     inc_act),
        ]:
            if visible():
                pygame.draw.rect(screen, c, r, border_radius=4)
                lbl2 = small_font.render(fit_text(small_font, t, r.width-2), True, (230,230,230))
                screen.blit(lbl2, lbl2.get_rect(center=r.center))
            if act:
                hits.append((r, act))
        y[0] += h + 3

    n            = mode['n_types']
    names        = mode['type_names']
    symbols      = mode['type_symbols']
    tcolors      = mode['type_colors']
    spawner_mode = state['spawner_mode']
    draw_on      = state['draw_mode']
    sym_font     = sym_fonts[state['mode_idx']]  # per-mode symbol font
    is_graph     = state.get('board_type', 'grid') != 'grid'

    # ── Title ────────────────────────────────────────────────────────────────
    if visible():
        lbl = title_font.render("ROSHAMBO", True, (160,160,200))
        screen.blit(lbl, lbl.get_rect(centerx=sw//2, top=y[0]))
    y[0] += title_font.get_height() + 6

    # ── Mode + Brush type + Wheel ─────────────────────────────────────────────
    section("MODE")
    cjk_f = sym_fonts[1]
    for i, m in enumerate(MODES):
        # Split name into plain-ASCII and CJK parts; render with correct fonts
        name = m['name']
        cjk_chars = [c for c in name if ord(c) > 0x2E7F]
        if cjk_chars:
            # Build mixed surface: normal font for ASCII, CJK font for hanzi
            parts = []
            buf = ""
            for ch in name:
                if ord(ch) > 0x2E7F:
                    if buf:
                        parts.append((small_font, buf)); buf = ""
                    parts.append((cjk_f, ch))
                else:
                    buf += ch
            if buf:
                parts.append((small_font, buf))
            lsurf = render_mixed(parts)
            btn(name, f"mode_{i}",
                (45,70,110) if state['mode_idx']==i else (38,38,55),
                state['mode_idx']==i, h=20, label_surf=lsurf)
        else:
            btn(name, f"mode_{i}",
                (45,70,110) if state['mode_idx']==i else (38,38,55),
                state['mode_idx']==i, h=20)
    gap(3)

    # Empty / Wall / Unowned brush
    if is_graph:
        row_btns([
            ("Unowned", f"brush_{n}", (22, 22, 32), state['brush_type'] >= n),
        ], left_align=True)
    elif spawner_mode:
        row_btns([
            ("Empty", "_noop_e", (20,20,28), False),
            ("Wall",  "_noop_w", (38,36,34), False),
        ], left_align=True)
    else:
        row_btns([
            ("Empty", f"brush_{n}",   EMPTY_COLOR, state['brush_type'] == n),
            ("Wall",  f"brush_{n+1}", WALL_COLOR,  state['brush_type'] == n+1),
        ], left_align=True)

    # Type buttons — 2-column, always 4 rows so positions stay stable
    MAX_ROWS = 4
    for row in range(MAX_ROWS):
        items = []
        for idx in [row*2, row*2+1]:
            if idx < n:
                label  = (symbols[idx], names[idx], sym_font)
                items.append((label, f"brush_{idx}", tcolors[idx],
                              state['brush_type'] == idx))
            else:
                items.append(("", f"_noop_{idx}", (30,30,40), False))
        row_btns(items, left_align=True)
    gap(4)

    # ── Relationship wheel ────────────────────────────────────────────────────
    WHEEL_R = 44
    NODE_R  = 14
    cx      = sw // 2
    cy      = y[0] + WHEEL_R + NODE_R + 2
    sel     = state['brush_type']

    angs = [-math.pi/2 + i * 2*math.pi/n for i in range(n)]
    npos = [(int(cx + WHEEL_R*math.cos(a)), int(cy + WHEEL_R*math.sin(a))) for a in angs]

    if visible() or abs(y[0] - cy) < WHEEL_R + 40:
        # Faint background lines
        for prey, preds in mode['pred_types'].items():
            for pred in preds:
                pygame.draw.line(screen, (38,38,58), npos[pred], npos[prey], 1)
        # Highlighted arrows for selected type
        if sel < n:
            for beaten in mode['beats'][sel]:
                p1, p2 = npos[sel], npos[beaten]
                dx, dy = p2[0]-p1[0], p2[1]-p1[1]
                d = math.hypot(dx, dy)
                if d > 0:
                    ox, oy = dx/d*NODE_R, dy/d*NODE_R
                    draw_arrow(screen, (210,190,60),
                               (int(p1[0]+ox), int(p1[1]+oy)),
                               (int(p2[0]-ox), int(p2[1]-oy)), 2)
            for pred in mode['pred_types'][sel]:
                p1, p2 = npos[pred], npos[sel]
                dx, dy = p2[0]-p1[0], p2[1]-p1[1]
                d = math.hypot(dx, dy)
                if d > 0:
                    ox, oy = dx/d*NODE_R, dy/d*NODE_R
                    draw_arrow(screen, (160,55,55),
                               (int(p1[0]+ox), int(p1[1]+oy)),
                               (int(p2[0]-ox), int(p2[1]-oy)), 2)
        # Nodes with symbol labels
        for i, (nx, ny) in enumerate(npos):
            pygame.draw.circle(screen, tcolors[i], (nx, ny), NODE_R)
            if i == sel:
                pygame.draw.circle(screen, (255,255,255), (nx, ny), NODE_R, 3)
            # Render symbol — scale to fit inside node
            raw = sym_font.render(symbols[i], True, (255,255,255))
            max_side = int(NODE_R * 1.3)
            if raw.get_width() > max_side or raw.get_height() > max_side:
                scale = max_side / max(raw.get_width(), raw.get_height())
                raw = pygame.transform.smoothscale(
                    raw, (int(raw.get_width()*scale), int(raw.get_height()*scale)))
            screen.blit(raw, raw.get_rect(center=(nx, ny)))
            hits.append((pygame.Rect(nx-NODE_R, ny-NODE_R, NODE_R*2, NODE_R*2), f"brush_{i}"))

    y[0] = cy + WHEEL_R + NODE_R + 4

    # Determine beats/loses for every possible selection
    all_t = list(range(n))
    if sel < n:
        bl, ll = mode['beats'][sel], mode['pred_types'][sel]
    elif sel == n:          # Empty — colonizable by all types, beats none
        bl, ll = [], all_t
    else:                   # Wall  — immovable, loses to none
        bl, ll = all_t, []

    # Always render 2 rows so nothing below shifts; icons start at fixed x
    icon_x = PAD + max(small_font.size("beats")[0],
                       small_font.size("loses to")[0]) + 6
    for beat_label, beat_tlist, beat_col in [
        ("beats",    bl, (200,185,60)),
        ("loses to", ll, (170,60, 60)),
    ]:
        if visible():
            lbl = small_font.render(beat_label, True, beat_col)
            screen.blit(lbl, (PAD, y[0]))
            xd = icon_x
            for t in beat_tlist:
                pygame.draw.rect(screen, tcolors[t], (xd, y[0]+1, 13, 13), border_radius=2)
                nm = sym_font.render(symbols[t], True, (255,255,255))
                screen.blit(nm, nm.get_rect(center=(xd+6, y[0]+7)))
                xd += 16
        y[0] += small_font.get_height() + 3
    gap(4)

    # ── Draw + Spawner + Brush size ──────────────────────────────────────────
    if is_graph:
        row_btns([("Draw", "toggle_draw", (45,45,65), draw_on)])
    else:
        row_btns([
            ("Draw",    "toggle_draw",    (45,45,65), draw_on),
            ("Spawner", "toggle_spawner", (45,45,65), spawner_mode),
        ])
        inc_dec("Size", str(state['brush_radius']), "brush_dec", "brush_inc")
    gap(6)

    # ── Time ─────────────────────────────────────────────────────────────────
    section("TIME")

    # Pause + Speed on one line — fixed layout so value rect doesn't overlap +
    def _pause_speed(h=21):
        pw   = int((sw - PAD*2) * 0.40)
        bw   = 18
        gap3 = 3
        x_dec = PAD + pw + gap3
        x_inc = sw - PAD - bw
        vw    = x_inc - x_dec - bw - 2   # correct: space between [-] and [+]
        x_val = x_dec + bw + 1
        pr    = pygame.Rect(PAD, y[0], pw, h)
        if visible():
            pcol = tuple(min(255,c+45) for c in (100,60,60)) if state['paused'] else (55,55,90)
            pygame.draw.rect(screen, pcol, pr, border_radius=4)
            if state['paused']:
                pygame.draw.rect(screen, (255,255,255), pr, 2, border_radius=4)
            pl = small_font.render(fit_text(small_font, "Resume" if state['paused'] else "Pause", pw-4), True, (230,230,230))
            screen.blit(pl, pl.get_rect(center=pr.center))
        hits.append((pr, "toggle_pause"))
        for r, c, t, act in [
            (pygame.Rect(x_dec, y[0], bw,  h), (55,55,75), "-",  "speed_dec"),
            (pygame.Rect(x_val, y[0], vw,  h), (35,35,50), SPEED_LABELS[state['speed_idx']], None),
            (pygame.Rect(x_inc, y[0], bw,  h), (55,55,75), "+",  "speed_inc"),
        ]:
            if visible():
                pygame.draw.rect(screen, c, r, border_radius=4)
                sl = small_font.render(fit_text(small_font, t, r.width-2), True, (230,230,230))
                screen.blit(sl, sl.get_rect(center=r.center))
            if act: hits.append((r, act))
        y[0] += h + 3
    _pause_speed()
    gap(4)

    # ── Simulation ────────────────────────────────────────────────────────────
    section("SIMULATION")
    inc_dec("Threshold", str(state['threshold']), "thresh_dec", "thresh_inc")
    if not is_graph:
        row_btns([
            ("Gravity", "toggle_gravity", (120,80,30) if state['gravity'] else (45,45,65), state['gravity']),
        ])

    if visible():
        ml = small_font.render("Mutation:", True, (150,150,175))
        screen.blit(ml, (PAD, y[0]))
        y[0] += ml.get_height() + 2
    else:
        y[0] += small_font.get_height() + 2
    row_btns([(MUTATION_LABELS[i], f"mut_{i}", (45,45,65), state['mut_idx']==i) for i in range(3)])
    row_btns([(MUTATION_LABELS[i], f"mut_{i}", (45,45,65), state['mut_idx']==i) for i in range(3, 5)])
    gap(6)

    # ── Display ───────────────────────────────────────────────────────────────
    if not is_graph:
        section("DISPLAY")
        inc_dec("Cols", str(state['grid_cols']), "cols_dec", "cols_inc")
        inc_dec("Rows", str(state['grid_rows']), "rows_dec", "rows_inc")
        row_btns([("Shader", "toggle_levels",
                   (40,80,140) if state['level_mode'] else (45,45,65), state['level_mode'])])
        gap(6)

    # ── Reset ─────────────────────────────────────────────────────────────────
    section("RESET MAP")
    bt_ = state.get('board_type', 'grid')
    if bt_ in ('galaxy', 'atlas'):
        row_btns([("New Map",   "regen_map",    (55, 45, 88), False),
                  ("Randomize", "reset_random", (100, 40, 40), False)])
        row_btns([("Clear", "reset_empty", (45, 40, 75), False)])
    else:
        row_btns([("New Random", "reset_random", (100,40,40), False),
                  ("Clear",      "reset_empty",  (45,40,75),  False)])
    gap(8)

    total_h = y[0] + scroll
    if total_h > sh:
        bar_h = max(20, int(sh * sh / total_h))
        bar_y = int(scroll / max(1, total_h - sh) * (sh - bar_h))
        pygame.draw.rect(screen, (70,70,95), (sw-4, bar_y, 4, bar_h), border_radius=2)
    state['sidebar_max_scroll'] = max(0, total_h - sh)
    state['sidebar_scroll']     = max(0, min(scroll, state['sidebar_max_scroll']))

    screen.set_clip(None)

    # Fixed "← Menu" button at the very bottom of the sidebar, outside the scroll area
    mb_h    = 19
    mb_rect = pygame.Rect(PAD, sh - mb_h - PAD, sw - PAD*2, mb_h)
    pygame.draw.rect(screen, (22, 22, 34), mb_rect, border_radius=4)
    pygame.draw.rect(screen, (46, 46, 66), mb_rect, 1, border_radius=4)
    ml = small_font.render("← Menu", True, (80, 80, 116))
    screen.blit(ml, ml.get_rect(center=mb_rect.center))
    hits.append((mb_rect, "go_menu"))

    return hits


def handle_sidebar_action(action, state):
    if   action == "brush_dec":       state['brush_radius'] = max(0,  state['brush_radius']-1)
    elif action == "brush_inc":       state['brush_radius'] = min(20, state['brush_radius']+1)
    elif action.startswith("brush_"): state['brush_type']   = int(action.split("_")[1])
    elif action == "thresh_dec":      state['threshold']    = max(1, state['threshold']-1)
    elif action == "thresh_inc":      state['threshold']    = min(8, state['threshold']+1)
    elif action == "speed_dec":       state['speed_idx']    = max(0, state['speed_idx']-1)
    elif action == "speed_inc":       state['speed_idx']    = min(len(SPEEDS)-1, state['speed_idx']+1)
    elif action.startswith("mut_"):   state['mut_idx']      = int(action.split("_")[1])
    elif action == "toggle_pause":    state['paused']       = not state['paused']
    elif action == "toggle_gravity":  state['gravity']      = not state['gravity']
    elif action == "toggle_spawner":  state['spawner_mode'] = not state['spawner_mode']
    elif action == "toggle_draw":     state['draw_mode']    = not state['draw_mode']
    elif action.startswith("res_"):   pass   # cell-size buttons removed; zoom via scroll
    elif action.startswith("_noop_"): pass
    elif action == "toggle_levels":
        state['level_mode'] = not state['level_mode']
        if not state['level_mode']:
            state['collapse'] = True
    elif action == "reset_random":    state['needs_reset'] = True
    elif action == "reset_empty":     state['needs_empty'] = True
    elif action == "regen_map":       state['needs_regen'] = True
    elif action == "go_menu":         state['needs_menu']  = True
    elif action == "cols_dec":
        state['grid_cols'] = max(50, state['grid_cols'] - 10)
        state['needs_reset'] = True
    elif action == "cols_inc":
        state['grid_cols'] = min(2000, state['grid_cols'] + 10)
        state['needs_reset'] = True
    elif action == "rows_dec":
        state['grid_rows'] = max(50, state['grid_rows'] - 10)
        state['needs_reset'] = True
    elif action == "rows_inc":
        state['grid_rows'] = min(2000, state['grid_rows'] + 10)
        state['needs_reset'] = True
    elif action.startswith("mode_"):
        new_idx = int(action.split("_")[1])
        if new_idx != state['mode_idx']:
            state['needs_remap'] = (state['mode_idx'], new_idx)
            state['mode_idx']    = new_idx
            state['brush_type']  = min(state['brush_type'],
                                       MODES[new_idx]['n_types'] - 1)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def draw_grid(screen, grid, spawners, mode, level_mode, cam, gW, gH):
    """Camera-aware grid renderer. Renders only the visible tile range."""
    H, W    = grid.shape
    colors  = mode['colors']
    zoom    = cam['zoom']

    # Visible cell range (world units = cells)
    col0 = max(0, int(cam['px'] - gW / (2 * zoom)))
    row0 = max(0, int(cam['py'] - gH / (2 * zoom)))
    col1 = min(W, int(cam['px'] + gW / (2 * zoom)) + 2)
    row1 = min(H, int(cam['py'] + gH / (2 * zoom)) + 2)

    play_rect = pygame.Rect(SIDEBAR_W, 0, gW, gH)
    screen.set_clip(play_rect)

    if col1 <= col0 or row1 <= row0:
        screen.set_clip(None)
        return

    sub      = grid[row0:row1, col0:col1]
    sub_sp   = spawners[row0:row1, col0:col1]
    sub_H, sub_W = sub.shape

    if level_mode:
        display = sub
    else:
        display = sub.copy()
        active  = display >= FIRST_ACTIVE
        raw     = display[active].astype(np.int32) - FIRST_ACTIVE
        display[active] = (FIRST_ACTIVE + (raw // N_LEVELS) * N_LEVELS + 4).astype(np.uint8)

    surf = pygame.Surface((sub_W, sub_H))
    px   = pygame.surfarray.pixels3d(surf)
    px[:] = colors[display].swapaxes(0, 1)
    if (sub_sp > 0).any():
        px[sub_sp.T > 0] = [255, 255, 255]
    del px

    screen_w = max(1, int(sub_W * zoom))
    screen_h = max(1, int(sub_H * zoom))
    scaled   = pygame.transform.scale(surf, (screen_w, screen_h))

    sx0 = int(SIDEBAR_W + gW / 2 + (col0 - cam['px']) * zoom)
    sy0 = int(gH / 2 + (row0 - cam['py']) * zoom)
    screen.blit(scaled, (sx0, sy0))
    screen.set_clip(None)

def draw_hud(screen, grid, font, win_w, hud_y, mode):
    total   = grid.size
    hud_w   = win_w - SIDEBAR_W
    n       = mode['n_types']
    tcolors = mode['type_colors']
    segs    = []
    active  = grid >= FIRST_ACTIVE
    if active.any():
        types = (grid[active].astype(np.int32) - FIRST_ACTIVE) // N_LEVELS
        for t in range(n):
            segs.append((int(np.sum(types == t)), tcolors[t]))
    else:
        for t in range(n):
            segs.append((0, tcolors[t]))
    segs.append((int(np.sum(grid == EMPTY)), (40,40,55)))
    segs.append((int(np.sum(grid == WALL)),  (130,118,102)))
    x = SIDEBAR_W
    for count, color in segs:
        w = int(count/total*hud_w)
        if w <= 0: continue
        pygame.draw.rect(screen, color, (x, hud_y, w, HUD_H))
        if w > 28 and font:
            lbl = font.render(f"{count/total*100:.0f}%", True, (0,0,0))
            screen.blit(lbl, (x+3, hud_y+(HUD_H-lbl.get_height())//2))
        x += w
    if x < SIDEBAR_W + hud_w:
        pygame.draw.rect(screen, (18,18,26), (x, hud_y, SIDEBAR_W+hud_w-x, HUD_H))

def draw_cursor(screen, state, mode, grid_H, grid_W, cam, gW, gH):
    if not state['draw_mode']:
        return
    mx, my = pygame.mouse.get_pos()
    if mx < SIDEBAR_W or mx >= SIDEBAR_W + gW or my < 0 or my >= gH:
        return
    zoom = cam['zoom']
    wx, wy = s2w(mx, my, cam, gW, gH)
    gx, gy = int(wx), int(wy)
    if not (0 <= gx < grid_W and 0 <= gy < grid_H):
        return
    # Snap cursor centre to cell centre in screen space
    csx, csy = w2s(gx + 0.5, gy + 0.5, cam, gW, gH)
    r_px = max(1, int((state['brush_radius'] + 0.5) * zoom))
    bt = state['brush_type']
    n  = mode['n_types']
    if state['spawner_mode'] and bt < n:
        color = tuple(min(255, c + 70) for c in mode['type_colors'][bt])
    else:
        color = tuple(mode['colors'][brush_cell(bt, 0, n)].tolist())
    pygame.draw.circle(screen, color, (int(csx), int(csy)), r_px, 2)


# ---------------------------------------------------------------------------
# Graph rendering
# ---------------------------------------------------------------------------

def draw_galaxy(screen, graph, mode, state, gW, gH):
    cam   = state['cam']
    pos   = graph['node_pos']
    types = graph['node_types']
    edges = graph['edges']
    n     = mode['n_types']
    tc    = mode['type_colors']
    zoom  = cam['zoom']

    play_rect = pygame.Rect(SIDEBAR_W, 0, gW, gH)
    screen.set_clip(play_rect)

    def _w2s(wx, wy):
        sx, sy = w2s(wx, wy, cam, gW, gH)
        return int(sx), int(sy)

    # Galaxy ellipse boundary
    W_world = gW / zoom   # world-space width visible
    ex, ey  = gW / 2, gH / 2   # world centre in screen coords
    csx, csy = w2s(gW / 2, gH / 2, cam, gW, gH)
    A_px = gW * 0.44 * zoom
    B_px = gH * 0.44 * zoom
    pygame.draw.ellipse(screen, (32, 32, 52),
                        pygame.Rect(int(csx - A_px), int(csy - B_px),
                                    int(2 * A_px), int(2 * B_px)), 1)

    # Hyperlanes
    for i, j in edges:
        p1 = _w2s(pos[i, 0], pos[i, 1])
        p2 = _w2s(pos[j, 0], pos[j, 1])
        pygame.draw.line(screen, (38, 38, 60), p1, p2, 1)

    # Stars — scale radius with zoom
    star_r = max(2, int(7 * zoom))
    core_r = max(1, int(3 * zoom))
    for i in range(graph['N']):
        t   = int(types[i])
        csx_, csy_ = _w2s(pos[i, 0], pos[i, 1])
        if csx_ < SIDEBAR_W - star_r - 2 or csx_ > SIDEBAR_W + gW + star_r + 2:
            continue
        if csy_ < -star_r - 2 or csy_ > gH + star_r + 2:
            continue
        if 0 <= t < n:
            col  = tc[t]
            core = tuple(min(255, c + 90) for c in col)
        else:
            col  = (42, 42, 64)
            core = (65, 65, 95)
        pygame.draw.circle(screen, col,  (csx_, csy_), star_r)
        pygame.draw.circle(screen, core, (csx_, csy_), core_r)

    # Hover highlight
    if state.get('draw_mode'):
        mx, my = pygame.mouse.get_pos()
        if mx >= SIDEBAR_W:
            wx, wy = s2w(mx, my, cam, gW, gH)
            d2     = (pos[:, 0] - wx) ** 2 + (pos[:, 1] - wy) ** 2
            near   = int(np.argmin(d2))
            if d2[near] <= (50 / zoom) ** 2:
                hx, hy = _w2s(pos[near, 0], pos[near, 1])
                pygame.draw.circle(screen, (210, 210, 255), (hx, hy), star_r + 3, 2)

    screen.set_clip(None)


def draw_atlas(screen, graph, mode, state, gW, gH, font=None):
    """Draw Voronoi or world-country atlas with camera transform."""
    cam      = state['cam']
    polys    = graph['polys']
    types    = graph['node_types']
    n        = mode['n_types']
    tc       = mode['type_colors']
    is_world = graph.get('board_type') == 'world'
    zoom     = cam['zoom']

    play_rect = pygame.Rect(SIDEBAR_W, 0, gW, gH)
    screen.set_clip(play_rect)

    def _poly_pts(poly):
        pts = []
        for x, y in poly:
            sx, sy = w2s(x, y, cam, gW, gH)
            pts.append((int(sx), int(sy)))
        return pts

    for i, region in enumerate(polys):
        t = int(types[i])
        if 0 <= t < n:
            fill   = tc[t]
            border = tuple(max(0, c - 55) for c in fill)
        else:
            fill   = (26, 26, 38)
            border = (18, 18, 28)
        for poly in region:
            if len(poly) < 3:
                continue
            pts = _poly_pts(poly)
            pygame.draw.polygon(screen, fill,   pts)
            pygame.draw.polygon(screen, border, pts, 1)

    # Ellipse boundary for Voronoi (not world)
    if not is_world:
        csx, csy = w2s(gW / 2, gH / 2, cam, gW, gH)
        A_px = gW * 0.46 * zoom
        B_px = gH * 0.46 * zoom
        pygame.draw.ellipse(screen, (38, 38, 58),
                            pygame.Rect(int(csx - A_px), int(csy - B_px),
                                        int(2 * A_px), int(2 * B_px)), 2)

    # Hover
    pos    = graph['node_pos']
    mx, my = pygame.mouse.get_pos()
    if mx >= SIDEBAR_W:
        wx, wy = s2w(mx, my, cam, gW, gH)
        d2   = (pos[:, 0] - wx) ** 2 + (pos[:, 1] - wy) ** 2
        near = int(np.argmin(d2))
        if state.get('draw_mode'):
            for poly in polys[near]:
                if len(poly) >= 3:
                    pts = _poly_pts(poly)
                    pygame.draw.polygon(screen, (210, 210, 255), pts, 2)
        if is_world and font and 'names' in graph:
            lbl = font.render(graph['names'][near], True, (210, 210, 255))
            tx  = min(mx + 10, screen.get_width() - lbl.get_width() - 4)
            ty  = max(my - lbl.get_height() - 4, 0)
            screen.blit(lbl, (tx, ty))

    screen.set_clip(None)


def draw_graph_hud(screen, graph, font, win_w, hud_y, mode):
    N     = graph['N']
    hud_w = win_w - SIDEBAR_W
    n     = mode['n_types']
    tc    = mode['type_colors']
    types = graph['node_types']
    x     = SIDEBAR_W
    for t in range(n):
        count = int(np.sum(types == t))
        w     = int(count / max(1, N) * hud_w)
        if w <= 0:
            continue
        pygame.draw.rect(screen, tc[t], (x, hud_y, w, HUD_H))
        if w > 28 and font:
            lbl = font.render(f"{count/N*100:.0f}%", True, (0, 0, 0))
            screen.blit(lbl, (x + 3, hud_y + (HUD_H - lbl.get_height()) // 2))
        x += w
    if x < SIDEBAR_W + hud_w:
        pygame.draw.rect(screen, (18, 18, 26), (x, hud_y, SIDEBAR_W + hud_w - x, HUD_H))


# ---------------------------------------------------------------------------
# Boot screen
# ---------------------------------------------------------------------------

def boot_screen(screen, clock, small_font, title_font):
    """Show a startup menu and return 'grid', 'galaxy', 'atlas', or 'world'."""
    scipy_ok   = True
    try:
        import scipy.spatial  # noqa: F401
    except ImportError:
        scipy_ok = False
    world_ok = True  # always show; downloads on select if file missing

    options = [
        ('grid',   'GRID',
         'Cellular automaton', 'Square pixel grid'),
        ('galaxy', 'GALAXY',
         'Star network', 'Hyperlane-connected stars'),
        ('atlas',  'VORONOI',
         'Voronoi regions' if scipy_ok else 'needs scipy',
         'Procedural territories'),
        ('world',  'WORLD',
         'Real countries',
         'Natural Earth 110m' if world_data_available() else 'downloads ~400 KB'),
    ]

    key_map = {pygame.K_1: 'grid', pygame.K_2: 'galaxy',
               pygame.K_3: 'atlas' if scipy_ok else None,
               pygame.K_4: 'world'}

    while True:
        W, H = screen.get_size()
        screen.fill((12, 12, 20))

        title = title_font.render("ROSHAMBO", True, (175, 175, 220))
        screen.blit(title, title.get_rect(centerx=W // 2, top=H // 4 - 28))
        sub = small_font.render("select board type", True, (80, 80, 120))
        screen.blit(sub, sub.get_rect(centerx=W // 2, top=H // 4 + 8))

        cw, ch = 130, 86
        gap_   = 14
        total  = len(options) * cw + (len(options) - 1) * gap_
        x0     = (W - total) // 2
        cy_    = H // 2 - ch // 2
        mx, my = pygame.mouse.get_pos()
        rects  = []

        for i, (key, label, d1, d2) in enumerate(options):
            disabled = (key == 'atlas' and not scipy_ok)
            rx   = x0 + i * (cw + gap_)
            rect = pygame.Rect(rx, cy_, cw, ch)
            rects.append((rect, key, disabled))
            hover = rect.collidepoint(mx, my) and not disabled
            bg    = (36, 52, 78) if hover else (24, 24, 38)
            bc    = (72, 92, 138) if hover else (46, 46, 70)
            if disabled:
                bg = (20, 20, 30); bc = (34, 34, 50)
            pygame.draw.rect(screen, bg, rect, border_radius=8)
            pygame.draw.rect(screen, bc, rect, 2, border_radius=8)
            tc2 = (205, 205, 245) if not disabled else (75, 75, 105)
            lbl = title_font.render(label, True, tc2)
            screen.blit(lbl, lbl.get_rect(centerx=rect.centerx, top=rect.top + 12))
            for j, line in enumerate([d1, d2]):
                dc = (115, 115, 150) if not disabled else (55, 55, 75)
                ls = small_font.render(line, True, dc)
                screen.blit(ls, ls.get_rect(centerx=rect.centerx, top=rect.top + 40 + j * 16))

        hint = small_font.render("1  2  3  4  to select", True, (50, 50, 75))
        screen.blit(hint, hint.get_rect(centerx=W // 2, bottom=H * 3 // 4 + 20))

        pygame.display.flip()
        clock.tick(30)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()
                choice = key_map.get(event.key)
                if choice:
                    return choice
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for rect, key, disabled in rects:
                    if not disabled and rect.collidepoint(event.pos):
                        return key


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Roshambo.App")
    except Exception:
        pass

    pygame.init()
    try:
        icon = pygame.image.load("icon.png")
        pygame.display.set_icon(icon)
    except Exception:
        pass
    pygame.display.set_caption("Roshambo")

    init_w = SIDEBAR_W + 200*DEFAULT_CS
    init_h = 150*DEFAULT_CS + HUD_H
    screen = pygame.display.set_mode((init_w, init_h), pygame.RESIZABLE)
    clock  = pygame.time.Clock()

    try:
        font       = pygame.font.SysFont("monospace", 11, bold=True)
        small_font = pygame.font.SysFont("monospace", 11)
        title_font = pygame.font.SysFont("monospace", 13, bold=True)
    except Exception:
        font = small_font = title_font = pygame.font.Font(None, 14)

    def _best_font(candidates, test_char, size=13):
        for name in candidates:
            try:
                f = pygame.font.SysFont(name, size)
                if f.size(test_char)[0] > 4:
                    return f
            except Exception:
                pass
        return pygame.font.SysFont("segoeui", size)

    emoji_font  = _best_font(["segoeuiemoji","seguiemj","notocoloremoji","applecoloredemoji"], "🪨")
    cjk_font    = _best_font(["microsoftyahei","simhei","nsimsun","mssong","ariaunicodems",
                               "notosanscjksc","notosans","dejavusans"], "木")
    planet_font = _best_font(["segoeuisymbol","seguisym","segoeui","ariaunicodems","dejavusans"], "☉︎")
    sym_fonts   = [emoji_font, cjk_font, planet_font]

    def grid_dims(ww, wh, cs):
        return max(1, (wh - HUD_H) // cs), max(1, (ww - SIDEBAR_W) // cs)

    while True:   # outer menu loop — re-entered on "← Menu" / Escape
        board_type = boot_screen(screen, clock, small_font, title_font)

        state = {
            'board_type':         board_type,
            'mode_idx':           0,
            'level_mode':         False,
            'gravity':            False,
            'spawner_mode':       False,
            'draw_mode':          False,
            'threshold':          3,
            'paused':             False,
            'brush_type':         0,
            'brush_radius':       3,
            'speed_idx':          DEFAULT_SPEED_IDX,
            'mut_idx':            0,
            'grid_cols':          300,
            'grid_rows':          200,
            'cam':                {'zoom': 4.0, 'px': 150.0, 'py': 100.0},
            'panning':            False,
            'pan_anchor':         None,   # (screen_x, screen_y) at pan start
            'pan_cam_anchor':     None,   # (cam_px, cam_py) at pan start
            'sidebar_scroll':     0,
            'sidebar_max_scroll': 9999,
            'needs_reset':        False,
            'needs_remap':        None,
            'needs_empty':        False,
            'collapse':           False,
            'needs_menu':         False,
            'needs_regen':        False,
        }

        win_w, win_h_total = screen.get_size()
        mode = MODES[state['mode_idx']]
        gW   = win_w - SIDEBAR_W
        gH   = win_h_total - HUD_H

        grid = spawners = graph = None

        def _loading(msg):
            screen.fill((12, 12, 20))
            lbl = small_font.render(msg, True, (100, 100, 145))
            screen.blit(lbl, lbl.get_rect(center=screen.get_rect().center))
            pygame.display.flip()
            pygame.event.pump()

        def _init_camera():
            """Set camera to show the whole board at default zoom."""
            bt  = state['board_type']
            gW_ = win_w - SIDEBAR_W
            gH_ = win_h_total - HUD_H
            if bt == 'grid':
                gc, gr = state['grid_cols'], state['grid_rows']
                zoom   = min(gW_ / gc, gH_ / gr)
                state['cam'] = {'zoom': zoom, 'px': gc / 2.0, 'py': gr / 2.0}
            else:
                # Graph world is in [0, gW_] × [0, gH_] coords
                state['cam'] = {'zoom': 1.0, 'px': gW_ / 2.0, 'py': gH_ / 2.0}

        def _init_board():
            nonlocal grid, spawners, graph
            bt  = state['board_type']
            n   = MODES[state['mode_idx']]['n_types']
            gW_ = win_w - SIDEBAR_W
            gH_ = win_h_total - HUD_H
            gc, gr = state['grid_cols'], state['grid_rows']
            if bt == 'grid':
                grid     = make_grid(gr, gc, n)
                spawners = np.zeros((gr, gc), dtype=np.uint8)
                graph    = None
            elif bt == 'galaxy':
                N = max(80, min(400, gW_ * gH_ // 4000))
                graph    = generate_galaxy(N, gW_, gH_)
                randomize_graph(graph, n)
                grid = spawners = None
            elif bt == 'atlas':
                N = max(40, min(200, gW_ * gH_ // 8000))
                graph = generate_voronoi(N, gW_, gH_)
                if graph is None:
                    state['board_type'] = 'galaxy'
                    N = max(80, min(400, gW_ * gH_ // 4000))
                    graph = generate_galaxy(N, gW_, gH_)
                randomize_graph(graph, n)
                grid = spawners = None
            else:  # world
                if not world_data_available():
                    _loading("Downloading world map data…")
                    if not _fetch_world_data():
                        state['board_type'] = 'galaxy'
                        N = max(80, min(400, gW_ * gH_ // 4000))
                        graph = generate_galaxy(N, gW_, gH_)
                        randomize_graph(graph, n)
                        grid = spawners = None
                        _init_camera()
                        return
                _loading("Building world map…")
                graph = load_world_atlas(gW_, gH_)
                if graph is None:
                    state['board_type'] = 'galaxy'
                    N = max(80, min(400, gW_ * gH_ // 4000))
                    graph = generate_galaxy(N, gW_, gH_)
                randomize_graph(graph, n)
                grid = spawners = None
            _init_camera()

        _init_board()

        sidebar_hits     = []
        spawn_tick       = 0
        step_acc         = 0.0
        while True:   # inner game loop
            win_w, win_h_total = screen.get_size()
            hud_y = win_h_total - HUD_H
            gW    = win_w - SIDEBAR_W
            gH    = win_h_total - HUD_H
            cam   = state['cam']

            # --- Pan (right-drag) per-frame update ---
            if state['panning'] and state['pan_anchor']:
                mx, my = pygame.mouse.get_pos()
                ax, ay = state['pan_anchor']
                apx, apy = state['pan_cam_anchor']
                cam['px'] = apx - (mx - ax) / cam['zoom']
                cam['py'] = apy - (my - ay) / cam['zoom']

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                if event.type == pygame.MOUSEWHEEL:
                    mx, my = pygame.mouse.get_pos()
                    if mx < SIDEBAR_W:
                        state['sidebar_scroll'] = max(0, min(
                            state['sidebar_scroll'] - event.y * 20,
                            state['sidebar_max_scroll']))
                    else:
                        zoom_toward(cam, 1.18 ** event.y, mx, my, gW, gH)
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        state['paused'] = not state['paused']
                    elif event.key == pygame.K_r:
                        state['needs_reset'] = True
                    elif event.key == pygame.K_d:
                        state['draw_mode'] = not state['draw_mode']
                    elif event.key == pygame.K_f:
                        _init_camera()   # Fit / reset camera
                    elif event.key == pygame.K_ESCAPE:
                        state['needs_menu'] = True
                if event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = event.pos
                    if event.button == 1 and mx < SIDEBAR_W:
                        for rect, action in sidebar_hits:
                            if rect.collidepoint(mx, my):
                                handle_sidebar_action(action, state)
                                break
                    if event.button == 3 and mx >= SIDEBAR_W:   # right-drag pan
                        state['panning']        = True
                        state['pan_anchor']     = (mx, my)
                        state['pan_cam_anchor'] = (cam['px'], cam['py'])
                if event.type == pygame.MOUSEBUTTONUP and event.button == 3:
                    state['panning'] = False

            if state['needs_menu']:
                break

            mode = MODES[state['mode_idx']]
            n    = mode['n_types']
            gc, gr = state['grid_cols'], state['grid_rows']

            # --- Board state transitions ---
            if state['needs_remap'] is not None:
                old_idx, new_idx = state['needs_remap']
                state['needs_remap'] = None
                if state['board_type'] == 'grid':
                    grid     = remap_grid(grid, old_idx, new_idx)
                    spawners = np.zeros((gr, gc), dtype=np.uint8)
                else:
                    remap_graph(graph, old_idx, new_idx)

            if state['needs_reset']:
                state['needs_reset'] = False
                if state['board_type'] == 'grid':
                    grid     = make_grid(gr, gc, n)
                    spawners = np.zeros((gr, gc), dtype=np.uint8)
                    _init_camera()
                else:
                    randomize_graph(graph, n)

            if state['needs_empty']:
                state['needs_empty'] = False
                if state['board_type'] == 'grid':
                    grid     = make_empty_grid(gr, gc)
                    spawners = np.zeros((gr, gc), dtype=np.uint8)
                else:
                    graph['node_types'][:] = -1

            if state['collapse']:
                state['collapse'] = False
                if state['board_type'] == 'grid':
                    grid = collapse_levels(grid, n)

            if state['needs_regen']:
                state['needs_regen'] = False
                _init_board()

            # --- Paint ---
            if state['draw_mode'] and pygame.mouse.get_pressed()[0]:
                mx, my = pygame.mouse.get_pos()
                bt = state['brush_type']
                if SIDEBAR_W <= mx:
                    if state['board_type'] == 'grid':
                        wx, wy = s2w(mx, my, cam, gW, gH)
                        if 0 <= int(wx) < gc and 0 <= int(wy) < gr:
                            if state['spawner_mode'] and bt < n:
                                paint_spawner(spawners, grid, mx, my, bt,
                                              state['brush_radius'], cam, gW, gH)
                            elif state['spawner_mode'] and bt == n:
                                paint_spawner(spawners, grid, mx, my, None,
                                              state['brush_radius'], cam, gW, gH)
                            else:
                                paint(grid, mx, my, bt, 0,
                                      state['brush_radius'], n, cam, gW, gH, spawners)
                    elif graph is not None:
                        paint_graph(graph, mx, my, bt, n, cam, gW, gH)

            # --- Simulation ---
            if not state['paused']:
                step_acc += SPEEDS[state['speed_idx']]
                rate      = MUTATION_RATES[state['mut_idx']]
                while step_acc >= 1.0:
                    if state['board_type'] == 'grid':
                        grid = step(grid, state['threshold'], mode,
                                    state['level_mode'], colonize_empty=not state['gravity'])
                        grid = mutate(grid, rate, n)
                        if state['gravity']:
                            grid = apply_gravity(grid)
                    else:
                        graph['node_types'] = step_graph(
                            graph['node_types'], graph['adj'], state['threshold'], mode)
                        if rate > 0:
                            active = graph['node_types'] >= 0
                            flip   = active & (np.random.random(graph['N']) < rate)
                            if flip.any():
                                graph['node_types'][flip] = np.random.randint(
                                    0, n, int(flip.sum())).astype(np.int8)
                    step_acc -= 1.0
                if state['board_type'] == 'grid':
                    spawn_tick += SPEEDS[state['speed_idx']]
                    if spawn_tick >= SPAWN_INTERVAL:
                        spawn_tick = 0.0
                        grid = apply_spawners(grid, spawners, n)

            # --- Render ---
            screen.fill((18, 18, 26))
            if state['board_type'] == 'grid':
                draw_grid(screen, grid, spawners, mode, state['level_mode'], cam, gW, gH)
                draw_hud(screen, grid, font, win_w, hud_y, mode)
                draw_cursor(screen, state, mode, gr, gc, cam, gW, gH)
            elif state['board_type'] == 'galaxy':
                draw_galaxy(screen, graph, mode, state, gW, gH)
                draw_graph_hud(screen, graph, font, win_w, hud_y, mode)
            else:
                draw_atlas(screen, graph, mode, state, gW, gH, small_font)
                draw_graph_hud(screen, graph, font, win_w, hud_y, mode)

            sidebar_hits = draw_sidebar(screen, small_font, sym_fonts, title_font, state, mode)
            pygame.display.flip()
            clock.tick(30)


if __name__ == "__main__":
    main()
