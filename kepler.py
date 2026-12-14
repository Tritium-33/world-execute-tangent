"""A lens built from the twelve Q/K pairs in the final attention block.

Each projected interval subtends one twelfth of a revolution. The end of the
count brings the last opaque blade into the line of sight.
"""

from memory import *
from itertools import product
from scipy.spatial import ConvexHull


def solids():
    h = (1.0 + sqrt(5.0)) * 0.5
    signs = (-1.0, 1.0)
    pts = list(product(signs, repeat=3))
    for i in range(3):
        pts.extend(np.roll([0.0, j / h, k * h], i) for j, k in product(signs, repeat=2))
    p = V(pts) / sqrt(3.0)
    # Coalesce coplanar triangles before taking the dual.
    directions = np.unique(ConvexHull(p).equations[:, :3].round(8), axis=0)
    faces = [np.argsort(-p @ v)[:5] for v in directions]
    z = unit(directions[0])
    y = unit(p[faces[0][0]] - (p[faces[0][0]] @ z) * z)
    x = np.cross(y, z)
    p = p @ np.stack([x, y, z], axis=1)
    centers = []
    ordered = []
    for idx in faces:
        o = p[idx].mean(0)
        n = unit(o)
        u = unit(p[idx[0]] - o)
        v = np.cross(n, u)
        phi = np.arctan2(p[idx] @ v, p[idx] @ u)
        ordered.append(idx[np.argsort(phi)])
        centers.append(o)
    centers = V(centers)
    # Alternating near and far connections. Each block completes a hemisphere.
    theta = np.arctan2(centers[:, 1], centers[:, 0])
    order = [0]
    for j in np.argsort(theta):
        if centers[j, 2] > 0.01 and j:
            order.append(int(j))
    order += [int(np.argmin(centers @ centers[j])) for j in order[:]]
    faces = V(ordered)[order]
    u = centers[order]
    e = np.unique(
        np.sort(np.stack([faces, np.roll(faces, 1, axis=1)], axis=2).reshape(-1, 2), axis=1),
        axis=0,
    )
    linked = [np.where(np.sum(np.isin(faces, [a, b]), axis=1) == 2)[0] for a, b in e]
    dual = np.array(linked)
    assert len(p) == 20 and u.shape == (12, 3) and len(e) == 30 and dual.shape == (30, 2)
    assert np.ptp(np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)) < 1.0e-6
    assert np.ptp(np.linalg.norm(u[dual[:, 0]] - u[dual[:, 1]], axis=1)) < 1.0e-6
    return p, faces, u, e, dual


D, F, N, E, L = solids()
ROR = V([1.0, 0.018, 0.004])
CLARET = V([0.265, 0.003, 0.001])
OX = V([0.077, 0.003, 0.005])
PALE = V([0.852, 0.761, 0.588])


@lru_cache(None)
def influence():
    # Rows are the three heads, four real coordinate pairs to a head.
    # The query is fixed at 19 in the last, overfitted checkpoint.
    _, _, p, w = correlation(6, 1, 19)
    return p.real.reshape(20, 12).T, w.T


def rails(g, p, q, width, col, em=0.45, kind=0):
    wires(g, p, q, width, width, col, em, kind)


def metal(g, points, color, lum=0.51):
    poly(g, points, color, -2.0 - lum)


def cast(g, perimeter, thick, color, lit=0.55):
    a = V(perimeter)
    delta = Z * thick
    metal(g, a, color, lit)
    metal(g, a[::-1] - delta, V(color) * 0.43, 0.31)
    for j, p in enumerate(a):
        b = a[(j + 1) % len(a)]
        metal(g, [p, p - delta, b - delta, b], V(color) * 0.45, 0.22)


def aperture(g, n, k, phase, dist):
    """The interval closed by a blade is 30 degrees, the width of ONE pair.
    Differing distances along Z bring the leading planes towards the lens.
    The shoulder is tapered, the material itself is opaque, front and back."""
    pair, weight = influence()
    # Register the folds to the ray from the nodal point through each vertex.
    # Store actual x, y, z values: the camera can then orbit without re-building them.
    spin = 0.189 + 0.057 * n + 0.13 * sin(n * 0.84)
    table = rz(spin)
    fresh = win(phase, -0.89, 0.71, 0.62, 0.61) if k < 13 else 0.84
    for j in range(min(12, k)):
        force = s(-0.814, -0.12, phase) if j == k - 1 else 1.0
        if j == k - 1:
            force *= (
                0.0,
                0.356,
                0.818,
                0.735,
                0.67,
                0.496,
                0.59,
                0.42,
                0.421,
                0.356,
                0.268,
                0.04,
            )[k - 1]
        else:
            force = 1.0
        charge = np.tanh(abs(pair[j, 17]) * 0.61)
        # The last plate remains cocked until the isolated word after the numerical pause.
        a0 = 0.446 + j * T / 12
        a1 = a0 + T / 12

        def at(r, theta, height=0.0):
            d = 0.54 + 1.53 * charge + 0.197 * j + 1.55 * (0.5 + 0.5 * sin(1.92 * j))
            z = d + height
            p = pol(r, theta)
            return table @ (p * (1.0 - z / dist) + z * Z)

        if j == k - 1:
            # The incoming mould has reached the edge of the sightline,
            # but its leading bevel still leaves one independent gap.
            a1 = a0 + force * T / 12
        inside = 0.065 * (1.0 - s(11.61, 13.0, n))
        # Fold out a second triangular roof. It is visibly offset from the bent lip.
        outer = 1.238 + 0.498 * charge + 0.078 * (j % 4)
        p0 = at(inside, a0 - 0.009, 0.0)
        p1 = at(inside, a1 + 0.009, 0.0)
        p2 = at(0.718, a1 + 0.007, 0.21)
        p3 = at(0.718, a0 - 0.007, 0.21)
        shade = 0.94 if j % 4 == 0 else 0.53 if j % 4 == 1 else 0.76 if j % 4 == 2 else 0.216
        accent = fresh * (j == min(11, k - 2) or k == 13)
        c = lerp(CLARET, ROR, shade) * (0.81 + 0.19 * charge)
        cast(g, [p0, p3, p2, p1], 0.059, c, 0.33 + 0.20 * charge + 0.24 * accent)
        # Inward-pointing folds with etched memory contacts on the other side.
        ta = at(outer, a1 + 0.148, -0.38 - 0.34 * charge)
        tb = at(outer - 0.177, a0 + 0.28, -0.123)
        tc = at(0.996 * outer, a0 + 0.44, -0.021)
        metal(g, [p3, tc, p2], c, 0.168 + 0.37 * accent)
        metal(g, [p2, tc, ta], V(BLOOD) * 0.67, 0.311)
        metal(g, [p3, tb, tc], V(RED) * 0.34, 0.271)
        g.bar(p3, p2, 0.019, 0.039, PALE if j % 4 == 0 else ROR, 0.57)
        chain(g, [p3, tb, tc, ta, p2], 0.018, 0.021, ROR, 0.57)
        chain(g, [p0, p3], 0.012, 0.026, PALE if j % 4 == 3 else OX, 0.346)
        if (a1 - a0) > 0.114:
            q0 = lerp(p0, p1, 0.83)
            q1 = lerp(p3, p2, 0.83)
            # Every leaf has 20 changing memory contacts. Their length is the
            # absolute QK term, their light the probability of the historical key.
            u = np.linspace(0.217, 0.88, 20)[:, None]
            sel = lerp(q0, q1, u) + 0.019 * Z
            val = pair[j]
            v = unit(p2 - p3)
            delta = -v * 0.089 * (0.07 + 0.96 * np.tanh(abs(val[:, None])))
            inks = lerp(OX, PALE, np.sqrt(weight[j // 4])[:, None])
            rails(g, sel, sel + delta, 0.0081, inks, 0.231 + 0.61 * np.sqrt(weight[j // 4]), 5)
            q2 = lerp(p3, p2, 0.37)
            q3 = lerp(tb, ta, 0.304)
            seg = lerp(q2, q3, np.linspace(0.18, 0.82, 4)[:, None])
            v1 = unit(p2 - p3)
            rails(g, seg, seg + v1 * 0.072, 0.013, ROR if j % 3 else PALE, 0.471)
    # One hairline is breathed in cold light along the next unclosed edge.
    if k < 13:
        a0 = 0.446 + (k - 1) * T / 12 + 0.028
        ui = table @ pol(1.0, a0)
        t0 = 0.57 + 0.046 * k
        end = ui * (0.61 + 0.22 * (1.0 - fresh))
        g.bar(end + t0 * Z, ui * 1.393 + t0 * Z, 0.027, 0.044, CREAM, 0.672)
        knot(g, end + t0 * Z, W, 0.123, 0.543 + 0.71 * fresh)
