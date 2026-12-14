"""Measure the two projections in the cave and the margins of the twelve engravings."""

import numpy as np


def cave():
    from cave import layout, on_wall, radial
    from umbra import drift, TARGET
    from syntax import MOTION, GUESSES, TOKEN, T

    error = 0.0
    arc = 0.347 * radial(np.linspace(0, T, 141))
    for u in np.linspace(0.85, 15.92, 452):
        lamp, ring, wall, basis, face, relief, _ = layout(u)
        spot = on_wall(relief, lamp, wall, basis)
        error = max(error, np.max(np.abs((spot - wall) @ basis - face)))
        normal = basis[:, 2]
        ratio = (relief - lamp) @ normal / ((wall - lamp) @ normal)
        if not (np.min(ratio) > 0 and np.max(ratio) < 1):
            raise AssertionError("The relief left the cone of light")
        if 2.04 < u < 15.04:
            projected = on_wall(ring + arc, lamp, wall, basis)
            residual = np.cross(projected - lamp, ring + arc - lamp)
            if not np.all(np.isfinite(projected)):
                raise AssertionError("Singular shadow")
            error = max(error, np.max(abs(residual)), np.max(abs((projected - wall) @ normal)))
    if error > 1.0e-11:
        raise AssertionError(error)
    shift = drift(21.3) - drift(19.42)
    for moment in (18.10, 21.36):
        _, ring, wall, basis, *_ = layout(moment)
        actual = ((ring - wall) @ basis)[:2]
        if np.linalg.norm(actual - TARGET[:2]) > 1.0e-10:
            raise AssertionError("Ring should hold while the prediction moves")
    if (GUESSES[2], TOKEN[17]) != (2, 3) or abs(shift - MOTION[GUESSES[2], 0]) > 0.03:
        raise AssertionError(("Expected a missed pause", shift))
    print(
        "Relief and torus projection error %.2g. Forecast moves %g units, gesture holds."
        % (error, MOTION[GUESSES[2], 0])
    )


def margins():
    from itertools import product
    from operators import PLATES, shutters
    from orrery import exposure
    from syntax import Frame, plane
    from lock import STRIKES

    if len(set(PLATES)) != len(STRIKES):
        raise AssertionError("One computation per strike")
    edge = np.array([8.0, 4.5])
    inner = 8.0
    signs = np.array(list(product((-0.5, 0.5), repeat=3)))
    for k in range(1, 13):
        for t in (-0.89, 0.0, 0.73):
            scene = Frame(320)
            exposure(scene, k, t)
            page = Frame(320)
            page.camera = scene.camera
            eye = scene.camera[0]
            shutters(page, k, t, float(eye[2]))
            # Model-view projection of the actual corners of each engraved line.
            film = plane(page, 1.0)
            points = np.array(
                [
                    p + (a * u + b * v) / 2.0
                    for _, p, u, v, *_ in page.letters
                    for a in (-1, 1)
                    for b in (-1, 1)
                ]
            )
            # All the printed sides consist solely of letters and instanced solids.
            # Test all eight corners of each solid, including its relief in depth.
            if page.ps or page.m or page.layers:
                raise AssertionError("Unmeasured geometry in the side plates")
            batch = [*page.instances]
            if page.q:
                batch.append(np.asarray(page.q))
            blocks = np.concatenate(batch)
            corners = blocks[:, None, :3] + signs @ blocks[:, 3:12].reshape(-1, 3, 3)
            points = np.vstack((points, corners.reshape(-1, 3)))
            local = (points - eye) @ np.linalg.inv(film.M).T
            xy = local[:, :2] / ((points - eye) @ (film.p - eye))[:, None]
            if not np.all(np.isfinite(xy)) or not np.any(xy[:, 0] < 0) or not np.any(xy[:, 0] > 0):
                raise AssertionError(("No plate", k, t))
            edge = np.minimum(edge, np.array([8.0, 4.5]) - np.max(abs(xy), axis=0))
            inner = min(inner, np.min(abs(xy[:, 0])))
    if np.min(edge) < 0.03 or inner < 3.77:
        raise AssertionError((edge, inner))
    print(
        "Twelve paired inscriptions, three phases each. Edge margin %.3f, clear radius %.3f."
        % (np.min(edge), inner)
    )


def verify():
    cave()
    margins()


if __name__ == "__main__":
    verify()
