"""Independent geometric and numerical checks for the final two shots."""

import numpy as np

import caustic as c


def det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def verify():
    # Non-normal incidence, grazing rays and the cusp are all covered.
    theta = np.arange(4096) * (2.0 * np.pi / 4096)
    p, q = c.chords(theta)
    reflected = q - p
    incident = p - c.X

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    np.testing.assert_allclose(dot(p, incident + reflected), 0.0, atol=4e-15)
    np.testing.assert_allclose(det(p, incident - reflected), 0.0, atol=4e-15)
    np.testing.assert_allclose(dot(q, q), 1.0, atol=8e-15, rtol=0.0)

    # Check the fold both as a polar curve about its cusp and as the
    # envelope tangent to each reflected ray. No screen coordinates enter.
    caustic = p + reflected / 3.0
    radial = (2.0 / 3.0) * (1.0 + np.cos(theta))
    np.testing.assert_allclose(caustic + c.X / 3, p * radial[:, None], atol=3e-15, rtol=0.0)
    tangent = 2.0 / 3.0 * np.cross(c.Z, p + q)
    tangent_error = np.max(np.abs(det(tangent, reflected)))
    np.testing.assert_allclose(tangent_error, 0.0, atol=5e-15)

    # Four turns, straddling all anomaly branch cuts in the actual shot.
    t = np.linspace(-3.0, 29.0, 32769)
    angle = c.anomaly(t)
    residual = angle - c.E * np.sin(angle) - c.mean_anomaly(t)
    np.testing.assert_allclose(residual, 0.0, atol=1e-14)
    pos = c.position(t)
    vel = c.velocity(t)
    dadt = det(pos - c.FOCUS, vel) * 0.5
    area_rate = np.pi * c.A * c.B / c.PERIOD
    np.testing.assert_allclose(dadt, area_rate, atol=4e-14, rtol=0.0)
    speeds = np.linalg.norm(vel, axis=1)
    ratio = speeds.max() / speeds.min()
    np.testing.assert_allclose(ratio, (1 + c.E) / (1 - c.E), atol=2e-14, rtol=0.0)

    # Numerically integrate the two one-beat exposures shown in the film.
    areas = []
    for start in (0.5, 4.5):
        arm = c.position(np.linspace(start, start + 1, 8193)) - c.FOCUS
        areas.append(0.5 * np.sum(det(arm[:-1], arm[1:])))
    np.testing.assert_allclose(areas, area_rate, atol=1e-6, rtol=0.0)

    # Match the physical point across the edge-on cut and the final dolly.
    origin, matrix, radius = c.mirror_pose(16.0)
    center, axes = c.orbit_pose(0.0)
    np.testing.assert_allclose(
        origin + radius * matrix[:, 0], center + axes @ c.position(0), atol=1e-13, rtol=0.0
    )
    center, axes = c.orbit_pose(c.HANDOVER)
    np.testing.assert_allclose(center + axes @ c.position(c.HANDOVER), c.PIN, atol=1e-13, rtol=0.0)

    print(
        f"Mirror tangency error {tangent_error:.2e}, Kepler residual {np.max(np.abs(residual)):.2e}, "
        f"dA/dt {area_rate:.8f}, 1-beat areas {areas[0]:.8f} and {areas[1]:.8f}, "
        f"speed ratio {ratio:.5f}."
    )


if __name__ == "__main__":
    verify()
