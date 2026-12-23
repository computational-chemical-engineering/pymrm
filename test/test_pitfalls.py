"""Executable record of the pitfalls documented for modelling agents.

Each test demonstrates one entry of
``plugins/pymrm/skills/conventions/references/pitfalls.md`` (ids P1 to P11; entries note what
changed after pymrm 2.3.1).
The tests pin CURRENT behaviour, including behaviour that is a trap rather than a
feature. If a test here fails after an API change, the change has made the
documented pitfall untrue: update ``pitfalls.md`` in the same PR, then update or
delete the test.
"""

import numpy as np
import pytest
from scipy.sparse import csc_array, eye_array
from scipy.sparse.linalg import spsolve

from pymrm import (
    NewtonBreakdown,
    NumJac,
    compute_boundary_values,
    construct_coefficient_matrix,
    construct_convflux_upwind,
    construct_div,
    construct_grad,
    newton,
)


def _dense(vec):
    return np.asarray(vec.todense() if hasattr(vec, "todense") else vec).ravel()


def _uniform(n):
    x_f = np.linspace(0.0, 1.0, n + 1)
    return x_f, 0.5 * (x_f[1:] + x_f[:-1])


# P1 -------------------------------------------------------------------------
def test_p1_bc_gradient_is_along_outward_normal():
    """``a*dc/dn + b*c = d`` uses the outward normal; compute_boundary_values
    returns the gradient along +x. Flux q prescribed at the left end."""
    n, q = 50, 2.0
    x_f, x_c = _uniform(n)
    shape = (n, 1)
    bc = ({"a": 1.0, "b": 0.0, "d": q}, {"a": 0.0, "b": 1.0, "d": 0.0})
    grad, grad_bc = construct_grad(shape, x_f, x_c, bc)
    div = construct_div(shape, x_f, nu=0)
    c = spsolve((div @ -grad).tocsc(), _dense(div @ grad_bc))
    value_left, grad_left, _, _ = compute_boundary_values(c.reshape(shape), x_f, x_c, bc)
    # exact solution c = q (1 - x): dc/dx = -q, outward derivative -dc/dx = +q = d
    assert np.isclose(float(np.ravel(value_left)[0]), q)
    assert np.isclose(float(np.ravel(grad_left)[0]), -q)


# P2 -------------------------------------------------------------------------
def _composite_slab_flux_error(n, mean):
    x_f, x_c = _uniform(n)
    shape = (n, 1)
    d_cell = np.where(x_c < 0.5, 1.0, 0.1)
    if mean == "arithmetic":
        d_int = 0.5 * (d_cell[1:] + d_cell[:-1])
    else:
        d_int = 2.0 / (1.0 / d_cell[1:] + 1.0 / d_cell[:-1])
    d_face = np.concatenate([[d_cell[0]], d_int, [d_cell[-1]]]).reshape(-1, 1)
    bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 0.0, "b": 1.0, "d": 0.0})
    grad, grad_bc = construct_grad(shape, x_f, x_c, bc)
    div = construct_div(shape, x_f, nu=0)
    d_mat = construct_coefficient_matrix(d_face, shape=(n + 1, 1))
    c = spsolve((div @ (-d_mat @ grad)).tocsc(), _dense(div @ (d_mat @ grad_bc)))
    flux_in = -float(d_face[0, 0] * ((grad @ c)[0] + _dense(grad_bc)[0]))
    exact = 1.0 / (0.5 / 1.0 + 0.5 / 0.1)
    return abs(flux_in - exact) / exact


def test_p2_harmonic_face_mean_at_diffusivity_jump():
    """Arithmetic face mean converges at first order; harmonic is exact here."""
    err_a = [_composite_slab_flux_error(n, "arithmetic") for n in (10, 40, 160)]
    err_h = [_composite_slab_flux_error(n, "harmonic") for n in (10, 40, 160)]
    orders = np.log(np.array(err_a[:-1]) / np.array(err_a[1:])) / np.log(4.0)
    assert err_a[0] > 0.05                      # measured 7.2% at n=10
    assert np.allclose(orders, 1.0, atol=0.05)
    assert max(err_h) < 1e-10


# P3 -------------------------------------------------------------------------
def test_p3_numjac_bare_1d_shape_is_dense():
    """NumJac((n,)) couples every cell to every other; (n, 1) is diagonal."""
    n = 60

    def reaction(c):
        return -c**2

    _, jac_bare = NumJac((n,))(reaction, np.ones(n))
    _, jac_field = NumJac((n, 1))(reaction, np.ones((n, 1)))
    assert jac_bare.nnz == n * n
    assert jac_field.nnz == n
    with pytest.warns(UserWarning, match="dense"):   # new: warning from n >= 100
        NumJac((200,))


# P4 -------------------------------------------------------------------------
def test_p4_axes_diagonals_on_1d_shape_is_fixed():
    """Fixed after 2.3.1: axes_diagonals=[0] on a 1-D shape is tridiagonal and
    exact (on 2.3.1 and older it misplaced entries; see pitfalls.md)."""
    n = 8

    def reaction(c):
        return -c**2

    _, jac = NumJac((n,), axes_diagonals=[0])(reaction, np.ones(n))
    assert np.allclose(jac.toarray(), -2.0 * np.eye(n), atol=1e-4)


# P5 -------------------------------------------------------------------------
def test_p5_shapes_d_separates_boundary_values_from_operator():
    """With shapes_d the boundary source is linear in d: assemble once, then
    multiply by a new d instead of rebuilding the operator."""
    n = 20
    x_f, x_c = _uniform(n)
    shape = (n, 1)
    bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 1.0, "b": 0.0, "d": 0.0})
    grad, grad_bc_left, _ = construct_grad(shape, x_f, x_c, bc, shapes_d=((1,), None))
    for d_new in (0.3, 2.5):
        bc_new = ({"a": 0.0, "b": 1.0, "d": d_new}, bc[1])
        grad_rebuilt, grad_bc_rebuilt = construct_grad(shape, x_f, x_c, bc_new)
        assert np.allclose((grad - grad_rebuilt).toarray(), 0.0)
        assert np.allclose(_dense(grad_bc_left @ np.array([d_new])), _dense(grad_bc_rebuilt))
    # the dictionary's d is a coefficient on the external vector: d = 2 doubles it
    bc_two = ({"a": 0.0, "b": 1.0, "d": 2.0}, bc[1])
    _, grad_bc_two, _ = construct_grad(shape, x_f, x_c, bc_two, shapes_d=((1,), None))
    _, grad_bc_plain = construct_grad(shape, x_f, x_c, bc_two)
    assert np.allclose(_dense(grad_bc_two @ np.array([2.0])), 2.0 * _dense(grad_bc_plain))


# P6 -------------------------------------------------------------------------
def _tanks_outlet(n_tanks, k, outlet):
    z_f, z_c = _uniform(n_tanks)
    shape = (n_tanks, 1)
    bc_in = {"a": 0.0, "b": 1.0, "d": 1.0}
    div = construct_div(shape, z_f, nu=0)
    if outlet == "zero-gradient":
        bc = (bc_in, {"a": 1.0, "b": 0.0, "d": 0.0})
        conv, conv_bc = construct_convflux_upwind(shape, z_f, z_c, bc, v=1.0)
        mat = div @ conv
    elif outlet == "marker":
        conv, conv_bc = construct_convflux_upwind(shape, z_f, z_c, (bc_in, {"outflow": True}), v=1.0)
        mat = div @ conv
    else:
        # no flux through the exit face, outflow v*C_N added as a sink on the last cell
        bc = (bc_in, {"a": 0.0, "b": 1.0, "d": 0.0})
        conv, conv_bc = construct_convflux_upwind(shape, z_f, z_c, bc, v=1.0)
        coef = np.zeros(shape)
        coef[-1, 0] = 1.0 / (z_f[-1] - z_f[-2])
        mat = div @ conv + construct_coefficient_matrix(coef, shape=shape)
    c = spsolve((mat + k * eye_array(n_tanks)).tocsc(), -_dense(div @ conv_bc))
    return c[-1]


def test_p6_no_pure_outflow_bc():
    """The zero-gradient outlet reconstructs the exit face; for tanks in series
    that is a modelling error. The sink workaround is exact."""
    for n_tanks, err_expected in ((2, 0.0385), (8, 0.0125)):
        exact = 1.0 / (1.0 + 1.0 / n_tanks) ** n_tanks
        err_zg = _tanks_outlet(n_tanks, 1.0, "zero-gradient") / exact - 1.0
        assert abs(err_zg - err_expected) < 5e-4
        assert abs(_tanks_outlet(n_tanks, 1.0, "sink") / exact - 1.0) < 1e-12
        assert abs(_tanks_outlet(n_tanks, 1.0, "marker") / exact - 1.0) < 1e-12   # new


# P7 -------------------------------------------------------------------------
def test_p7_newton_stops_on_absolute_step():
    """newton's tol is absolute on the step: a trace-level unknown reports
    success after one step and is 50x wrong. Scaling the unknown fixes it."""
    s = 1e-20

    def f(x):
        return np.array([x[0] ** 2 - s]), csc_array(np.array([[2.0 * x[0]]]))

    res = newton(f, np.array([1e-8]), damping="none", backward_tol=None, stagnation=False)  # the iteration before 2.5.0
    assert res.success and res.nit == 1
    assert res.x[0] / np.sqrt(s) > 40.0

    # from 3.0.0 the default backward-error gate keeps iterating to the root
    res_gate = newton(f, np.array([1e-8]))
    assert res_gate.success and np.isclose(res_gate.x[0], np.sqrt(s), rtol=1e-8)

    scale = 1e-10

    def f_scaled(y):
        return (np.array([(scale * y[0]) ** 2 - s]) / s,
                csc_array(np.array([[2.0 * scale**2 * y[0] / s]])))

    res = newton(f_scaled, np.array([100.0]))
    assert res.success and np.isclose(scale * res.x[0], np.sqrt(s), rtol=1e-8)

    # new: relative stopping, and a scale-free residual check
    from pymrm.checks import residual_check
    res_rel = newton(f, np.array([1e-8]), tol=0.0, rtol=1e-10)
    assert np.isclose(res_rel.x[0], np.sqrt(s), rtol=1e-8)
    assert not residual_check(f, np.array([5.0005e-9]))["ok"]
    assert residual_check(f, res_rel.x)["ok"]


# P8 -------------------------------------------------------------------------
def _dispersion_balance(n):
    z_f, z_c = _uniform(n)
    shape = (n, 1)
    v, d_ax, k = 1.0, 0.05, 2.0
    # Danckwerts inlet v*c - D*dc/dz = v*c_in (outward normal -z), zero-gradient outlet
    bc = ({"a": d_ax, "b": v, "d": v * 1.0}, {"a": 1.0, "b": 0.0, "d": 0.0})
    grad, grad_bc = construct_grad(shape, z_f, z_c, bc)
    conv, conv_bc = construct_convflux_upwind(shape, z_f, z_c, bc, v=v)
    div = construct_div(shape, z_f, nu=0)
    mat = div @ (conv - d_ax * grad) + k * eye_array(n)
    c = spsolve(mat.tocsc(), -_dense(div @ (conv_bc - d_ax * grad_bc)))
    _, _, value_out, _ = compute_boundary_values(c.reshape(shape), z_f, z_c, bc)
    consumed = k * np.sum(c * np.diff(z_f))
    face = v * 1.0 - v * float(np.ravel(value_out)[0]) - consumed
    last_cell = v * 1.0 - v * c[-1] - consumed
    return face, last_cell


def test_p8_outlet_value_from_the_face_not_the_last_cell():
    """The mass balance closes with the face value, not with v*C_N."""
    face, last_cell = _dispersion_balance(8)
    assert abs(face) < 1e-12
    assert abs(last_cell) > 3e-3                # measured 3.8e-3 at n=8


# P9 -------------------------------------------------------------------------
def _half_order_slab(rate, n=100):
    from pymrm import NumJac
    x_f = np.linspace(0.0, 1.0, n + 1)
    shape = (n, 1)
    bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 0.0, "b": 1.0, "d": 1.0})
    grad, grad_bc = construct_grad(shape, x_f, bc=bc)
    div = construct_div(shape, x_f, nu=0)
    jac_const = (div @ -grad).tocsc()
    g_const = (div @ -grad_bc).toarray().reshape(-1, 1)
    numjac = NumJac(shape)

    def fun(c):
        g_r, j_r = numjac(rate, c.reshape(shape))
        return g_const + jac_const @ c.reshape(-1, 1) + g_r.reshape(-1, 1), jac_const + j_r

    z = 0.5 * (x_f[:-1] + x_f[1:])
    z0 = 1.0 - np.sqrt(12.0) / 30.0
    exact = np.where(z > z0, (900.0 / 12.0) ** 2 * np.clip(z - z0, 0.0, None) ** 4, 0.0)
    return fun, shape, exact


def test_p9_clipped_kinetics_stall_newton():
    clipped, shape, exact = _half_order_slab(lambda c: 900.0 * np.sqrt(np.maximum(c, 0.0)))
    plain = newton(clipped, np.ones(shape), damping="none", backward_tol=None,
                   stagnation=False)
    assert not plain.success and plain.nit == 100
    damped = newton(clipped, np.ones(shape), damping="monotone")
    assert damped.nit > 50                         # about 70 iterations
    bounded = newton(clipped, np.ones(shape), damping="monotone", bounds=0.0)
    assert bounded.status == 0 and bounded.nit <= 12   # 27 up to 3.3.0, now 9

    smooth, _, _ = _half_order_slab(lambda c: 900.0 * c * (c**2 + 1e-12) ** -0.25)
    res = newton(smooth, np.ones(shape), damping="monotone")
    assert res.status == 0 and res.nit <= 16
    assert np.max(np.abs(res.x.ravel() - exact)) == pytest.approx(6.8e-4, rel=0.05)


# P10 ------------------------------------------------------------------------
def _graetz(limiter, nx=40, ny=10, diffusivity=0.1):
    """Parabolic flow along x, diffusion across, c = 0 at the wall y = 0."""
    from pymrm import ConvFluxTVD, interp_cntr_to_stagg_tvd
    shape = (nx, ny)
    x_f, y_f = np.linspace(0.0, 4.0, nx + 1), np.linspace(0.0, 1.0, ny + 1)
    y_c = 0.5 * (y_f[1:] + y_f[:-1])
    v = np.broadcast_to((2 * y_c - y_c**2)[None, :], (nx + 1, ny))
    bc_x = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})
    conv, conv_bc = construct_convflux_upwind(shape, x_f, bc=bc_x, v=v, axis=0)
    div_x, div_y = construct_div(shape, x_f, axis=0), construct_div(shape, y_f, axis=1)
    grad, grad_bc = construct_grad(shape, y_f, bc=({"a": 0, "b": 1, "d": 0}, {"a": 1, "b": 0, "d": 0}), axis=1)
    diff, diff_bc = (-diffusivity * div_y @ grad).tocsc(), _dense(-diffusivity * div_y @ grad_bc)
    jac_upwind = (div_x @ conv + diff).tocsc()

    def deferred(n_iter, omega=1.0, tol=0.0):
        c = spsolve(jac_upwind, -(_dense(div_x @ conv_bc) + diff_bc))
        for _ in range(n_iter):
            _, dc = interp_cntr_to_stagg_tvd(c.reshape(shape), x_f, None, bc_x, v, limiter, axis=0)
            g = jac_upwind @ c + _dense(div_x @ conv_bc) + diff_bc + div_x @ (v * dc).ravel()
            if np.abs(g).max() < tol:
                break
            c = c - omega * spsolve(jac_upwind, g)
        return np.abs(g).max()

    tvd = ConvFluxTVD(shape, x_f, bc=bc_x, tvd_limiter=limiter, axis=0)

    def model(c):
        flux, jac = tvd(c, v)
        return div_x @ flux.ravel() + diff @ c + diff_bc, div_x @ jac + diff

    def model_upwind_jacobian(c):
        return model(c)[0], jac_upwind

    return deferred, model, model_upwind_jacobian, nx * ny


def test_p10_steady_deferred_correction_stalls():
    from pymrm import clam, minmod, muscl, osher, smart, stoic, vanleer
    for limiter, floor in ((vanleer, 1e-3), (muscl, 1e-2)):
        deferred, _, _, _ = _graetz(limiter)
        assert deferred(300) > floor                # stalls: about 4e-3 and 3e-2 to 6e-2
    deferred, _, _, _ = _graetz(minmod)
    assert 1e-9 < deferred(300) < 1e-6              # converges, slowly: about 8e-8

    for limiter in (minmod, osher, clam, vanleer, muscl, smart, stoic):
        _, model, _, n = _graetz(limiter)
        res = newton(model, np.zeros(n), tol=1e-12, maxfev=100, damping="monotone")
        assert res.status == 0 and 5 <= res.nit <= 12   # 5 to 12 steps
    _, model, _, n = _graetz(smart)
    assert newton(model, np.zeros(n), tol=1e-12, maxfev=100).status != 0   # undamped Newton cycles

    # the upwind Jacobian inside newton: damping rescues van Leer slowly, minmod barely
    _, _, upwind_jac, n = _graetz(vanleer)
    assert newton(upwind_jac, np.zeros(n), tol=1e-12, maxfev=300, damping="none").status != 0
    assert 20 < newton(upwind_jac, np.zeros(n), tol=1e-12, maxfev=300, damping="monotone").nit < 60   # about 31
    _, _, upwind_jac, n = _graetz(minmod)
    assert newton(upwind_jac, np.zeros(n), tol=1e-12, maxfev=300, damping="monotone").nit > 100      # about 130


def test_p10_under_relaxation_depends_on_the_limiter():
    from pymrm import smart, vanleer
    deferred, _, _, _ = _graetz(vanleer)
    assert deferred(100, omega=0.6, tol=1e-10) < 1e-10   # converges: 41 sweeps to 1e-12
    deferred, _, _, _ = _graetz(smart)
    assert deferred(100, omega=0.6, tol=1e-10) > 1e-6    # cycles; SMART needs omega <= 0.5


# P11 ------------------------------------------------------------------------
def _bimolecular_plug_flow(rate, n=50, da=500.0, feed=(1.0, 1.5)):
    """Upwind plug flow, A + B -> products; the second reactant is in excess."""
    x_f, _ = _uniform(n)
    shape = (n, 2)
    bc = ({"a": 0.0, "b": 1.0, "d": np.array([feed])}, {"a": 1.0, "b": 0.0, "d": 0.0})
    conv, conv_bc = construct_convflux_upwind(shape, x_f, bc=bc, v=1.0)
    div = construct_div(shape, x_f, nu=0)
    jac_const = div @ conv
    g_const = _dense(div @ conv_bc).reshape(shape)
    numjac = NumJac(shape)

    def sink(c):
        r = da * rate(c[:, 0], c[:, 1])
        return np.stack([r, r], axis=1)

    def fun(c):
        g_r, j_r = numjac(sink, c)
        return g_const + (jac_const @ c.ravel()).reshape(shape) + g_r, jac_const + j_r

    return fun, shape


def _roots_from_positive_starts(rate, n=50, **options):
    """Count physical, negative and failed solves over 25 positive uniform starts."""
    fun, shape = _bimolecular_plug_flow(rate, n=n)
    counts = {"physical": 0, "negative": 0, "failed": 0}
    worst_residual = 0.0
    for a in np.linspace(0.0, 3.0, 5):
        for b in np.linspace(0.0, 3.0, 5):
            try:
                sol = newton(fun, np.broadcast_to([a, b], shape).copy(), **options)
            except NewtonBreakdown:                        # singular Jacobian
                counts["failed"] += 1
                continue
            if not sol.success:
                counts["failed"] += 1
            elif sol.x.min() < -1e-6:
                counts["negative"] += 1
                worst_residual = max(worst_residual, np.abs(fun(sol.x)[0]).max())
                assert abs(sol.x[-1, 0] + 0.5) < 1e-6      # conversion of A: 150 %
                assert abs(sol.x[-1, 1]) < 1e-6            # B, in excess, reads used up
            else:
                counts["physical"] += 1
    return counts, worst_residual


def test_p11_converged_newton_on_a_negative_root():
    """``k*c_A*c_B`` is positive again when both are negative, so the discrete
    equations have a second, unphysical root that newton reports as success."""
    def product(a, b):
        return a * b

    def restoring(a, b):
        return np.where((a < 0) & (b < 0), -a * b, a * b)

    counts, residual = _roots_from_positive_starts(product)
    assert counts["negative"] >= 2                          # 4 of 25: the starts with c_B = 0
    assert residual < 1e-10                                 # a true root, not a stall

    bounded, _ = _roots_from_positive_starts(product, bounds=0.0)
    assert bounded == {"physical": 25, "negative": 0, "failed": 0}

    signed, _ = _roots_from_positive_starts(restoring)      # honest failure, no cure
    assert signed["negative"] == 0 and signed["failed"] >= 2

    fine, _ = _roots_from_positive_starts(product, n=200)   # k c h / v = 2.5, not 10
    assert fine["negative"] == 0
