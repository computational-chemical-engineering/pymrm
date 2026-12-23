# pymrm pitfalls

API behaviour that has produced wrong answers in real models. Every entry is
demonstrated by a test in `test/test_pitfalls.py` of the pymrm repository, which
pins the numbers quoted here. If one of those tests starts failing, the API has
changed and this file must change with it.

Several pitfalls were removed or guarded in the pymrm release after 2.3.1. Each
entry says what holds for that release ("new") and for 2.3.1 and older ("old").
Check the installed version: `python -c "import pymrm; print(pymrm.__version__)"`.

Each entry: what goes wrong, how you notice, what to do.

Gallery evidence is cited as "(gl 7, 41)": rows 7 and 41 of
`docs/refresh-learnings.md` in the pymrm-gallery repository; the capital-letter
codes (`A2.4`) are its catalogue IDs.

## P1. Boundary conditions use the OUTWARD normal

`bc = ({"a", "b", "d"}, {"a", "b", "d"})` means `a * dc/dn + b * c = d` with `n`
pointing out of the domain. At the right end `dc/dn = dc/dx`; at the left end
`dc/dn = -dc/dx`. The same dictionary gives opposite fluxes at the two ends.

- Symptom: a flux boundary condition drives material the wrong way; a profile
  comes out mirrored; a Danckwerts inlet with the wrong sign of `a` loses mass.
- Measured: `{"a": 1, "b": 0, "d": q}` at the LEFT end of a slab gives
  `c = q (1 - x)`, i.e. `dc/dx = -q`.
- Also: `compute_boundary_values` returns gradients along `+x`, not along the
  outward normal, so at the left end its gradient has the opposite sign to the
  one in the bc dictionary.
- Do: write the physical equation in `x` next to every dictionary, then derive
  `a` from it. Danckwerts inlet at `x = 0`: `v c - D dc/dx = v c_in` gives
  `{"a": D, "b": v, "d": v * c_in}`. A flux `N_in` entering at `x = L`:
  `-D dc/dx = -N_in` gives `{"a": D, "b": 0, "d": N_in}`.
- New: `print(pymrm.describe_bc(bc, x_f))` writes each dictionary out as the
  equation it imposes, in terms of `x`. Compare it with your physical equation.

## P2. Harmonic face mean at a diffusivity jump

The diffusion operator needs diffusivities at FACES. Where the diffusivity
differs between neighbouring cells, the face value is the harmonic mean
`2 / (1/D_i + 1/D_{i+1})` (for unequal cell sizes, weight by the half-cell
distances).

- Symptom: grid refinement converges at first order instead of second.
- Measured: composite slab, `D` drops tenfold at the midplane. Flux error with
  the arithmetic mean: 7.2 % at n = 10, 1.7 % at n = 40, 0.42 % at n = 160
  (order 1.00). Harmonic mean: below 1e-10 at every n.

## P3. `NumJac((n,))` builds a dense Jacobian

The default stencil couples the LAST axis in full. With a bare `(n,)` shape the
last axis is the spatial one, so every cell is declared coupled to every other.
That is right for a small pointwise system (`(n_c,)` species at one point) and
wrong for a field on a grid.

- Symptom: slow construction and solves; answers are unaffected.
- Measured: n = 400 takes 4.5 s to construct with nnz = n^2, against 0.0007 s
  and nnz = n for `(n, 1)`.
- New: a `UserWarning` for a 1-D shape with n >= 100 and the default stencil;
  `axes_blocks=[-1]` confirms that dense coupling is intended.
- Do: keep a field axis, `(n, 1)` for one field on a grid.

## P4. `axes_diagonals=[0]` on a 1-D shape

- Old (2.3.1 and older): WRONG Jacobian. `axes_blocks` defaults to `[-1]`, the
  same axis, so the `[-1, 0, 1]` offsets are read as absolute indices; for
  pointwise `-c**2` at `c = 1`, rows 2 onward have `-2` in column 0 and zero on
  the diagonal. Newton converges slowly or to a different answer.
- New: fixed; it gives the tridiagonal stencil, exact against finite
  differences.
- Do in any version: use `axes_diagonals` only when the SOURCE TERM itself
  reads neighbouring cells, preferably on a shape with a field axis,
  `NumJac((n, 1), axes_diagonals=[0])`. Diffusion and convection couplings
  enter analytically through the operators and need no stencil.

## P5. Changing boundary values: assemble once, use `shapes_d`

`construct_grad` and `construct_convflux_upwind` accept `shapes_d`. They then
return the boundary contribution as matrices that multiply an external vector
of boundary values, so a new boundary value costs one matrix-vector product.

- With `shapes_d` the dictionary's `d` is a COEFFICIENT on that external vector,
  not a value. Set `d = 1` and pass the values through the vector; with `d = 2`
  and a vector entry of 2 the boundary term is 4 (measured).
- Measured: with `d = 1`, `grad_bc_left @ [d_new]` equals the boundary vector of
  an operator rebuilt with `d_new`, and the operator matrix itself is unchanged.
- Do: `grad, grad_bc_left, grad_bc_right = construct_grad(shape, x_f, x_c, bc,
  shapes_d=((1,), None))` with `d = 1` in the left dictionary, then use
  `grad_bc_left @ d` in the residual. The shape in `shapes_d` must broadcast to
  the boundary's shape (the field shape with 1 on the axis).

## P6. Pure outflow from a stirred volume

A zero-gradient outlet `{"a": 1, "b": 0, "d": 0}` makes the upwind operator
reconstruct the exit face value from the last cells. That is correct for a
discretised PDE and wrong when the last cell is a stirred volume whose exit
carries its own value (tanks in series, a cell model, a CSTR cascade).

- Measured: first-order reaction in N equal tanks, `k tau = 1`. Zero-gradient
  outlet error: 3.85 % at N = 2, 1.25 % at N = 8.
- New: `{"outflow": True}` as the outlet dictionary; the face value is the
  adjacent cell value, diffusion sees zero gradient there. Exact.
- Old (exact workaround): put NO flux on the exit face (`{"a": 0, "b": 1,
  "d": 0}`) and add the outflow `v / dz_last` as a sink on the last cell with
  `construct_coefficient_matrix`.
- Also for a convection-only PDE outlet (first-order upwind, no dispersion): the
  zero-gradient dictionary and `{"outflow": True}` give the same profile except
  in the last cell, so an interior comparison does not see the difference, but
  the outlet face value is extrapolated. Measured: `J4.4` at 3200 cells, zero
  gradient gives a face read of 45.49054320 and a last cell of 45.48778545, so
  "face read against last-cell read" compares two different numbers; with
  `outflow` both are 45.49054371 (gl 141, 149, 298).
- `{"outflow": True}` marks a whole boundary, not one field. Streams that move in
  opposite directions need one operator each (api-map, "Streams in opposite
  directions") (gl 165).
- Do: `{"outflow": True}` on every convection-only outlet, read with
  `compute_boundary_values` under that same dictionary.

## P7. `newton` stops on an ABSOLUTE step

`newton(..., tol=1.49e-8)` tests the infinity norm of the Newton step against
`tol`, whatever the magnitude of the unknowns.

- Symptom (2.5.0 and older, or `backward_tol=None`): a small unknown (mole
  fractions of a trace species, concentrations in kmol, coverages near zero)
  "converges" at once to a wrong value with `success=True`. A large unknown
  (pressure in Pa) may never meet the tolerance.
- Measured: solving `x^2 = 1e-20` from `x0 = 1e-8` returns `success=True` after
  one iteration with `x = 5e-9`, 50 times the true root.
- From 3.0.0: the default `backward_tol=1e-8` makes the step test necessary but
  not sufficient; the same solve iterates on to `x = 1e-10`. The backward error
  judges each unknown against its field's magnitude, but never below `1e-6` of
  the largest unknown: a trace field next to order-one fields is then resolved
  to about `1e-14` absolute. Pass `scale=` (typical magnitude per field) for
  full relative accuracy, and for a flat state that mixes units.
- Do in any version: scale every unknown to order one before solving; with mixed
  units scale each field separately. `newton(..., tol=0.0, rtol=1e-10)` stops on
  a relative step. `pymrm.checks.residual_check(fun, x)` judges a solution by
  a componentwise backward error (0.33 for the wrong root above, 4e-17 for the
  right one). An absolute residual threshold is not scale-free: it rejected
  converged solves in other units in agent runs. Measured: `J3.5` reported that
  its integrator "does not run at I = 0.125"; all 18 rejected steps had
  `success=True`, with a scaled residual of 1e-6 to 2e-6 against the page's own
  threshold of 1e-6 (gl 208).
- The opposite trap: `tol` below the round-off floor of the discrete solution
  never stops. Each iteration refactorises and the step jitters at the floor, so
  the solve returns `success=False` at `maxfev` on a state that is converged.
  Measured: `A2.4`, 1500 cells, `tol=1e-12` fails after 100 iterations and
  `1e-10` converges in 2; `D1.1`, temperature near 680 K as an unknown, status 2
  after 60 iterations at `1e-12`, 4 at `1e-10` (also `B1.3`, `J1.1`)
  (gl 13, 57, 104, 275).
  Do: `tol` above `cond * eps` times the largest unknown, or `stagnation=True`
  with `backward_tol`, which ends a round-off stall with success (status 1).
- Check `success` in every solve. `getattr(sol, "x", x0)` and a residual
  threshold of your own accept a failed solve: the result always has `x`. On
  `D1.1` a residual gate below 1e-6 accepted 3 of 899 solves that had stopped at
  `maxfev`. A singular Jacobian raises `NewtonBreakdown` instead of returning
  `success=False`, so a wrapper must catch it too; `solve_ivp`'s `status = -1`
  is the same signal for a march stopped early (gl 26, 57, 139, 275).

## P8. Read outlet and wall values from the face

The operators transport the reconstructed FACE value. A hand-written outlet flux
`v * c[-1]` (last cell centre) is not what the model transported.

- Symptom: a mass or energy balance that fails to close on a coarse grid and
  looks like a physics error.
- Measured: dispersed plug flow with first-order reaction, n = 8. Balance with
  the face value from `compute_boundary_values`: 2e-16. With `v * c[-1]`:
  3.8e-3. The gallery once published an outlet metric 11.4 % low for reading half
  a cell short of the boundary.
- Do: `c_in_face, _, c_out_face, _ = compute_boundary_values(c, x_f, x_c, bc)`.
- Not only at outlets; every boundary read from cells differs from the operator:
  - Dirichlet face: `construct_grad` uses the boundary value and the last two
    cells, so `D (c_N - c_b) / (h/2)` is not the transported flux. `A3.3`
    published a +3.8 % physical effect of a Dirichlet base that was entirely
    this read; the face read gives -3.9e-5 (gl 87).
  - Value in a boundary layer: `J3.4` read a "face" concentration from the first
    cell, 5.8 mol/m3 below the face at 48 cells; the published deviation of 7.7
    became 0.83 at the face (gl 199).
  - Surface flux of a pellet: `eta = (dC/dn) / phi^2` with the face gradient
    equals the volume average of the rate to round-off (`G1.8`: 6.3e-13); from
    the last two cells it is 0.33 % off at phi = 1.07 and 16 % at phi = 45.5
    (gl 31).
  - Profile ends and cell means: first-order upwind with `v > 0` stores in cell
    `i` the value at its downstream face, so ends read from cells put the
    boundary one cell into the domain (`E1.1`: 1.5e-4 against 2.6e-8 from
    faces) (gl 148).
  - Linear extrapolation `1.5 c[-1] - 0.5 c[-2]` is second order but ignores
    the boundary condition: `A2.6` -0.13 % against -3.5e-6 from the bc read
    (gl 227).
  - Volume means: cell weights are the exact volumes, differences of
    `r**(nu + 1)`, not the midpoint rule (`J1.5`: midpoint weights of a sphere
    sum to 0.999994 on 200 cells; the flux balance closes to 1.9e-15 with exact
    volumes and the face flux, 2.1e-6 with midpoint weights) (gl 183).
- A convergence order does not reveal it: at a Danckwerts outlet the last-cell
  read is second order like the scheme, and only its error constant is larger
  (`A2.1`, n = 1600: 2.2e-7 against 3.9e-8 at the face); above Pe = 1e4 the
  outlet layer is thinner than a cell and the last-cell read turns first order
  (gl 58).
- A balance error that halves with each refinement is a reading error until
  shown otherwise: `H1.4` published 3.5e-3 as "a genuine O(h) error" (2.0e-14
  with face values and `outflow` outlets), `E2.1` 8.1e-6 (1.7e-12) (gl 35, 166).
- Interior reads differ: in first-order upwind plug flow, centre values were
  2.7 times closer to an independent integrator than downstream-face values
  (`C2.1`). Measure an interior read before "correcting" it (gl 130, 140).

## P9. Clipped kinetics stall Newton

A rate written with `np.maximum(c, 0.0)` (or `c**n` with `n < 1`) has a zero
or infinite derivative at `c = 0`. Near a dead zone Newton then overshoots
below zero, the clipped rate loses the term that pulls `c` back, and the
iteration cycles instead of converging, or converges only after many damped
steps. A hard lower bound at zero helps; up to 3.3.0 much less than a smooth
rate, because every held cell capped every later step at half its length.

- Symptom: `success=False` after `maxfev` iterations with a profile that looks
  almost right (status 2, or 7 when the steps are small but the backward error
  stays above `backward_tol`), or success only after tens of iterations.
- Measured: slab, `phi^2 sqrt(max(c, 0))` with `phi = 30`, 100 cells, from
  `c = 1`: plain Newton fails after 100 iterations; `damping="monotone"` needs
  about 70; with `bounds=0` about 27 up to 3.3.0, and 9 from 3.4.0. On
  12800 cells (the pellet of `test_newton_hard.py`) `bounds=0` stops on the
  bound up to 3.3.0 and needs 39 iterations from 3.4.0; the smooth rate 16.
- A bounded unknown that follows a `w**n` sink with `n < 1` into a dead zone
  (Sieverts permeation, `sqrt(p)`) converges faster in `s = sqrt(w)`: the
  residual is then smooth in the unknown (gallery H1.1: 6 to 23 iterations
  from 800 to 51200 cells, against failures near the critical value in `w`).
  A differenced Jacobian (`NumJac`, absolute step `eps_jac` below 1) is a
  secant there: for unknowns far below 1, scale them or lower `eps_jac`.
- Do (from 3.0.0): make the rate smooth and first order through zero,
  `phi^2 c (c**2 + eps**2)**-0.25` with `eps = 1e-6`, and use
  `damping="monotone"`: status 0 after about 13 iterations, the same 6.8e-4 from the
  exact profile (the discretisation error). Check that reducing `eps` tenfold
  leaves the result unchanged. Keep `bounds` for unknowns the residual cannot
  accept beyond a limit (`T > 0`, arguments of `log`) and for products of
  reactants (P11).
- Give a dead-zone rate its exact derivative (`construct_coefficient_matrix` on
  the diagonal), not `NumJac`: its derivative varies on the scale `eps`, far
  below the differencing step. `B1.3`, `sqrt(c + eps) - sqrt(eps)`: 24 of 24
  solves converge with the exact Jacobian, 4 of 24 with `NumJac` (status 8);
  that regularisation errs by O(sqrt(eps)), so extrapolate in `eps` (gl 101,
  110). Unregularised, a "success" at the default `tol` came with a late step
  only 1.2 times below `tol` and an iterate of -3.7e-7 in the dead zone
  (gl 102).
- `np.clip` inside a residual has zero derivative where active: `J3.4`'s
  "Factor is exactly singular" warnings, suppressed, were its clips, active in
  accepted states. Remove clips; `ln c` as the unknown is then a choice, not a
  necessity (c as unknown: 10 iterations, `ln c`: 35, on the pymrm test model)
  (gl 198, 212).
- A bound must not exclude the solution: `F3.5` with `bounds=(1e-12, inf)`
  stopped "held by a bound" where the mid-film value is about `exp(-Ha/2)`; a
  linear rate needs no bound (gl 273). A bound can exclude a spurious root:
  `I1.2` without bounds converged with `success=True` to mole fractions of
  -5.6e-3. Test bounds and damping separately and check the sign of the root
  (gl 47).
- Take the guess from the limit the equations reduce to: `H1.9` from a profile
  linear in `ln Theta` took a first step of 1.8e3 and failed under every
  damping; linear in `Theta` (exact in the Henry limit) `damping="monotone"`
  converged all four feeds in 7 to 9 iterations (gl 42). A converged cold start
  does not say which solution: on a folded branch (`B1.4`) it gave eta = 1.155
  against 44.55 seeded (gl 110).

## P10. Steady TVD by deferred correction can stall

Deferred correction (the limiter correction in the residual, the upwind
Jacobian) is a fixed-point iteration, not Newton. For a steady problem it
converges only slowly with minmod, and with van Leer, MUSCL or SMART it can fail
to converge at all: the upwind Jacobian underestimates how a limited face value
responds to an odd-even error in the cells where the gradient ratio is far
from 1 (a profile that is flat and then bends, behind an inlet, in 2-D), and at
omega = 1 the iteration locks into a period-two cycle (also on the test
problem). The stall is not universal: on smooth steady 1-D profiles van Leer
deferred correction converged in 4 to 34 sweeps to the Newton solution
(`A2.4`: 7 sweeps, 1.4e-11; `B1.7`, `B2.2`), and on the 2-D Graetz pages van
Leer converges under-relaxed (omega = 0.6: 23 to 49 sweeps) while at omega = 1
it does not settle in 600 sweeps (`I1.3`) and is a period-two cycle (`A3.15`).
On the test problem MUSCL needs omega <= 0.6 and SMART omega <= 0.5. Report a
stall only where you measured one (gl 14, 50, 76, 118, 120).

- Symptom: the residual drops a few decades, then stops at 1e-3 to 1e-1 and
  stays there, or a steady `newton` call with the deferred-correction model
  reports `success=False`; with minmod, hundreds of iterations.
- Measured: 2-D Graetz problem (parabolic flow along x, diffusion across, wall
  value 0), 40 x 10 cells. After 300 deferred-correction iterations the residual
  is 8e-8 for minmod, 4e-3 for van Leer and 3e-2 to 6e-2 for MUSCL (the last
  two are period-two cycles). Under-relaxed to residual 1e-12: van Leer takes
  87, 37 and 41 sweeps at omega = 0.8, 0.7 and 0.6, MUSCL 70 at 0.6, SMART 219
  at 0.5, and SMART still cycles at 0.6. With the
  exact Jacobian from `ConvFluxTVD` and `newton(..., damping="monotone")`, every
  limiter converges to 1e-12 in 5 to 12 steps. Passing the upwind Jacobian to
  `newton` instead: undamped it fails for every limiter; with
  `damping="monotone"` it needs about 31 iterations for van Leer and 130 for
  minmod (the damping acts as an under-relaxation, which cures the overshoot of
  van Leer and MUSCL but not the slow mode of minmod).
- Do (from 3.1.0): for steady problems use `ConvFluxTVD`
  (`flux, jac = tvd(c, v)`, residual `div @ flux.ravel()`, Jacobian
  `div @ jac`) with `damping="monotone"`. Undamped Newton can cycle with the
  piecewise-linear limiters (MUSCL, SMART, STOIC). Do not build the TVD
  Jacobian with `NumJac` or finite differences: the limited face value reaches
  two cells upwind, and differencing across the limiter kinks stalls near 1e-7.
  Deferred correction remains fine inside an implicit time step with one or two
  inner iterations and a small Courant number. If deferred correction is kept,
  print the last sweep change and the full TVD residual, and check once against
  `ConvFluxTVD` Newton. An omega that works for one limiter can cycle for
  another.
- Cost: Newton refactorises every iteration. Steady 1-D it is faster (`A2.8`:
  0.010 s against 0.054 s); in a transient at Courant 0.5 deferred correction
  is twice as fast (`A2.5`, gap 2e-9); on 1.2 million unknowns under-relaxed
  deferred correction takes 11.5 s against 102 s, with Newton on a coarser grid
  as its check (`I1.3`) (gl 50, 67, 71, 128).
- Write the residual as the correction to the upwind solution,
  `jac_up @ (c - c_up) + div @ (F_tvd(c) - F_up(c))`, where
  `jac_up @ (c - c_up)` is the upwind residual only when the upwind problem is
  linear and `c_up` is its solution: in full form the `D/dz^2` entries put the
  residual floor near 4e-10 on 1600 cells and the exit depends on the BLAS
  kernel; the correction form agrees with deferred correction to 1e-15 on
  every kernel (`A2.1`). Both routes share one LU factorisation of `jac_up`,
  so that agreement does not test the factorisation. A gap between two
  solvers at small Pe on a fine grid is that floor, not a stall
  (gl 13, 59, 118).

## P11. `newton` can converge to a negative root

`success=True` says that the discrete equations are satisfied, not that the
state is physical. A rate that is a product of reactants, `k c_A c_B`, is smooth
through zero (P9) but positive again when both are negative: it goes on
consuming, and the equations have a second root with negative concentrations.

- Symptom: none from the solver. The residual is at round-off; only the signs of
  the state are wrong. Conversion above 100 % shows it for the limiting reactant
  only: with the other one as the key reactant the conversion looks right.
- Measured: upwind plug flow, `A + B`, feed 1 and 1.5, `k c L / v = 500`, 50
  cells, 25 uniform non-negative starts: the 4 with A present and `c_B = 0`
  converge to 150 % conversion of A, minimum -0.74, residual 1e-14. The false
  root belongs to coarse cells (`k c h / v` of 8 and more): from 80 cells on the
  same 4 starts fail instead.
- Do: check the minimum of every concentration and flow after every solve, in
  the whole field and not only at the outlet, and stop when it is below minus the
  solver tolerance. Do not clip the result: that hides the wrong root.
- Do: `newton(..., bounds=0.0)` for the concentrations when a rate multiplies
  reactants (25 of 25 starts physical); with other unknowns in the state give
  the bounds per field. Start from the feed, not from an absent reactant.
- Making the rate change sign when both reactants are negative removes the false
  root but not the bad start: the same 4 solves then fail. That is better than a
  false success, but it does not replace the bounds.
