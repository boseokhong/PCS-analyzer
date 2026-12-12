# Conformer Search Optimization

Conformer Search minimizes a bounded, composite objective. The metal position, tensor orientation and observed PCS values remain fixed. Tensor magnitudes default to fixed values. Only `angular_radial_rigid` offers axial susceptibility fitting.

## Search variables

### Dihedral torsion search

Each selected free bond contributes one dihedral variable bounded from −180° to +180°. Applying a variable rotates the graph subtree on the side away from the metal when that side is identifiable; otherwise the smaller subtree rotates. Bond lengths, bond angles, and ring coordinates are not independently optimized.

### Rigid-body anchor rotation

The three original lock modes rotate about the selected metal-centred axis, with φ ranging from −180° to +180°. With `angular_radial_free`, one additional bounded radial variable is added for each anchor. In `angular_radial_rigid`, the fragment rotates around the single anchor ray or the line joining the two moving anchors. The default radial interval in modes with adjustable anchor radii is 0.8–1.2 times each initial metal–anchor distance.

## Composite objective

The base data term is the unweighted sum of squared PCS residuals:

\[
S_{\mathrm{PCS}} = \sum_i\left(\delta_{i,\mathrm{calc}}-\delta_{i,\mathrm{Exp}}\right)^2.
\]

The optimizer then adds applicable heuristic terms:

- a non-bonded clash penalty in both search modes;
- a fixed-atom Cartesian penalty in dihedral Position mode;
- fixed-direction and short metal-contact penalties in dihedral Angular mode; and
- anchor-direction and short metal-contact penalties in the applicable rigid-body lock modes;
- an optional internal bond-length and bond-angle penalty in `angular_radial_free`.

The final search score is therefore not a pure experimental χ², physical energy, or probability. It has no uncertainty weighting and should not be compared numerically with fit statistics from an unrelated workflow.

## Dihedral search stages

When **Use global search (Differential Evolution)** is enabled, the dihedral workflow runs:

1. SciPy differential evolution over every selected angle in the full −180° to +180° bounds; then
2. bounded SciPy `L-BFGS-B` local refinement of low-cost members from the final population.

**Optimization level** selects **Quick**, **Balanced**, or **Thorough** differential-evolution iteration and population settings. Editing **DE iterations** or **Population size** selects **Custom**. The current search uses a fixed random seed, so otherwise identical inputs and settings are intended to be repeatable.

If global search is disabled, local refinement starts only from the input dihedral vector. That path explores a local basin and currently supplies only one starting point, even if **Output mode: top_n** requests more candidates. Local refinement cannot be assumed to find the global minimum.

## Rigid-body search stages

Rigid-body mode does not use differential evolution. **Grid steps** sets the number of starting samples. Most modes scan the rotation angle and refine low-cost starts with bounded `L-BFGS-B`. A fixed hinge in `angular_radial_rigid` gives a slide scan. The `rigid_fragment` mode uses constrained `SLSQP` to enforce the anchor windows and samples tilt when spin is fixed. The global-search checkbox and DE iteration/population controls apply to dihedral mode, not this rigid-body branch.

A finer grid samples the periodic rotation more densely but does not add other rigid-body degrees of freedom. The local stage can still converge several starts to the same minimum.

The optional `angular_radial_rigid` mode refines a hinge angle and one bounded slide coordinate while preserving the bonded fragment. Two anchors share a single slide coordinate because their separation is fixed. Candidates with similar angles and different slides are retained if their fragment coordinates differ by more than 0.001 Å at any atom.

## Candidate ranking and deduplication

Local results are sorted by the complete objective, including penalties. The interface then reports PCS RMSD, R², Q factor, clashes, constraint drift, and per-atom residuals for interpretation. A candidate with the lowest PCS RMSD need not have the lowest composite objective if it incurs a geometry penalty.

With **Output mode: top_n**, **Top N** limits the retained list and **Min. angle difference [deg]** removes near-duplicate solutions. Dihedral candidates are compared component by component in their stored angle vectors; the current dihedral deduplication does not wrap +180° and −180° as neighbouring values. Rigid-body φ deduplication does use periodic angle differences.

These candidates are alternative local solutions from one search, not a statistically sampled conformer ensemble. Their ordering does not supply populations or confidence intervals.

## Comparison and export

The Results tab retains the candidate list and report. Its contextual Ribbon
provides **View**, **Select**, **Correlation**, **Save XYZ**, **Save Report** and
candidate **Apply / Revert / Discard** actions. This workflow supports:

- a text report for the active candidate;
- a calculated-versus-experimental PCS plot and residual bars;
- a polar structure comparison of the original and up to five candidates;
- selection of a candidate for main-window preview/application;
- a multi-model XYZ containing the checked candidates; and
- a TXT report for the active candidate.

The structure comparison can be saved as PNG, PDF, or SVG. The exported XYZ records candidate rank, RMSD, and R² in each model comment. Review the coordinates and diagnostics directly; an optimized score alone does not validate the chemical structure.

For metric definitions, see [Fit-quality Metrics](../fitting/quality-metrics.md). For the distinction between structural search and tensor fitting, return to the [Conformer Search overview](overview.md).

Rigid-body candidate reports show the number of observed PCS values and the number of free fit variables. They give the PCS residual sum of squares, steric clash, coordination and angular penalties, and the total objective used to rank candidates.

In `angular_radial_rigid`, **Fit Δχ_ax** (CLI `--fit-dchi-ax`) estimates axial susceptibility by least squares at each trial pose. The default keeps the input tensor fixed. The rhombic susceptibility and Euler angles stay fixed in both cases. Each candidate report shows the input and fitted axial susceptibility in units of 10⁻³² m³. An estimable axial susceptibility adds one fitted variable, including when the hinge is fixed at 0°. If the observed nuclei have negligible axial sensitivity, the report marks the fit as undetermined and uses the input value.

### Optional hinge or slide profile

In `angular_radial_rigid`, select **Profile scan** (default **off**) and choose **hinge** or **slide**. After the run, select candidate #1 and open the correlation plot to view the cost curve. The CLI flags `--profile hinge` and `--profile slide` print the sampled coordinates and total costs. The scan covers the feasible coordinate bounds and includes the best candidate's coordinate. At each point, the remaining free coordinate is refined from a grid of starts, and **Fit Δχ_ax**, when enabled, is applied again at each trial pose. A fixed 0° hinge permits a slide scan only. Slide is the anchor radius (Å) for one anchor or the coupled slide angle (rad) for two anchors.

The shaded approximate 1σ range includes each part of the interpolated curve within PCS SSE / residual df of the minimum total cost. PCS SSE is evaluated at the profile minimum and excludes penalties. Residual df counts observations minus all fitted parameters, including estimable Δχ_ax. This conditional estimate assumes comparable independent PCS errors and can be sensitive to restraints and scan resolution. The report lists each range and the lower or upper scan edges reached. At ±180°, the hinge endpoints coincide physically. If residual df is zero or negative, the curve remains available and the interval is undefined.

### Rigid fragment with spin, axial shift and radial shift

Select **rigid_fragment** or use `--rigid-body --lock-mode rigid_fragment`. The anchors must share one bonded component after removing the selected metal. The metal and other components stay fixed. The selected axis mode sets the spin axis through the metal. The axial shift follows that axis. The radial shift follows the perpendicular direction toward the reference fragment centroid, with a deterministic perpendicular direction when the centroid lies on the axis. Both translations precede the spin so their directions co-rotate.

Spin ranges from −180° to +180°. **Maximum axial / radial shift** (`--max-shift`, default 0.3 Å) bounds each signed translation independently. **Radial bounds** (`--radial-bounds`, default 0.8–1.2) limit each anchor distance relative to its own initial value. Constrained local refinement enforces these windows; a run with no converged feasible candidate reports an error. The report lists the active fitted variables, shifts, limits and anchor distance changes. The model preserves all internal fragment distances and angles by construction.

For **rigid_fragment**, **Maximum tilt** (CLI `--max-tilt DEG`) enables a bounded tilt; 0° is the default and preserves the three-variable search. Positive tilt is a right-handed rotation about the cross product of the spin axis and radial direction through the metal. Tilt precedes both translations and spin. With tilt enabled, spin is fixed at zero if the tensor is axial, its z-axis is parallel or antiparallel to the spin axis, and the PCS centre lies on that axis. In this case the three fitted variables are axial shift, radial shift and tilt; otherwise spin is also fitted. The report lists the fitted variables, signed tilt and limit.
