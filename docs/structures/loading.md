# Structure Files & Parsing

PCS Analyzer converts supported structure files into a common internal atom representation,

```text
(element, x, y, z)
```

where the Cartesian coordinates are stored in Å.

This page describes the file syntax accepted by the structure loader and the internal processing performed before PCS analysis.

## Supported structure formats

The structure loader accepts:

- [XYZ files](#xyz-files) (`.xyz`)
- [ORCA output and log files](#orca-output-files) (`.out`, `.log`)
- [VASP trajectories](#vasp-xdatcar-files) (`XDATCAR`, `XDATCAR.*`, `*.xdatcar`)

## Loading and replacing a structure

Choose **File → Load Structure…** and select a structure file. The main window
also accepts files by drag and drop or from **Recent files**. The file is parsed
before any working data are replaced. The centre is the first atom matching the
entered element. Cancel, a missing centre or an unusable file leaves the document unchanged.

### Geometry Navigator

For multi-frame XYZ, ORCA and VASP files, the main window opens **Geometry Navigator**.
Select a row, step with Previous/Next, or move the slider to preview its coordinates.
XYZ starts at the first geometry, ORCA at the last supported coordinate block and
XDATCAR at the last frame. If a later block is malformed, the navigator shows the
diagnostic and lists the complete preceding frames. **Cancel** discards the preview.

After loading a frame, use **Data → Structure → Geometry Navigator** to reopen the source at the loaded frame. This command is available when the current document points to an accessible source with multiple frames. Cancel returns to the document without replacing its structure.

![Geometry Navigator at the far right of the Data ribbon, in the Structure group](../images/data-geometry-navigator.png)

Here, frames **1, 5 and 9** are checked for loading. The 3D preview shows **frame 5**.

![Geometry Navigator with generated frames 1, 5 and 9 checked, each from source frame 1, and frame 5 in the preview](../images/nd-geometry-navigator.png)

Click the Load column or press Space on a focused row to check candidates.
Browsing another frame keeps the checked set.

Ctrl-click and Shift-click select frames for the navigator preview independently
of the Load checkboxes. Press Ctrl+A
with the frame list focused to select all preview rows. Compare
bond skeletons, atom markers, or a reference skeleton with a trajectory cloud.

**Load Geometry** proceeds to centre selection and the normal replacement workflow.
It opens the checked frames together in **Ensemble → Frames**.
With no checks it opens the previewed geometry.

**Add to Multi-Conformer** sends the checked frames together and opens the input table. The active structure and its experimental assignments stay in place. Each candidate retains its original filename and frame number and requires explicit Ref mapping and metal/frame confirmation before fitting.

Loaded frames keep their source numbers. Ref mapping uses file row order and
requires matching element sequences. Save a .pcsp project to keep imported frames and their selections, or export
selected XYZ to share the coordinates. For a generated scan, the XYZ comment begins
with `generated_frame` (the row in the original scan) and `source_frame` (the
geometry used to generate it). Geometry Navigator shows these in **Comment**;
**#** is the position in the file you opened. Re-exporting frames from an imported
XYZ keeps their original comment lines, including scan numbers and motion angles. Large sets open on the active
frame; the full-file trajectory density tool remains available in **Frames** while the source file is accessible.

Projects embed the applied coordinates and record the selected source frame, so reopening does not require the original file.

### Replacing the current structure

An accepted load is one [Undo/Redo](../projects.md#undo-and-redo) action. New Ref IDs
start at 1. Old PCS, observed/diamagnetic shifts, structured observations and their
transfer/import metadata are cleared to prevent old mappings from being applied
to the new atom numbering. Structure-specific rotational groups and temporary
geometry are also reset. Undo restores the prior structure, centre, coupled data,
visibility and rotational enablement. The tensor/orientation and recorded fit or
search reports remain; check their Current/Stale state before applying a result.
Redo restores the accepted data without rereading the file or asking for a centre.
Opening a project/workspace or replacing inputs inside a standalone tool is outside
this structure-load history scope.

### Motion sensitivity

After generating a one- or two-motion scan, open **Ensemble → Motion sensitivity**
and choose a Ref. ΔPCS is the predicted PCS minus the PCS of the unperturbed
source, using the current tensor for both. One motion produces an angle scan;
two produce a heatmap with a zero-centred colour scale. Click a sampled angle
to select its generated frame and highlight the Ref in the structure preview.
The Matplotlib toolbar provides pan, zoom, home and figure export.

### Motion distribution

In Geometry Navigator, check two or more frames with matching atom order and
choose **Load Geometry**. Activate a reference frame and open **Ensemble → Motion distribution**.

- **XYZ and ORCA** (`.xyz`, `.out`, `.log`) use Cartesian coordinates in Å without periodic wrapping.
  For an ORCA optimization, each supported Cartesian block is a frame.
- **VASP** (`XDATCAR`, `XDATCAR.*`, `*.xdatcar`) uses the fixed orthogonal cell
  to reconstruct the chain from the minimum image of each successive bond.

Click four distinct atoms in
bond order on the structure. The histogram shows the signed dihedral across all
loaded frames and the scatter plot shows the distance between the first and last
atoms of the chain. Choose **5°** (default) or **1°** beside **Dihedral distribution** to set the histogram bin width.
The vertical axis shows the frame count in each bin. The orange marks identify the
reference frame. Use **Undo** to remove the last pick or **Full structure** to
pick outside the 6 Å metal neighbourhood.

For **Predicted PCS**, pick at least three core atoms around the metal and inspect
the tensor axes in the reference structure. The preview uses the active document's
Control Panel rotation, fit orientation and PCS prediction model. Set Δχax and
rhombicity in their usual controls, review the axes, then choose **Calculate**. Each frame is aligned to the reference core by rotation about
the metal. The PCS target is the fourth selected atom. Core, tensor or reference
changes require recalculation. After project restore, the analysis is available when its multi-frame source can be matched.

## Changing the assigned centre

After loading, right-click an existing raw atom row in the main table and choose
**Set Ref … as metal center (clear preview)**. This explicitly assigns the Ref's
absolute raw coordinates as the centre without moving atoms or renumbering Refs.
The action clears a temporary geometry preview and participates in document
[Undo/Redo](../projects.md#undo-and-redo); recorded fit/search results remain.
Pseudo-atoms without a raw Ref cannot be assigned through this command.

## XYZ files

### Standard XYZ syntax

A conventional XYZ file contains an atom count, one comment line, and one coordinate line for each atom:

```text
5
example structure
U   0.000000   0.000000   0.000000
N   2.350000   0.000000   0.000000
N  -1.175000   2.035160   0.000000
N  -1.175000  -2.035160   0.000000
H   0.000000   0.000000   3.000000
```

For a counted XYZ, each block has its own atom count, comment line (possibly blank), and exactly that many coordinate rows. Blank lines between blocks are allowed. Single-structure tools load the first frame. An incomplete or malformed counted block reports its geometry and source line. The frame index retains preceding complete frames for explicit selection.

Headerless XYZ-like files are read as one geometry.

### Accepted coordinate-line forms

The XYZ parser accepts several common whitespace-separated formats.

#### Element and coordinates

```text
U  0.000000  0.000000  0.000000
```

interpreted as

```text
Element  X  Y  Z
```

#### Atom index, element, and coordinates

```text
1  U  0.000000  0.000000  0.000000
```

interpreted as

```text
Index  Element  X  Y  Z
```

#### Element, atomic number, and coordinates

```text
U  92  0.000000  0.000000  0.000000
```

interpreted as

```text
Element  AtomicNumber  X  Y  Z
```

#### Atom index, element, atomic number, and coordinates

```text
1  U  92  0.000000  0.000000  0.000000
```

interpreted as

```text
Index  Element  AtomicNumber  X  Y  Z
```

Only the element symbol and the three Cartesian coordinates are retained internally. Atom indices and atomic-number columns, when present, are not stored as part of the coordinate tuple.

For unlabeled five-column rows after removing any leading index, an integer matching the element's atomic number is interpreted as the atomic-number column. If X is an integer and a fifth column is an extra property, use a standard four-column row or declare the layout, for example `Properties=species:S:1:pos:R:3:charge:R:1`. A Properties declaration can place species (S:1) and Cartesian position (R:3) in any column order. Each row must match the declared widths. Unparseable lines are skipped only in headerless XYZ.

## ORCA output files

For `.out` and `.log` files, PCS Analyzer searches for ORCA Cartesian-coordinate sections with headers of the form

```text
CARTESIAN COORDINATES (ANGSTROEM)
```

or

```text
CARTESIAN COORDINATES (BOHR)
```

Coordinate rows are read as

```text
Element  X  Y  Z
```

until the coordinate block ends.

### Multiple coordinate blocks

ORCA calculations may contain several Cartesian-coordinate blocks, for example during a geometry optimization.

Geometry Navigator initially previews the last supported block. Select another row to inspect an earlier optimization step, or check several rows to load them together.

### Unit conversion

Coordinates reported by ORCA in Å are used directly.

Coordinates reported in Bohr are converted according to

\[
1\ \mathrm{Bohr}
=
0.529177210903\ \text{Å}.
\]

All structures therefore enter the main PCS Analyzer workflow in Å.

## VASP XDATCAR files

The **VASP trajectory** filter accepts the extensionless filename `XDATCAR`,
`XDATCAR.*` and `*.xdatcar`. The reader supports Direct configurations in a
fixed orthogonal cell with a positive scale.

## Internal processing

After parsing, supported structure formats are represented by the same internal atom list and pass through a common processing sequence.

```text
Input structure file
        ↓
Identify structure format
        ↓
Read XYZ, ORCA or XDATCAR coordinates for selected geometry
        ↓
Internal atom list: (element, x, y, z)
        ↓
Store original/raw coordinates
        ↓
Identify the selected paramagnetic centre
        ↓
Generate optional symmetry-averaged coordinates
        ↓
Translate working coordinates relative to the centre
        ↓
Apply coordinate-frame rotation
        ↓
Calculate geometrical quantities
        ↓
PCS analysis, fitting, and visualization
```

### Raw and original coordinates

Immediately after loading, PCS Analyzer stores the parsed coordinates as the original and raw structure representations.

The atom reference IDs initially correspond to the one-based order of atoms in the parsed structure:

```text
1, 2, 3, ...
```

The raw coordinates remain in the absolute coordinate frame of the input file.

### Paramagnetic-centre identification

The user-specified centre element is searched in the parsed atom list from the beginning of the structure.

The **first exact matching element label** is selected. Its original Cartesian coordinates are stored as the paramagnetic-centre position.

If no matching atom is found, structure initialization is stopped and an error is reported.

The raw structure itself is not permanently translated at this stage. Instead, the centre coordinate is subtracted when centre-relative working coordinates are required.

### Effective structure representation

If coordinate symmetry averaging is disabled, the effective structure is identical to the raw structure.

If symmetry averaging is enabled, PCS Analyzer creates a separate effective atom list while preserving the raw coordinates. The averaging procedure is described in [Symmetry Averaging](symmetry-averaging.md).

### Centre-relative coordinates

For geometrical PCS analysis, the paramagnetic-centre coordinate

\[
\mathbf r_\mathrm{M}
=
(x_\mathrm{M},y_\mathrm{M},z_\mathrm{M})
\]

is subtracted from each working coordinate,

\[
\mathbf r_i^{\,0}
=
\mathbf r_i-\mathbf r_\mathrm{M}.
\]

The selected centre therefore becomes the origin of the PCS coordinate system without modifying the stored raw structure.

### Coordinate-frame rotation

Centre-relative coordinates are then rotated according to the current coordinate-frame orientation.

The rotation implementation and coordinate conventions are described in [Coordinate Handling](coordinate-system.md).

### Geometrical quantities

The transformed coordinates are used to derive the geometrical quantities required by PCS analysis.

For a coordinate

\[
(x,y,z),
\]

the radial distance is

\[
r=\sqrt{x^2+y^2+z^2},
\]

and the polar angle relative to the \(z\)-axis is

\[
\theta=\cos^{-1}\left(\frac{z}{r}\right).
\]

When a rhombic contribution is evaluated, the azimuthal orientation in the \(xy\)-plane is additionally relevant.

These centre-relative geometrical quantities are subsequently used by the PCS calculation, fitting, diagnostics, and visualization routines.

## Parsing limitations

The structure loader is intentionally lightweight and geometry-oriented.

It does not reconstruct chemical connectivity from the input file during basic parsing, and it does not use bond-order or electronic-structure information from ORCA output as part of the structure representation.

Bond connectivity required by features such as symmetry averaging is inferred separately from Cartesian distances and covalent radii.

!!! note "Project files"

    PCS Analyzer project files (`.pcsp`) are application project containers rather than structure-file formats. They are handled separately from the structure loader described on this page.

    See [Projects and Persistence](../projects.md) for the embedded structure,
    restored analysis state, schema behavior, and recalculation performed when
    a project is opened.
