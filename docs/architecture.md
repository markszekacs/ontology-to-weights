# Architecture and verification

The canonical signature provides independent inputs to the two compilers. ABox membership is stored as a sparse set of ground atoms. For each well-typed ground rule (m), the TBox compiler stores body atom indices conceptually corresponding to a sparse binary row of B, the head corresponding to a sparse column of H, and k = body cardinality. The executable representation uses atom tuples rather than materializing dense matrices. The worklist counts satisfied premises and activates heads, which is equivalent to monotone threshold closure of a finite positive Horn theory.

Relational execution builds forward and inverse indexes, computes set-valued path composition, and counts unique endpoints. It indexes per snapshot, not an incremental CSR overlay; this release does not claim the paper's CSR timing measurements. Rule and fact updates preserve the unchanged module's identity. Recomputing closure after deletion avoids stale derived facts.

The test suite includes independently calculated transitive closure over random small typed graphs, inverse traversal, edit locality, immutable history, schema/patch rejection, duplicate premise handling, empty-body rules, CLI round trip, and synthetic feature-level residual calibration. The public package is a new portable reference implementation, not a full reproduction of the private benchmark runtime.
