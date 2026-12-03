# QOBLIB portfolio test fixtures

Test data for the QOBLIB portfolio problem (06-portfolio, instance
`a010_t10_orig_b004`) from the
[Quantum Optimization Benchmarking Library (QOBLIB)](https://github.com/ZIB-AOPT/QOBLIB).
QOBLIB problem instances and data are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see `LICENSE.data`
in the QOBLIB repository).

| File | Source | Changes |
| --- | --- | --- |
| `bqp_a010_t10_orig_b004_l1e-6.lp.xz`, `bqp_a010_t10_orig_b004_l1e-4.lp.xz`, `bqp_a010_t10_orig_b004_l1e-3.lp.xz`, `bqp_a010_t10_orig_b004_l1e-2.lp.xz` | QOBLIB `06-portfolio/models/binary_quadratic_programming/lp_files/a010_t10_orig_b004/` | None |
| `gurobi_a010_l1e4.mst.gz`, `gurobi_a010_l1e3.mst.gz`, `gurobi_a010_l1e2.mst.gz` | QOBLIB `06-portfolio/submissions/20250819_MIP_Schicker/po_a010_t10_orig/po_a010_t10_orig_b004_l1e-{4,3,2}/po_a010_t10_orig_b004_l1e-{4,3,2}_solution.sol` (Gurobi 12.0.1 baseline) | Converted from holdings per period and asset to a CPLEX MIP start that sets every variable of the LP of the same lambda, then gzipped |
| `cplex_a010_l1e3_inc_-8397.mst.gz` | Solution of `bqp_a010_t10_orig_b004_l1e-3` found with CPLEX (objective -8397) | Gzipped CPLEX MIP start |
