## Compiler v5–v10 Development Checkpoints

The files in [`checkpoints/v5-v10`](https://github.com/Karthi5672001/Compiler-Parallelism-Experimentation/tree/main/checkpoints/v5-v10) preserve the iterative development of the semantic-leases prototype. Each checkpoint introduces a distinct change to the execution-permission, validation or scheduling model.

| Version | Main development |
|---|---|
| **V5** | Introduced explicit semantic requirements, runtime certificates and scoped execution leases. |
| **V5.1** | Added adversarial certificate validation, lease expiration and revocation. |
| **V5.2** | Added concurrent-mutation handling and modelled heterogeneous components. |
| **V5.3** | Integrated an LLVM pass that recognises indirect-update loops and emits runtime requirements. |
| **V5.4** | Added LLVM regression tests and evaluation across different conflict densities. |
| **V5.5** | Added dense staging and cost-aware selection between authorised execution mechanisms. |
| **V5.6** | Strengthened the experimental methodology, baseline comparisons and statistical reporting. |
| **V5.7** | Parallelised certificate validation using an O(n) bitmap-based validator. |
| **V5.8** | Parallelised evidence evaluation and refined the execution-cost estimator. |
| **V5.9** | Added O(1) lease lookup, certificate reuse, sparse workloads, parallel staged reduction and batched parallel regions. |
| **V5.10** | Refactored global state and duplicated accounting into explicit parameters and shared functions, with no intended behavioural change. |

These checkpoints are retained to make the development process reproducible and to distinguish conceptual changes, correctness improvements and performance optimisations. The later modular implementation supersedes these single-file prototypes as the current supported version.
