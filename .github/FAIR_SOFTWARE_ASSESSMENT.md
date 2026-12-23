# FAIR research software review (provisional)

This repository is a candidate for the optional
[research-software FAIR profile][fair-std].
**No FAIR certification or empirical/software qualification is claimed.**

## Required review items

* **Repository:** Public canonical source, release history, and support.
  Status: pending.
* **License and rights:** Apache-2.0 root `LICENSE` plus upstream `NOTICE`
  crediting `jzanetti/Syspop`; legacy rights verification pending Stage B.
* **Software registry:** Verify live registry entry and versioned identity.
  Status: pending.
* **Citation:** Verify authorship and `CITATION.cff` / DOI accuracy.
  Status: pending.
* **Quality checklist:** Confirm real CI, tests, security policy, and docs.
  Status: pending.
* **ARDC checklist:** Complete evidence-backed [ARDC review][ardc].
  Status: pending.
* **Reproducibility:** Independent fixtures, environment, commands, and
  exact receipts. Status: pending.

The `fair-software.yml` action measures five public repository signals using
immutable upstream commit `4c11146488125aa6e1531184eed51d781bcd5871` (0.2.1).
It is read-only and remains **advisory**. A completed run is a measurement,
not an evidence audit.

The action receives the public repository URL without a commit ref, so its
signals describe repository metadata observed at run time. Record the workflow
head and run URL separately from the assessed metadata revision. If the log
does not identify that revision, record it as unknown.

**Admission:** record exact workflow head, assessed source scope, hosted run,
and checks actually exercised; do not manufacture DOI, license, registry,
attribution, badges, or release status. Keep existing security, source-rights,
numerical-method, scientific, and Conductor gates untouched. Reuse existing
tools first, following [Ponytail][ponytail].

[fair-std]: https://github.com/edithatogo/repository-standards/blob/main/docs/fair-research-software-standard.md
[ardc]: https://github.com/ardc-fair-checklist/ardc-fair-checklist.github.io
[ponytail]: https://github.com/DietrichGebert/ponytail
