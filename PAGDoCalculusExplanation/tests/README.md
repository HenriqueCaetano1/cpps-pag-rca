# Test notebooks

This folder groups the interactive notebooks used to test and illustrate the
main explainability workflows in `PAGDoCalculusExplanation`.

## Layout

- `01_...` to `09_...`: copied/adapted playground notebooks for static,
  temporal, mixed, nonlinear, public-dataset, and paper-style cases.
- `test_pag_gci_step_by_step.ipynb`: step-by-step notebook for inspecting the
  GCI pipeline, including the CIDP expression and the probability terms used in
  the final computation.
- `test_hclc_pag_latent_consistency.ipynb`: HCLC/PAG consistency notebook for
  comparing observed PAG-based explanations against latent-DAG outputs.
- `modules/`: helper modules and notebook generators used by the notebooks in
  this folder.

## How to use

Open the notebooks from this `tests` folder and run them from top to bottom.
The copied notebooks were adjusted so that:

- `PROJECT_ROOT` resolves correctly when the notebook is executed from
  `PAGDoCalculusExplanation/tests`
- helper imports come from `tests/modules`
- generated outputs stay under the local testing workflow instead of depending
  on the old top-level notebook locations

## Notes

- Some notebooks depend on optional external environments or datasets, such as
  the HCLC R stack.
- The helper modules here are copied/adapted versions intended to keep the test
  workflow self-contained for someone evaluating the package.
