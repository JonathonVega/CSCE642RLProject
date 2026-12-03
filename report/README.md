# Report draft

This is the editable LaTeX draft for author review. Title and author information are intentionally omitted. The YouTube URL is pending.

## Open in Overleaf

Upload `report_overleaf.zip` as a new Overleaf project. Select `main.tex` as the main document and use pdfLaTeX. Overleaf normally runs BibTeX automatically. The draft uses standard packages including natbib and PGFPlots. No shell escape or external image downloads are required.

For a local TeX installation, run from this folder:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The draft was compiled with bundled Tectonic on November 30, 2026. The 12-page main.pdf was rendered and visually checked, including tables, plots, and references. It remains an author-review draft; complete the checklist below before submission. The desktop editor preview may still encounter a local compiler-permission error; the exported PDF is available independently.

## Regenerate evidence and figures

From the repository root, run `python report/build_data.py`. This uses only the Python standard library. It reads existing summaries and validation curves; it never trains, evaluates, or selects models. It writes the generated TeX tables/plots and `evidence.json` with paths back to the source artifacts. The zip includes generated files, so the repository data are not required merely to compile the paper.

## Before submission

- Revise the prose in your own words and verify every technical claim. The course explicitly requires your own writing. The draft contains an AI-assistance disclosure consistent with the assistance used here; review it against your instructor's policy.
- Add the final title and authors. Keep private UIN/contribution material out of a public repository unless you intentionally want it public. Prepare each person's private contribution statement separately.
- Add the unlisted YouTube URL at the beginning. Check repository access from an account without your login.
- Confirm any page limit and conference template requirements. This draft uses a readable single-column article structure, not an official venue template.
- Connect named course readings explicitly once you provide the syllabus or reading list. Do not claim a cited paper was assigned unless confirmed.
- Confirm the partner's original hyperparameter rationale, any unrecorded trials, code copied/adapted from external sources, and hardware details. Initial settings are described as recorded baselines, not automatically as literature-recommended optima.
- Confirm installed Openplanet/game versions. The draft identifies these dependencies without inventing version numbers.
- Review the limitations: only three training seeds, validation-based selection, budget overshoot, unequal validation/tuning interactions, real-time hardware differences, and no held-out Trackmania map test.
- Keep the linear-output NEAT pilot and tuned DQN experiments separate from baseline results. Do not tune on final CarRacing test outcomes.
- Compile, inspect every page and figure, fix any overfull boxes or awkward float placement, proofread, and spell-check.

## Corrections to the earlier literature survey

The final artifacts supersede preliminary claims in the survey. In particular:

- NEAT did not have the highest final mean in every domain: PPO leads CartPole's final mean; NEAT leads the tested CarRacing configurations; DQN leads Trackmania.
- Final feature sizes are 4, 66, and 83, not 4, 14, and 77.
- Checkpoints are selected by fixed validation returns, not a rolling training-return average.
- PPO uses separate actor and critic networks, not a shared trunk.
- There are three independent training seeds per baseline cell. Repeated episode seeds are not independent training seeds.
- Trackmania used tmrl-train, not tmrl-test; no cross-map generalization result is reported.
- Only a saved CartPole random baseline is established here. Do not assert measured random baselines for all three environments.
- A proposal to study recurrent memory or continuous control is not a completed experiment.
- Keep conclusions about algorithm families narrower than results from these particular implementations and budgets.

## File contents

- `main.tex`: report prose and equations.
- `references.bib`: 15 research/software references cited in the draft.
- `generated_results.tex`: baseline test statistics across three seeds.
- `generated_figures.tex`: seed-level benchmark returns with mean and sample SD.
- `generated_accounting.tex`: actual training/validation interactions and wall times.
- `generated_hyperparameters.tex`: baseline DQN/PPO configurations.
- `generated_curves.tex`: individual seed validation curves.
- `evidence.json`: per-run source paths and results.
- `build_data.py`: deterministic data-to-TeX generator.

This draft has not been committed or pushed.
