# Decisions log

Changes to the frozen scope (BLUEPRINT §2) and project-level defaults. Newest first.

## 2026-12-05: Study area narrowed to Uttarakhand only
- **Decided by:** Sam.
- **Why:** keep the data footprint to about 10 GB (estimate) on a laptop.
- **Consequences:** Experiment C tests transfer between Garhwal and Kumaon instead of between UK and HP. This is a weaker generalisation test because the divisions share a climate regime, and the paper must say so. The grid keeps a UK + HP master so HP can be added later (`hp` preset in `configs/base.yaml`) without changing cell ids.

## 2026-12-05: Storage rules
float16 dynamic channels, season days only in the cube, static layers stored once, cells beyond a 10 km buffer dropped, ERA5-Land downloaded Dec–Jun only.

## 2026-12-05: Defaults for open PRD questions (changeable)
MIT (code) + CC-BY-4.0 (docs); CPU for tabular, free Colab/Kaggle GPU for DL; geoBoundaries with a disclaimer; local Docker dashboard; journal paper.
