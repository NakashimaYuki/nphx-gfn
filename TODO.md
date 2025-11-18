# TODO List

- [x] Card 01 – Repository scaffolding (pyproject, src/npx_gfn, CLI, utils, configs, tests)
- [x] Card 02 – Data preprocessing, context features, CSK mapping, and tests
- [x] Card 03 – Graph-MLM prior, training CLI, energy API, and tests
- [x] Card 04 – Statistical reference distribution with Dirichlet smoothing
- [x] Card 05 – Factorized environment, proposer, BRICS library, and rollout tests
- [x] Card 06 – Policy network, conditional SubTB trainer, utilities, configs, and smoke test
- [x] Card 07 – Reward components (prior alignment, NP-likeness, SA, composer) and tests
- [x] Card 08 – Offline trajectories, distillation trainer, and tests
- [x] Card 09 – Docking interface, PoseBusters checks, caching, and tests
- [x] Card 10 – Sampling CLI, evaluation dashboards, and tests

# Follow-up Tasks
- [x] F1 – Ensure SubTB metrics logger actually emits JSONL entries (invoke logger + regression)
- [x] F2 – Correct metrics valid/unique calculations (sanitize + canonical) and update tests
- [x] F3 – Logit-shaping fallback to reference global distribution for missing symbols
- [x] F4 – Torchgfn adapter: include per-site valid substitution masks (avoid invalid actions)
- [x] F5 – Standardize RDKit dependency handling (drop rdkit-pypi, pin via env.yml, document install)
- [x] F6 – Replace Chem.DataStructs Tanimoto import with rdkit.DataStructs (add regression)

# Immediate Action Items
- [ ] R1 – Run a 200-step SubTB training smoke with metrics logging enabled (outputs/metrics/tracer.jsonl)
- [ ] R2 – Generate the corresponding HTML board (outputs/viz/tracer.html) and verify contents
- [ ] R3 – Commit the current snapshot (all files tracked) to initialize git history
