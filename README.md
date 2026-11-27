# AI-Based Retail Product Demand Prediction System

**CUSIT — Programming for Artificial Intelligence | Fall 2026**  
**Student:** Sajjad Khan | **ID:** 17377  
**Course Coordinator:** Syed Muhammad Mohuddin

## Project purpose
A supervised-regression prototype that estimates daily recorded quantity for selected retail products from historical transaction data. It is intended only as decision support for a human stock planner.

## Important academic-integrity note
This ZIP is a project starter and working implementation package, not proof that all assignment work has been completed. You must run the notebook, verify the dataset terms, compare two candidate datasets, add at least five real related-work sources, complete team details, record actual metrics, capture genuine evidence and make real Git commits. Never fabricate results, screenshots, references, or contributions. Disclose AI assistance if required by course instructions.

## Folder structure
- `notebooks/` — end-to-end notebook
- `src/` — reusable cleaning, feature engineering, training and evaluation functions
- `tests/` — pytest edge-case tests
- `data/raw/` — put downloaded raw dataset here (not included)
- `reports/` — report draft, experiment/test/audit templates
- `presentation/` — slide deck draft
- `docs/` — proposal and viva/assignment guide
- `github/` — issue template
- `evidence/` — genuine screenshots and evidence

## Quick start (Google Colab)
1. Upload and extract this ZIP in Colab.
2. Open `notebooks/Retail_Demand_Prediction_Complete.ipynb`.
3. Run all cells from top to bottom.
4. If automatic dataset download fails, download the Online Retail XLSX from the official UCI dataset page and place it at `data/raw/Online_Retail.xlsx`.
5. Review the audit counts and four EDA plots.
6. Review the chronological split and three experiment metrics.
7. Save the executed notebook and actual output files.

## Quick start (local computer)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```
Open the notebook and run all cells. To run unit tests from the project root:
```bash
pytest -q
```

## Dataset
The notebook uses the UCI Online Retail dataset (official source and terms must be verified by the team):
https://archive.ics.uci.edu/dataset/352/online+retail  
Citation named by UCI: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5BW33.

**Mandatory:** the assignment requires comparing at least two candidate datasets. Fill `reports/dataset_comparison_template.csv` with actual facts and justify your selection. Verify the current licence/access conditions and record the access date. Do not assume the dataset is unrestricted.

## Method
- Clean missing required values, cancelled invoices, non-positive quantity/price and duplicates; report the actual counts.
- Aggregate transactions to daily product quantity for the top 10 products in the demo.
- Fill dates with no recorded transactions as zero for this prototype. This is only a modelling assumption and does not establish stock availability.
- Build calendar, lag-1, lag-7 and shifted rolling-mean features.
- One-hot encode product identifiers inside a scikit-learn preprocessing pipeline.
- Split chronologically: earlier dates train, later dates test.
- Compare Linear Regression, Random Forest (100 trees), and Random Forest (200 trees, max depth 12).
- Evaluate MAE, MSE, RMSE and R².

## Experiments
Three planned experiments are included. Document the actual settings, metrics, interpretation and decision in `reports/experiment_log.csv`. The best model is determined only after execution; no performance score is pre-filled.

## Required work still to complete
1. Team of 3–4 actual students; assign roles and record contributions.
2. Proposal approval and stakeholder confirmation.
3. Review at least 5 credible related-work sources.
4. Compare at least 2 datasets and complete dataset audit/data dictionary.
5. Verify dataset licence/access details and date.
6. Execute notebook; save output and charts.
7. Interpret all 4 Matplotlib EDA visualisations.
8. Record 3 experiments and valid metrics from actual run.
9. Execute at least 3 edge-case tests and document fixes.
10. Complete technical report (8–12 pages excluding references/appendices).
11. Complete 8–10 slides and 7–10 minute demo; all members speak.
12. Maintain shared GitHub workflow with issue/task tracking and at least 12 meaningful genuine commits across the team; each member contributes identifiable commits.
13. Complete contribution matrix and project meeting log.
14. Prepare every member for individual viva (5-minute question period follows presentation).

## Report structure required by assignment
Executive summary; problem/stakeholder/objectives/success criteria; at least 5 credible related-work sources; dataset source/data dictionary/audit/privacy/limitations; methodology; workflow/implementation/Python/Git; at least 3 experiments and metrics; results/error analysis/stakeholder value/limitations/bias/fairness/risks; conclusion/future work; references/repository/contribution matrix/appendices.

## Presentation
8–10 slides, 7–10 minutes plus 5 minutes Q&A. Cover problem/stakeholder, dataset quality and suitability, workflow/live demo, baseline and improved results, recommendation/limitations/future work, and team contributions/Git evidence. Every member must speak.

## Technical cautions
- Verify all feature values are numeric or encoded before model fitting.
- Lag/rolling features must use past values only.
- Fit preprocessing on training data only (the sklearn Pipeline does this).
- A random train/test split is inappropriate for this time-based forecasting task.
- R² can be negative on test data.
- Zero recorded sales do not prove the product was available.
- This is a classroom prototype, not a production-ready or guaranteed forecast.

## Marking rubric (10 marks)
Problem framing/research 1.0; dataset acquisition/audit 1.0; Python code quality/documentation 1.5; ML implementation/evaluation 2.0; experimentation/critical analysis 1.0; Git/version control/collaboration 1.0; report/presentation/demo 1.0; team contribution/project management 0.5; individual viva 1.0.
