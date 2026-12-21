# Week 3: Data Visualization and Reporting

Builds on the Week 1 cleaned data (`cleaned_hr_data.csv`) and the Week 2 statistical analysis.

| File | What it is |
|---|---|
| `hr_dashboard.html` | Interactive dashboard. Double-click to open in any browser; works offline. Filters: department, location, gender, status, data-quality toggle. |
| `HR_Insights_Report.pdf` | 14-page report: design rationale, metric glossary, visual-by-visual insights, recommendations, limitations. |
| `charts/` | The 8 static charts used in the report. |
| `source/prep.py`, `source/template.html` | Code that builds the charts, the anonymised dashboard data and the dashboard. |

Privacy: names, emails, phone numbers and birth dates are not included in the dashboard file.

To rebuild: place `cleaned_hr_data.csv` where `prep.py` expects it (edit the `SRC` path), run `python prep.py`, then inline Chart.js and `data.json` into `template.html`.
