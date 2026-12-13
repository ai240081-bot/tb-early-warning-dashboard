TB EARLY WARNING & PREDICTIVE ANALYTICS SYSTEM — MALAYSIA
Pink / Groovy-inspired Streamlit application for BIT34503.

DASHBOARD PAGES
1. Executive Overview
   - Executive KPI cards: active geography, latest reported TB cases where supplied,
     historical incidence baseline, retrospective high-risk share.
   - Longitudinal TB fever chart with a project-defined statistical warning line.
   - Latest-year state comparison.
   - Population-density and household-context diagnostic scatter plots.
   - Diagnostic and prescriptive alert panel.
2. Historical & Diagnostic
   - Historical trend and threshold chart.
   - State ranking.
   - Pearson correlation heatmap.
   - Downloadable data explorer.
3. Predictive & Prescriptive
   - Dynamic model-probability risk gauge with Green / Amber / Red bands.
   - State and year risk selection.
   - Risk distribution and alert sensitivity control.
   - Confusion matrix, ROC curve, ROC-AUC, accuracy, precision, recall and F1.
   - Prescriptive action guidance and risk records.
4. Methodology & Poster
   - Ingestion -> Preprocessing -> EDA -> ML Modelling -> Decision Support flowchart.
   - Technical software stack.
   - Poster submission checklist matching the coursework brief.
   - Public dashboard URL input and QR code generation after deployment.
   - Data source definitions and limitations.

INTERACTIVE CONTROLS
- State multi-select filter.
- Year-range slider.
- Alert-sensitivity probability slider.
- Risk gauge state and assessment-year selectors.
- Historical ranking-year selector.

FILES INCLUDED
- app.py
- TB_Population_Merged_Audited_2016_2025.csv
- TB_Prescriptive_Risk_Alerts_2022_2024.csv
- hh_lq_state.csv
- requirements.txt

RUN LOCALLY
1. Install Python 3.10 or later.
2. Extract this ZIP folder.
3. Open Command Prompt / Terminal in the extracted folder.
4. Run: pip install -r requirements.txt
5. Run: streamlit run app.py
6. Open the local URL shown in the terminal (usually http://localhost:8501).

PUBLISH ONLINE
1. Create a GitHub repository.
2. Upload all files in this folder to the repository root.
3. Sign in to Streamlit Community Cloud and create an app from that repository.
4. Select app.py as the main file and deploy.
5. Copy the public URL into the Methodology & Poster page to generate a QR code.

IMPORTANT DATA NOTES
- TB case counts are supplied for 2025 only in the merged dataset; other years are not filled with invented case counts.
- Historical coverage is unbalanced: 14 geographical units for 2016-2022 and 15 for 2023-2025.
- Population density for 2016-2020 is calculated using 2025 land area; 2021-2025 uses published DOSM density.
- Average household size is an exploratory estimate (population / households), not a direct overcrowding measure.
- Risk predictions are retrospective held-out test predictions for 2022-2024, not live forecasts.
- Risk bands are project-defined display categories, not official KKM outbreak thresholds.
- The classification threshold of 78.32 per 100,000 is a training-set percentile threshold, not an official clinical threshold.
- The 42-record test set is small; performance metrics require further validation before operational use.
- The annual dataset does not support weekly outbreak forecasting.
- This is an academic decision-support prototype, not a clinical or official KKM surveillance system.
