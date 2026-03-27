# Book DNA Analytics Dashboard

Multi-page Streamlit dashboard for data-driven decision making.

## Deploy on Streamlit Cloud

1. Extract the zip — you get this structure in your folder:
   ```
   app.py
   generate_data.py
   utils.py
   requirements.txt
   book_dna_data.csv
   README.md
   pages/
     1_Descriptive.py
     2_Clustering.py
     3_ARM.py
     4_Predictive.py
     5_Prescriptive_Upload.py
   ```

2. Upload ALL files to GitHub (drag-and-drop the entire folder).
   The `pages/` subfolder must be kept — Streamlit requires it.

3. Go to share.streamlit.io → New app → select your repo → Main file: `app.py` → Deploy.

## Run locally

```bash
pip install -r requirements.txt
python generate_data.py   # run once to create book_dna_data.csv
streamlit run app.py
```

## Features

- Descriptive: Demographics, Van Westendorp PSM, product heatmap, reading habits
- Clustering: K-Means, Elbow chart, Silhouette scores, PCA, OCEAN radar, persona cards
- ARM: Apriori with Support, Confidence, Lift — scatter, bar, heatmap, business rules
- Predictive: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix,
  Feature Importance, Decision Tree rules, Regression (R², RMSE), Live predict
- Prescriptive: Discount engine, bundle recommender, churn flags, focus customer,
  CSV upload with auto DNA-segment + buy-intent + spend prediction per row
