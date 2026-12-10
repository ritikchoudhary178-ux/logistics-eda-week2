# Logistics EDA: Late Delivery in E-Commerce Shipments
Exploratory data analysis of 10,999 shipments using Pandas, Matplotlib, Seaborn and SciPy.

## Run
    pip install pandas numpy matplotlib seaborn scipy
    python logistics_eda.py

Put `Train.csv` ("E-Commerce Shipping Data", Kaggle, user prachi13) in the same folder. Figures are saved to `figures/`.

## Main findings
- 59.7% of shipments were late.
- All shipments with discount above 10 were late; 2-4 kg parcels were almost always late.
- Warehouse and shipment mode showed no meaningful effect.
- The file shows a block structure by ID, so findings need verification against source data.
