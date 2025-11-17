# Long-Range Goals Project

This project analyzes the decline of long-range goals in Europe's Top 5 leagues
using synthetic event data, machine learning and a Streamlit dashboard.

## Structure

- data/raw: original CSV data
- data/processed: cleaned data for ML
- streamlit_app: Streamlit dashboard (`app.py`)
- scripts: dataset generation, preprocessing, model training

## Quickstart

1. Create virtual environment and install requirements:

   ```bash
   cd streamlit_app
   pip install -r requirements.txt
   ```

2. Generate data (already done in the zip, but can be re-run):

   ```bash
   cd ../scripts
   python generate_dataset.py
   python preprocess_data.py
   python train_model.py
   ```

3. Run dashboard:

   ```bash
   cd ../streamlit_app
   streamlit run app.py
   ```
