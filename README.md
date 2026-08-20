# House Price Prediction Web App

A complete end-to-end machine learning project that predicts residential house prices using a Multiple Linear Regression model — from raw data to a deployed, interactive Flask web application.

**Live Demo:https://house-price-prediction-using-mlr-model.onrender.com** 

**GitHub Repo:https://github.com/BANDARURAJESH05/House-Price-Prediction-Using-MLR-Model** 


---

## About the Project

This project takes a raw housing dataset, cleans and transforms it, trains a regression model to predict prices, and wraps that model in a web app so anyone can enter property details and get an instant price estimate. It's built as a full pipeline, not just a notebook experiment — the same code that trains the model also powers the live prediction form.

---

## Complete Flow

```
 1. Raw Data (data.csv)
        │
        ▼
 2. Preprocessing (Development_Code.py)
      - split date into day / month / year
      - encode city and country as numbers
        │
        ▼
 3. Train/Test Split (80/20)
        │
        ▼
 4. Model Training (LinearRegression)
        │
        ▼
 5. Evaluation (R² accuracy + RMSE on train & test sets)
        │
        ▼
 6. Save Model (MLR.pkl via pickle)
        │
        ▼
 7. Flask App (app.py) loads MLR.pkl on startup
        │
        ▼
 8. User opens the web form (templates/index.html)
        │
        ▼
 9. User fills in property details and submits
        │
        ▼
10. Flask reads form values, feeds them to the model
        │
        ▼
11. Model returns predicted price
        │
        ▼
12. Price is displayed back on the same page
```

In short: **data → cleaning → training → saved model → web form → live prediction.**

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python |
| Data Handling | Pandas, NumPy |
| Machine Learning | scikit-learn (Linear Regression) |
| Backend | Flask |
| Model Storage | Pickle |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Gunicorn (Procfile) |

---

## Project Structure

```
├── data.csv                  # Raw housing dataset
├── Development_Code.py       # Full preprocessing + training pipeline
├── MLR.pkl                   # Trained model, saved with pickle
├── app.py                    # Flask app that serves predictions
├── templates/
│   └── index.html            # Web form users interact with
├── Procfile                  # Tells the host how to run the app (gunicorn)
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Dataset

`data.csv` contains historical house sale records with these raw columns:

`date, price, bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, view, condition, sqft_above, sqft_basement, yr_built, yr_renovated, city, country`

`price` is the target the model learns to predict; every other column is a feature.

---

## Model Training — Step by Step

All training logic lives inside one class, `HOUSE_PREDICTION`, in `Development_Code.py`. Each method handles one stage of the pipeline:

1. **`split_date()`**
   Converts the text `date` column into a real datetime, then pulls it apart into `day`, `month`, and `year` columns. Models can't use raw date strings, so this turns time into usable numeric features.

2. **`city_country_code()`**
   Machine learning models need numbers, not text — so each unique `city` name is mapped to an index (0, 1, 2, ...), and `country` is mapped the same way.

3. **`splitting_data()`**
   Separates the data into features (`X`) and the target (`y`, which is `price`), then splits both into training (80%) and testing (20%) sets — so the model can be evaluated on data it never saw during training.

4. **`training_data_model()`**
   Fits a `LinearRegression` model on the training data, learning the relationship between the features and price.

5. **`train_accuracy_loss()` / `test_accu_loss()`**
   Measures how well the model performs — R² score (how much of the price variation the model explains) and RMSE (average prediction error) — separately on train and test data, to check for overfitting.

6. **`pickle_file()`**
   Saves the trained model to `MLR.pkl` so it can be reloaded instantly by the web app without retraining.

Run the full pipeline:

```bash
python Development_Code.py
```

### Feature order (critical)

The model expects features in this exact order — the Flask app and HTML form are built to match it precisely:

```
bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront,
view, condition, sqft_above, sqft_basement, yr_built, yr_renovated,
city, country, day, month, year
```

---

## Running the Web App Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Make sure `MLR.pkl` is in the same folder as `app.py`.

3. Start the app:
   ```bash
   python app.py
   ```

4. Open `http://127.0.0.1:5000/` in your browser, fill in the form, and submit to see the predicted price.

---

## Deployment

The `Procfile` tells the host to run the app with Gunicorn:

```
web: gunicorn app:app
```

**Render:**
1. Push the repo to GitHub
2. Create a new Web Service on [render.com](https://render.com) and connect the repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`

Once deployed, add the live URL and repo link at the top of this README.

---

## Requirements

```
flask
numpy
pandas
scikit-learn
gunicorn
```

---

## Author

**Bandaru Rajesh**
