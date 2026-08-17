import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from scipy.stats import randint, uniform

warnings.filterwarnings("ignore")

DATA_PATH = "kc_house_data.csv"

df = pd.read_csv(DATA_PATH)

print("\nORIGINAL DATASET SHAPE")
print(df.shape)

print("\nFIRST 10 ROWS")
print(df.head(10))

print("\nDATA INFORMATION")
print(df.info())

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nMISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

df.columns = df.columns.str.strip().str.lower()

df = df.drop_duplicates()

df = df.replace(
    ["", " ", "NA", "N/A", "na", "null", "None"],
    np.nan
)

if "date" in df.columns:
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

if "id" in df.columns:
    df = df.drop(columns=["id"])

numeric_columns = [
    "price",
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "zipcode",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

for column in df.select_dtypes(
    include=["int64", "float64"]
).columns:

    if column != "price":
        df[column] = df[column].fillna(
            df[column].median()
        )

df["yr_renovated"] = df["yr_renovated"].fillna(0)

df = df.dropna(subset=["price"])

if "date" in df.columns:
    df["sale_year"] = df["date"].dt.year
    df["sale_month"] = df["date"].dt.month
    df = df.drop(columns=["date"])

current_year = df["sale_year"].max()

df["house_age"] = (
    current_year - df["yr_built"]
).clip(lower=0)

df["was_renovated"] = (
    df["yr_renovated"] > 0
).astype(int)

df["years_since_renovation"] = np.where(
    df["yr_renovated"] > 0,
    current_year - df["yr_renovated"],
    0
)

df["total_sqft"] = (
    df["sqft_living"]
    + df["sqft_basement"]
)

df["total_rooms"] = (
    df["bedrooms"]
    + df["bathrooms"]
)

df["price_per_sqft"] = (
    df["price"]
    / (df["sqft_living"] + 1)
)

df["living_lot_ratio"] = (
    df["sqft_living"]
    / (df["sqft_lot"] + 1)
)

df["bedrooms_per_bathroom"] = (
    df["bedrooms"]
    / (df["bathrooms"] + 1)
)

df["location_score"] = (
    df["view"]
    + df["waterfront"] * 5
    + df["grade"] / 2
)

for column in [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "sqft_living15",
    "sqft_lot15"
]:

    if column in df.columns:

        q1 = df[column].quantile(0.01)
        q99 = df[column].quantile(0.99)

        df[column] = df[column].clip(
            lower=q1,
            upper=q99
        )

df.to_csv(
    "cleaned_house_data.csv",
    index=False
)

print("\nCLEANED DATASET SHAPE")
print(df.shape)

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

print("\nDUPLICATES AFTER CLEANING")
print(df.duplicated().sum())

plt.figure(figsize=(9, 6))

sns.histplot(
    df["price"],
    bins=50,
    kde=True
)

plt.title("House Price Distribution")
plt.xlabel("Price")
plt.ylabel("Number of Houses")
plt.show()

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df.sample(
        min(5000, len(df)),
        random_state=42
    ),
    x="sqft_living",
    y="price",
    alpha=0.4
)

plt.title("Living Area vs House Price")
plt.xlabel("Living Area")
plt.ylabel("Price")
plt.show()

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="bedrooms",
    y="price"
)

plt.title("Bedrooms vs House Price")
plt.xlabel("Bedrooms")
plt.ylabel("Price")
plt.show()

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df.sample(
        min(5000, len(df)),
        random_state=42
    ),
    x="grade",
    y="price",
    alpha=0.4
)

plt.title("House Grade vs Price")
plt.xlabel("Grade")
plt.ylabel("Price")
plt.show()

plt.figure(figsize=(10, 8))

correlation = df.select_dtypes(
    include=np.number
).corr()

sns.heatmap(
    correlation,
    annot=False,
    cmap="coolwarm"
)

plt.title("Feature Correlation Matrix")
plt.show()

X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

numeric_features = X.select_dtypes(
    include=np.number
).columns

preprocessor = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(
        alpha=10
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        loss="huber",
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
}

results = []

trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            model
        )
    ])

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    by="R2 Score",
    ascending=False
)

print("\nMODEL COMPARISON")
print(
    results_df.to_string(
        index=False
    )
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="R2 Score",
    y="Model"
)

plt.title(
    "Model R2 Score Comparison"
)

plt.xlabel("R2 Score")
plt.ylabel("Model")

plt.show()

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[
    best_model_name
]

print("\nBEST MODEL")
print(best_model_name)

best_predictions = best_model.predict(
    X_test
)

best_mae = mean_absolute_error(
    y_test,
    best_predictions
)

best_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        best_predictions
    )
)

best_r2 = r2_score(
    y_test,
    best_predictions
)

print("\nBEST MODEL RESULTS")

print(
    "MAE:",
    round(best_mae, 2)
)

print(
    "RMSE:",
    round(best_rmse, 2)
)

print(
    "R2 Score:",
    round(best_r2, 4)
)

cv_scores = cross_val_score(
    best_model,
    X,
    y,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

print("\n5-FOLD CROSS VALIDATION")

print(cv_scores)

print(
    "\nMEAN CROSS VALIDATION R2:",
    round(
        cv_scores.mean(),
        4
    )
)

if best_model_name == "Random Forest":

    parameter_grid = {
        "model__n_estimators": [
            200,
            300,
            500
        ],

        "model__max_depth": [
            12,
            16,
            20,
            None
        ],

        "model__min_samples_split": [
            2,
            5,
            10
        ],

        "model__min_samples_leaf": [
            1,
            2,
            4
        ]
    }

    search = RandomizedSearchCV(
        best_model,
        parameter_grid,
        n_iter=15,
        cv=3,
        scoring="r2",
        random_state=42,
        n_jobs=-1
    )

    search.fit(
        X_train,
        y_train
    )

    best_model = search.best_estimator_

    print(
        "\nBEST RANDOM FOREST PARAMETERS"
    )

    print(
        search.best_params_
    )

    tuned_predictions = best_model.predict(
        X_test
    )

    tuned_mae = mean_absolute_error(
        y_test,
        tuned_predictions
    )

    tuned_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            tuned_predictions
        )
    )

    tuned_r2 = r2_score(
        y_test,
        tuned_predictions
    )

    print(
        "\nTUNED MODEL MAE:",
        round(tuned_mae, 2)
    )

    print(
        "TUNED MODEL RMSE:",
        round(tuned_rmse, 2)
    )

    print(
        "TUNED MODEL R2:",
        round(tuned_r2, 4)
    )

plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.4
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.title(
    "Actual vs Predicted House Prices"
)

plt.plot(
    [
        y_test.min(),
        y_test.max()
    ],
    [
        y_test.min(),
        y_test.max()
    ],
    linestyle="--"
)

plt.show()

residuals = (
    y_test - best_predictions
)

plt.figure(figsize=(9, 6))

sns.histplot(
    residuals,
    bins=50,
    kde=True
)

plt.title(
    "Prediction Residual Distribution"
)

plt.xlabel("Residual")
plt.ylabel("Frequency")

plt.show()

joblib.dump(
    best_model,
    "house_price_model.pkl"
)

print(
    "\nMODEL SAVED AS house_price_model.pkl"
)

def predict_house(
    bedrooms,
    bathrooms,
    sqft_living,
    sqft_lot,
    floors,
    waterfront,
    view,
    condition,
    grade,
    sqft_above,
    sqft_basement,
    yr_built,
    yr_renovated,
    zipcode,
    lat,
    long,
    sqft_living15,
    sqft_lot15
):

    current_year = df["sale_year"].max()

    house_age = max(
        current_year - yr_built,
        0
    )

    was_renovated = int(
        yr_renovated > 0
    )

    years_since_renovation = (
        current_year - yr_renovated
        if yr_renovated > 0
        else 0
    )

    total_sqft = (
        sqft_living +
        sqft_basement
    )

    total_rooms = (
        bedrooms +
        bathrooms
    )

    living_lot_ratio = (
        sqft_living /
        (sqft_lot + 1)
    )

    bedrooms_per_bathroom = (
        bedrooms /
        (bathrooms + 1)
    )

    location_score = (
        view +
        waterfront * 5 +
        grade / 2
    )

    sale_year = current_year
    sale_month = 6

    data = pd.DataFrame([{
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "grade": grade,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "yr_built": yr_built,
        "yr_renovated": yr_renovated,
        "zipcode": zipcode,
        "lat": lat,
        "long": long,
        "sqft_living15": sqft_living15,
        "sqft_lot15": sqft_lot15,
        "sale_year": sale_year,
        "sale_month": sale_month,
        "house_age": house_age,
        "was_renovated": was_renovated,
        "years_since_renovation": years_since_renovation,
        "total_sqft": total_sqft,
        "total_rooms": total_rooms,
        "living_lot_ratio": living_lot_ratio,
        "bedrooms_per_bathroom": bedrooms_per_bathroom,
        "location_score": location_score
    }])

    prediction = best_model.predict(
        data
    )[0]

    print(
        "\nPREDICTED HOUSE PRICE:"
    )

    print(
        "$",
        round(
            prediction,
            2
        )
    )

    return prediction

predict_house(
    bedrooms=4,
    bathrooms=2.5,
    sqft_living=2400,
    sqft_lot=5000,
    floors=2,
    waterfront=0,
    view=2,
    condition=4,
    grade=8,
    sqft_above=1900,
    sqft_basement=500,
    yr_built=2005,
    yr_renovated=0,
    zipcode=98052,
    lat=47.67,
    long=-122.12,
    sqft_living15=2300,
    sqft_lot15=4800
)

print(
    "\nHOUSE PRICE PREDICTION PROJECT COMPLETED"
)
