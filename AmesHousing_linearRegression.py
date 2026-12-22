# A mini project that used from Ames Housing dataset that can guess house price
# import the necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# Load the Ames Housing dataset
df = pd.read_csv(r"C:\Users\Payenda\Downloads\archive (6)\AmesHousing.csv")

# Clear our target column
target = "SalePrice"
selected_features = [
    "Gr Liv Area",
    "Total Bsmt SF",
    "1st Flr SF",
    "BsmtFin SF 1",
    "2nd Flr SF",
    "Garage Area",
    "Mas Vnr Area",
    "Bsmt Unf SF",
    "Wood Deck SF",
    "Lot Area",
    "Year Built",
    "Overall Qual",
    "Neighborhood"
] # After preprocessing I select the necessary features
# Remove rows where target is missing
df = df.dropna(subset=[target])

# Separate features and target
X = df[selected_features]
y = df[target]

# Identify numerical and categorical columns
categorical_columns = X.select_dtypes(
    include=["str"]
).columns

numerical_columns = X.select_dtypes(
    include=["number"]
).columns

# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# Create complete ML pipeline
clf = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
clf.fit(x_train, y_train)


# Evaluate model
score = clf.score(x_test, y_test)

print("Model trained successfully!")
print("R² Score:", score)
