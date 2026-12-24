import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

clean_laps = pd.read_csv(r"C:\Users\devan\Desktop\F1-Tyre-Strategy\data\processed\clean_laps.csv")

head = clean_laps.head(5)

col = clean_laps.columns

info = clean_laps.info()

check_null = clean_laps.isnull()

cnt_compound = clean_laps['compound'].value_counts()

cnt_driver_laps = clean_laps['driver_number'].value_counts()

correlation = clean_laps[['lap_number', 'tyre_age', 'lap_duration']].corr()

avg_time = clean_laps.groupby('driver_number')['lap_duration'].mean()

# ==========================================
# FEATURE ENGINEERING
# ==========================================

# 1. Average lap time by tyre compound
compound_avg = clean_laps.groupby("compound")["lap_duration"].mean()

print("\nAverage lap time by compound:")
print(compound_avg)


# 2. Prepare categorical features
categorical_data = pd.get_dummies(
    clean_laps[["compound", "driver_number"]],
    columns=["compound", "driver_number"],
    drop_first=True,
    dtype=int
)

print("\nCategorical features:")
print(categorical_data.head())


# 3. Select input features and target
X = clean_laps[["lap_number", "tyre_age"]].join(categorical_data)

y = clean_laps["lap_duration"]

print("\nInput features shape:", X.shape)
print("Target shape:", y.shape)


# 4. Check feature relationships by compound
compound_analysis = clean_laps.groupby("compound").agg(
    average_lap_time=("lap_duration", "mean"),
    average_tyre_age=("tyre_age", "mean"),
    lap_records=("lap_duration", "count")
)

print("\nFeature relationships by compound:")
print(compound_analysis)


# 5. Validate final ML dataset
print("\nDataset validation:")
print("Missing values in X:", X.isnull().sum().sum())
print("Missing values in y:", y.isnull().sum())
print("Input dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

print(check_null.sum())
print(cnt_compound)
print(cnt_driver_laps)
print(correlation)
print(avg_time)

print(clean_laps.head())
print("Input features (X):")
print(X.head())
print("Input features (Y):")
print(y.head())

unique_laps = sorted(clean_laps["lap_number"].unique())

len_unique_laps = len(unique_laps)
split_index = int(len_unique_laps * 0.8)

split_laps = unique_laps[split_index]

train_mask = clean_laps["lap_number"] < split_laps
test_mask = clean_laps["lap_number"] >= split_laps

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print(X_train.shape)
print(X_test.shape)

print("Training lap range:",
      clean_laps.loc[train_mask, "lap_number"].min(),
      "to",
      clean_laps.loc[train_mask, "lap_number"].max())

print("Testing lap range:",
      clean_laps.loc[test_mask, "lap_number"].min(),
      "to",
      clean_laps.loc[test_mask, "lap_number"].max())

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nActual lap times:")
print(y_test.head())

print("\nPredicted lap times:")
print(y_pred[:5])

print("\nModel Performance:")

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R-squared:", r2)

# ==========================================
# REGRESSION COEFFICIENT ANALYSIS
# ==========================================

# Get feature names and their coefficients
coefficients = pd.Series(
    model.coef_,
    index=X_train.columns
)

print("\nRegression Coefficients:")

print("\nLap Number Coefficient:")
print(coefficients["lap_number"])

print("\nTyre Age Coefficient:")
print(coefficients["tyre_age"])

# ==========================================
# TRAINING DATA BY TYRE COMPOUND
# ==========================================

# Select compound values from training data
train_compounds = clean_laps.loc[train_mask, "compound"]

# Count records for each compound
compound_counts = train_compounds.value_counts()

print("\nTraining records by tyre compound:")
print(compound_counts)

# ==========================================
# PREPARE SEPARATE COMPOUND DATASETS
# ==========================================

# 1. Identify training records for each compound
hard_train_mask = train_mask & (clean_laps["compound"] == "HARD")
soft_train_mask = train_mask & (clean_laps["compound"] == "SOFT")

# 2. Remove compound dummy column
# Each separate dataset contains only one compound
X_compound = X.drop(columns=["compound_SOFT"])

# 3. Prepare HARD training data
X_train_hard = X_compound.loc[hard_train_mask]
y_train_hard = y.loc[hard_train_mask]

# 4. Prepare SOFT training data
X_train_soft = X_compound.loc[soft_train_mask]
y_train_soft = y.loc[soft_train_mask]

# 5. Display dataset information
print("\nHARD training data:", X_train_hard.shape)
print("HARD target data:", y_train_hard.shape)

print("\nSOFT training data:", X_train_soft.shape)
print("SOFT target data:", y_train_soft.shape)

# ==========================================
# HARD TYRE REGRESSION MODEL
# ==========================================

# Create the HARD regression model
hard_model = LinearRegression()

# Train the model
hard_model.fit(X_train_hard, y_train_hard)

print("\nHARD tyre regression model trained successfully!")

# ==========================================
# SOFT TYRE REGRESSION MODEL
# ==========================================

# Create the SOFT regression model
soft_model = LinearRegression()

# Train the model
soft_model.fit(X_train_soft, y_train_soft)

print("\nSOFT tyre regression model trained successfully!")

# ==========================================
# PREPARE COMPOUND-SPECIFIC TEST DATA
# ==========================================

# Identify testing records for each compound
hard_test_mask = test_mask & (clean_laps["compound"] == "HARD")
soft_test_mask = test_mask & (clean_laps["compound"] == "SOFT")

# Remove the compound indicator column
X_test_compound = X_test.drop(columns=["compound_SOFT"])

# Prepare HARD testing data
X_test_hard = X_test_compound.loc[hard_test_mask]
y_test_hard = y.loc[hard_test_mask]

# Prepare SOFT testing data
X_test_soft = X_test_compound.loc[soft_test_mask]
y_test_soft = y.loc[soft_test_mask]

# Display dataset sizes
print("\nHARD testing data:", X_test_hard.shape)
print("HARD actual lap times:", y_test_hard.shape)

print("\nSOFT testing data:", X_test_soft.shape)
print("SOFT actual lap times:", y_test_soft.shape)

# ==========================================
# PREDICT LAP TIMES BY COMPOUND
# ==========================================

# Predict HARD tyre lap times
hard_predictions = hard_model.predict(X_test_hard)

# Predict SOFT tyre lap times
soft_predictions = soft_model.predict(X_test_soft)

print("\nHARD tyre predictions:")
print(hard_predictions[:5])

print("\nSOFT tyre predictions:")
print(soft_predictions[:5])

# ==========================================
# EVALUATE HARD AND SOFT MODELS
# ==========================================

# HARD tyre evaluation
hard_mae = mean_absolute_error(y_test_hard, hard_predictions)
hard_mse = mean_squared_error(y_test_hard, hard_predictions)
hard_rmse = hard_mse ** 0.5
hard_r2 = r2_score(y_test_hard, hard_predictions)

# SOFT tyre evaluation
soft_mae = mean_absolute_error(y_test_soft, soft_predictions)
soft_mse = mean_squared_error(y_test_soft, soft_predictions)
soft_rmse = soft_mse ** 0.5
soft_r2 = r2_score(y_test_soft, soft_predictions)

# Display results
print("\n========== HARD TYRE MODEL ==========")
print("MAE:", hard_mae)
print("MSE:", hard_mse)
print("RMSE:", hard_rmse)
print("R2 Score:", hard_r2)

print("\n========== SOFT TYRE MODEL ==========")
print("MAE:", soft_mae)
print("MSE:", soft_mse)
print("RMSE:", soft_rmse)
print("R2 Score:", soft_r2)

# ==========================================
# COMPARE TYRE DEGRADATION COEFFICIENTS
# ==========================================

# Extract HARD model coefficients
hard_coefficients = pd.Series(
    hard_model.coef_,
    index=X_train_hard.columns
)

# Extract SOFT model coefficients
soft_coefficients = pd.Series(
    soft_model.coef_,
    index=X_train_soft.columns
)

# Compare important coefficients
degradation_comparison = pd.DataFrame({
    "HARD": hard_coefficients[["lap_number", "tyre_age"]],
    "SOFT": soft_coefficients[["lap_number", "tyre_age"]]
})

print("\nTyre Degradation Coefficient Comparison:")
print(degradation_comparison)

# ==========================================
# PREPARE TYRE DEGRADATION DATA
# ==========================================

# Group training data by compound and tyre age
degradation_data = (
    clean_laps.loc[train_mask]
    .groupby(["compound", "tyre_age"])["lap_duration"]
    .mean()
    .reset_index()
)

print("\nTyre Degradation Data:")
print(degradation_data.head(10))

# ==========================================
# TYRE DEGRADATION VISUALIZATION
# ==========================================

# Separate HARD and SOFT data
hard_degradation = degradation_data[
    degradation_data["compound"] == "HARD"
]

soft_degradation = degradation_data[
    degradation_data["compound"] == "SOFT"
]

# Create the graph
plt.figure(figsize=(10, 6))

# Plot HARD tyres
plt.plot(
    hard_degradation["tyre_age"],
    hard_degradation["lap_duration"],
    marker="o",
    label="HARD Tyres"
)

# Plot SOFT tyres
plt.plot(
    soft_degradation["tyre_age"],
    soft_degradation["lap_duration"],
    marker="o",
    label="SOFT Tyres"
)

# Add graph information
plt.title("Tyre Degradation: HARD vs SOFT")
plt.xlabel("Tyre Age (Laps)")
plt.ylabel("Average Lap Time (Seconds)")

plt.legend()
plt.grid(True)
plt.tight_layout()

# Display graph
#plt.show()

# Count observations for each compound and tyre age
degradation_counts = (
    clean_laps.loc[train_mask]
    .groupby(["compound", "tyre_age"])
    .size()
    .reset_index(name="lap_count")
)

print("\nObservations by tyre age:")
print(degradation_counts)


# ==========================================
# INSPECT PIT-STOP DATA
# ==========================================

# Load saved pit-stop records
pit_df = pd.read_csv("data/raw/pit_stops.csv")

# Display dataset information
print("\nPit-stop dataset shape:")
print(pit_df.shape)

print("\nPit-stop columns:")
print(pit_df.columns.tolist())

print("\nFirst five pit-stop records:")
print(pit_df.head())

# Check missing pit-stop duration values
print("\nPit-stop duration availability:")

print(pit_df[
    ["lane_duration", "stop_duration", "pit_duration"]
].isnull().sum())

print("\nPit-lane duration statistics:")
print(pit_df["lane_duration"].describe())