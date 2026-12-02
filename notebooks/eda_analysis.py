
# DECODELABS - DATA SCIENCE PROJECT 1
# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save plots without opening GUI windows
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.impute import KNNImputer
from scipy.stats import zscore


# 2. PROJECT SETUP

project_folder = Path(__file__).resolve().parents[1]

dataset_path = project_folder / "dataset" / "shopping_trends_updated.csv"

output_folder = project_folder / "output"
output_folder.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n========================================")
print("DECODELABS PROJECT 1")
print("ADVANCED EDA & FEATURE ENGINEERING")
print("========================================")


# 3. LOAD DATASET

df = pd.read_csv(dataset_path)

print("\nDATASET LOADED SUCCESSFULLY!")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nColumn Information:")
print(df.info())


# 4. DATA UNDERSTANDING

print("\n========== DATA UNDERSTANDING ==========")

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nStatistical Summary:")
print(df.describe())

print("\nUnique Values:")
print(df.nunique())


# 5. DATA QUALITY ANALYSIS

print("\n========== DATA QUALITY ANALYSIS ==========")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove duplicate records

df = df.drop_duplicates().copy()

# Save missing value report

missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values,
    "Missing Percentage": (
        df.isnull().mean().values * 100
    )
})

missing_report.to_csv(
    output_folder / "missing_values_report.csv",
    index=False
)


# 6. DESCRIPTIVE STATISTICS

print("\n========== DESCRIPTIVE STATISTICS ==========")

numeric_cols = [
    "Age",
    "Purchase Amount (USD)",
    "Review Rating",
    "Previous Purchases"
]

print("\nMean:")
print(df[numeric_cols].mean())

print("\nMedian:")
print(df[numeric_cols].median())

print("\nMode:")
print(df[numeric_cols].mode().iloc[0])

print("\nVariance:")
print(df[numeric_cols].var())

print("\nStandard Deviation:")
print(df[numeric_cols].std())

print("\nSkewness:")
print(df[numeric_cols].skew())

print("\nKurtosis:")
print(df[numeric_cols].kurt())

df[numeric_cols].describe().to_csv(
    output_folder / "descriptive_statistics.csv"
)


# 7. UNIVARIATE ANALYSIS

print("\n========== UNIVARIATE ANALYSIS ==========")

# Numerical columns

for col in numeric_cols:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=col,
        kde=True
    )

    plt.title(f"Distribution of {col}")

    plt.tight_layout()

    plt.savefig(
        output_folder / f"{col}_histogram.png"
    )

    plt.close()


# Categorical columns

categorical_cols = df.select_dtypes(
    include=["object", "category", "str"]
).columns

for col in categorical_cols:

    print(f"\nFrequency of {col}:")
    print(df[col].value_counts())

    # Limit categories for readable charts

    counts = df[col].value_counts().head(15)

    plt.figure(figsize=(10, 5))

    sns.barplot(
        x=counts.index.astype(str),
        y=counts.values
    )

    plt.title(f"Distribution of {col}")

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    plt.savefig(
        output_folder / f"{col}_distribution.png"
    )

    plt.close()


# 8. BIVARIATE ANALYSIS

print("\n========== BIVARIATE ANALYSIS ==========")

# Age vs Purchase Amount

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Age",
    y="Purchase Amount (USD)"
)

plt.title("Age vs Purchase Amount")

plt.tight_layout()

plt.savefig(output_folder / "age_vs_purchase.png")

plt.close()


# Category vs Purchase Amount

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Category",
    y="Purchase Amount (USD)"
)

plt.title("Category vs Purchase Amount")

plt.tight_layout()

plt.savefig(output_folder / "category_purchase.png")

plt.close()


# Gender vs Category

gender_category = pd.crosstab(
    df["Gender"],
    df["Category"]
)

print("\nGender vs Category:")
print(gender_category)

gender_category.to_csv(
    output_folder / "gender_category.csv"
)


# 9. MULTIVARIATE ANALYSIS

print("\n========== MULTIVARIATE ANALYSIS ==========")

correlation = df[numeric_cols].corr()

print("\nCorrelation Matrix:")
print(correlation)

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    output_folder / "correlation_heatmap.png"
)

plt.close()


# 10. DISTRIBUTION ANALYSIS

print("\n========== DISTRIBUTION ANALYSIS ==========")

for col in numeric_cols:

    print(f"\n{col}")

    print("Skewness:", df[col].skew())

    print("Kurtosis:", df[col].kurt())


# 11. MISSING VALUE IMPUTATION
# Mean / Median / KNN

print("\n========== MISSING VALUE IMPUTATION ==========")

# Keep original data for comparison

df_before_cleaning = df.copy()

# Select imputation methods for numerical columns.
# Choose mean, median, or knn for each column.

imputation_methods = {
    "Age": "median",
    "Purchase Amount (USD)": "mean",
    "Review Rating": "median",
    "Previous Purchases": "knn"
}

numeric_all = df.select_dtypes(
    include=np.number
).columns.tolist()

# Apply KNN only when numerical missing values exist

numeric_missing = df[numeric_all].isnull().sum().sum()

if numeric_missing > 0:

    knn_cols = [
        col for col in numeric_all
        if imputation_methods.get(col) == "knn"
    ]

    if knn_cols:

        imputer = KNNImputer(n_neighbors=5)

        imputed_values = pd.DataFrame(
            imputer.fit_transform(df[numeric_all]),
            columns=numeric_all,
            index=df.index
        )

        for col in knn_cols:

            missing_mask = df[col].isnull()

            df.loc[missing_mask, col] = (
                imputed_values.loc[missing_mask, col]
            )

    # Mean and Median imputation

    for col, method in imputation_methods.items():

        if col not in df.columns:
            continue

        if method == "mean" and df[col].isnull().any():

            df[col] = df[col].fillna(
                df[col].mean()
            )

        elif method == "median" and df[col].isnull().any():

            df[col] = df[col].fillna(
                df[col].median()
            )

else:

    print(
        "No numerical missing values found. "
        "Imputation was not required."
    )

# Categorical missing values: Mode imputation

categorical_cols = df.select_dtypes(
    include=["object", "category", "str"]
).columns

for col in categorical_cols:

    if df[col].isnull().any():

        mode_value = df[col].mode()

        if not mode_value.empty:

            df[col] = df[col].fillna(
                mode_value[0]
            )

print("\nMissing Values After Imputation:")
print(df.isnull().sum())


# 12. OUTLIER DETECTION USING IQR

print("\n========== IQR OUTLIER DETECTION ==========")

outlier_report = []

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)

    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR

    upper_bound = Q3 + 1.5 * IQR

    outliers = (
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    )

    outlier_report.append({
        "Column": col,
        "IQR_Outliers": int(outliers.sum()),
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound
    })

    print(f"\n{col}")

    print("Lower Bound:", lower_bound)

    print("Upper Bound:", upper_bound)

    print("Outliers:", outliers.sum())


# 13. NEUTRALIZE OUTLIERS USING IQR CAPPING

print("\n========== IQR OUTLIER TREATMENT ==========")

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)

    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR

    upper_bound = Q3 + 1.5 * IQR

    df[col] = df[col].clip(
        lower=lower_bound,
        upper=upper_bound
    )

print("\nIQR Outlier Capping Completed!")


# 14. Z-SCORE OUTLIER ANALYSIS

print("\n========== Z-SCORE ANALYSIS ==========")

zscore_report = []

for col in numeric_cols:

    scores = zscore(df[col], nan_policy="omit")

    outliers = np.abs(scores) > 3

    zscore_report.append({
        "Column": col,
        "ZScore_Outliers": int(outliers.sum())
    })

    print(f"\n{col}")

    print("Z-Score Outliers:", outliers.sum())

# IQR is used as the treatment method in this project.
# Z-Score is retained as an additional detection method.


# 15. FEATURE ENGINEERING

print("\n========== FEATURE ENGINEERING ==========")

# Feature 1: Age Group

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 18, 30, 45, 60, 100],
    labels=[
        "Teen",
        "Young Adult",
        "Adult",
        "Middle Age",
        "Senior"
    ],
    include_lowest=True
)


# Feature 2: Spending Category

df["Spending_Category"] = pd.cut(
    df["Purchase Amount (USD)"],
    bins=[-np.inf, 50, 100, np.inf],
    labels=[
        "Low Spending",
        "Medium Spending",
        "High Spending"
    ]
)


# Feature 3: Customer Purchase Experience

df["Customer_Experience"] = pd.cut(
    df["Previous Purchases"],
    bins=[-1, 5, 15, np.inf],
    labels=[
        "New Customer",
        "Regular Customer",
        "Experienced Customer"
    ]
)


# Feature 4: Promotion Usage

df["Promotion_Usage"] = np.where(
    (df["Discount Applied"].astype(str).str.lower() == "yes") |
    (df["Promo Code Used"].astype(str).str.lower() == "yes"),
    "Promotion Used",
    "No Promotion"
)


print("\nNew Features Created:")

print([
    "Age_Group",
    "Spending_Category",
    "Customer_Experience",
    "Promotion_Usage"
])

print("\nUpdated Dataset:")
print(df.head())


# 16. FINAL DATA QUALITY CHECK

print("\n========== FINAL DATA QUALITY ==========")

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

print("\nRemaining Duplicate Rows:")
print(df.duplicated().sum())

print("\nFinal Statistical Summary:")
print(df.describe(include="all"))


# 17. BEFORE AND AFTER COMPARISON

print("\n========== BEFORE AND AFTER COMPARISON ==========")

comparison = pd.DataFrame({
    "Before": df_before_cleaning[numeric_cols].mean(),
    "After": df[numeric_cols].mean()
})

print(comparison)

comparison.to_csv(
    output_folder / "before_after_comparison.csv"
)

pd.DataFrame(outlier_report).to_csv(
    output_folder / "iqr_outlier_report.csv",
    index=False
)

pd.DataFrame(zscore_report).to_csv(
    output_folder / "zscore_outlier_report.csv",
    index=False
)


# 18. EXPORT FINAL CLEANED DATASET

print("\n========== EXPORTING FINAL DATASET ==========")

df.to_csv(
    output_folder / "cleaned_shopping_trends.csv",
    index=False
)

print("\nCleaned Dataset Saved Successfully!")

print("\nOutput Location:")
print(output_folder / "cleaned_shopping_trends.csv")


print("\nTasks Completed:")


