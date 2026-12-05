# Advanced Exploratory Data Analysis (EDA) & Feature Engineering

**Decode Labs | Data Science Internship | Project 1**

## 📌 Project Overview

This project focuses on performing comprehensive Exploratory Data Analysis (EDA) and Feature Engineering on a Shopping Trends dataset to identify meaningful patterns, understand customer purchasing behaviour, assess data quality, and prepare the dataset for further analytical and machine learning applications.

The project follows a structured data science workflow, covering data inspection, statistical analysis, visualization, preprocessing, outlier detection, and feature creation.

## 🎯 Objectives

- Understand the structure and characteristics of the dataset.
- Identify data quality issues, missing values, and duplicate records.
- Perform univariate, bivariate, and multivariate analysis.
- Analyze numerical distributions and statistical relationships.
- Detect and handle outliers using statistical techniques.
- Apply appropriate data imputation strategies wherever required.
- Create meaningful features to improve analytical value.
- Generate visualizations and reports to communicate findings.

## 📂 Dataset Description

**Dataset:** Shopping Trends Dataset

The dataset contains customer shopping information, including:

- Customer demographics: Age, Gender, Location.
- Product information: Item Purchased, Category, Size, Color.
- Purchase details: Purchase Amount, Payment Method, Previous Purchases.
- Shopping behaviour: Subscription Status, Discount Applied, Promo Code Used, Frequency of Purchases.
- Customer feedback: Review Rating.

The dataset consists of **3,900 records and 18 columns**.

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Data analysis and processing |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical analysis and Z-score |
| Scikit-learn | KNN imputation |

## ⚙️ Project Workflow

### 1. Data Understanding & Inspection
- Loaded and explored the dataset.
- Examined dimensions, column names, and data types.
- Generated descriptive statistical summaries.
- Identified missing values and duplicate records.

### 2. Data Quality Assessment
- Evaluated dataset completeness.
- Checked for duplicate observations.
- Examined numerical and categorical variables.
- Assessed data consistency and quality.

### 3. Exploratory Data Analysis

**Univariate Analysis**
- Examined individual numerical and categorical variables.
- Used histograms, count plots, and statistical summaries.

**Bivariate Analysis**
- Explored relationships between age and purchase amount.
- Analyzed purchase amounts across product categories.
- Examined gender-based category distributions.

**Multivariate Analysis**
- Investigated relationships among numerical variables.
- Generated correlation matrices and heatmaps.

### 4. Statistical Analysis
Calculated:
- Mean and Median
- Standard Deviation
- Skewness
- Kurtosis

These measures helped understand the distribution and variability of the dataset.

### 5. Missing Value Handling
Implemented multiple imputation techniques:
- Mean Imputation
- Median Imputation
- Mode Imputation
- K-Nearest Neighbors (KNN) Imputation

The dataset contained no missing values, so imputation was conditionally skipped rather than introducing artificial missing data.

### 6. Outlier Detection & Treatment

Applied statistical techniques to identify unusual observations:

- **IQR Method:** Identified outliers using the interquartile range and applied capping to numerical features.
- **Z-Score Method:** Identified observations that deviated significantly from the mean.

### 7. Feature Engineering

Created four new features to enrich the dataset:

| Feature | Description |
|---|---|
| Age_Group | Categorizes customers into age groups |
| Spending_Category | Classifies customers based on spending amount |
| Customer_Experience | Represents customer purchase experience |
| Promotion_Usage | Identifies promotional offer usage |

### 8. Final Data Preparation
- Compared dataset quality before and after preprocessing.
- Generated analytical reports.
- Exported the cleaned dataset.
- Saved visualizations and outputs for further analysis.

## 📊 Key Outcomes

- Successfully performed comprehensive EDA on 3,900 customer records.
- Assessed dataset quality and verified missing values and duplicates.
- Explored numerical and categorical variables through statistical analysis and visualizations.
- Applied IQR-based outlier capping and Z-score detection.
- Engineered four meaningful features.
- Prepared a structured, cleaned dataset for subsequent analysis.

## 📁 Project Structure

```text
task1decodelabs/
│
├── dataset/
│   └── shopping_trends_updated.csv
│
├── notebooks/
│   └── eda_analysis.py
│
├── output/
│   ├── Visualizations
│   ├── Statistical Reports
│   └── Cleaned Dataset
│
├── README.md
└── requirements.txt
```

## 🚀 Installation & Execution

**1. Clone the repository**

```bash
git clone https://github.com/ananyakanchan01-design/task1decodelabs.git
```

**2. Navigate to the project directory**

```bash
cd task1decodelabs
```

**3. Create a virtual environment**

```bash
python3 -m venv .venv
```

**4. Activate the environment**

```bash
source .venv/bin/activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the analysis**

```bash
python notebooks/eda_analysis.py
```

## 💡 Key Learnings

This project provided hands-on experience with the end-to-end EDA process and strengthened my understanding of:

- Data cleaning and preprocessing.
- Statistical exploration and interpretation.
- Data visualization and analytical storytelling.
- Outlier detection and treatment.
- Feature engineering.
- Writing structured and reusable Python scripts.

## 👩‍💻 Author

**Ananya Harish Kanchan**

B.E. Information Technology | Data Analytics | Data Science | AI/ML

[LinkedIn](https://www.linkedin.com/in/ananya-kanchan-a7778a338/) | [GitHub](https://github.com/ananyakanchan01-design)

---

*Developed as part of Project 1 during my Data Science Internship at Decode Labs.*

**Turning raw data into meaningful insights through exploration, analysis, and feature engineering.**
