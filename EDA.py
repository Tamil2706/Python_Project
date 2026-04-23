# 1. IMPORT LIBRARIES
# ================================

import matplotlib.pyplot as mlt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


# 2. LOAD DATA
# ================================
df=pd.read_excel('Cybercrimes.xlsx')
print('Info of Dataset:\n',df.info())

print('Rows & Columns',df.shape)


# ================================
# 3. DATA CLEANING
print('\nMissing values before cleaning:\n',df.isnull().sum())
print('\nDuplicate Rows:\n',df.duplicated().sum())

df.drop_duplicates()
df.ffill(inplace=True)
print('\nAfter cleaning missing values:\n',df.isnull().sum())


 ================================
# 4. FEATURE IDENTIFICATION
numerical_features = df.select_dtypes(include=['int64', 'float64'])
categorical_features = df.select_dtypes(include=['object'])

print("\nNumerical:\n", numerical_features.columns)
print("Categorical:\n", categorical_features.columns)


# ================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)

# 1. Basic Summary Statistics
print("\nStatistical Summary:")
print(df.describe())

# 2. Year-wise Cybercrime Trend

df.groupby('reported_year').size().plot(kind='line', marker='o')
mlt.title('Year-wise Cyber Attacks')
mlt.xlabel('Year')
mlt.ylabel('Number of Reports')
mlt.show()

# 2. Country-wise Attacks
df['country_name'].value_counts().head(10).plot(kind='bar')
mlt.title('Top 10 Countries with Most Attacks')
mlt.xlabel('Country')
mlt.ylabel('Count')
mlt.xticks(rotation=45)
mlt.show()

# 3. Risk Level Distribution
df['risk_level'].value_counts().plot(kind='pie', autopct='%1.1f%%')
mlt.title('Risk Level Distribution')
mlt.ylabel('')
mlt.show()

# 4. Heat Map
top_countries = df['country_name'].value_counts().head(10).index
filtered_df = df[df['country_name'].isin(top_countries)]
pivot2 = pd.crosstab(filtered_df['country_name'], filtered_df['risk_level'])
mlt.figure(figsize=(10,6))
sns.heatmap(pivot2, annot=True, cmap='YlOrRd')

mlt.title('Country vs Risk Level')
mlt.xlabel('Risk Level')
mlt.ylabel('Country')
mlt.show()

# 5. Box Plot
sns.boxplot(x=df['abuse_confidence_score'])
mlt.title('Outlier Detection - Abuse Confidence Score')
mlt.show()

# 6. Histogram
sns.histplot(df['abuse_confidence_score'], kde=True)
mlt.title('Distribution of Abuse Confidence Score')
mlt.show()

# 7. Severity Analysis
sns.countplot(x='severity', data=df)
mlt.title('Severity Level Distribution')
mlt.show()

# 8. Detect Outliers Using IQR Method
Q1 = df['abuse_confidence_score'].quantile(0.25)
Q3 = df['abuse_confidence_score'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[(df['abuse_confidence_score'] < lower_bound) | 
              (df['abuse_confidence_score'] > upper_bound)]
print("Number of outliers:", outliers.shape[0])


# 9. Correlation
num_cols = ['abuse_confidence_score', 'reported_year',
            'reported_month', 'reported_day', 'reported_hour']

corr = df[num_cols].corr()

print('Correlation:',corr)


# ==============================
# 6. MODEL TRAINING


# STEP 1: Check raw values
print("Unique abuse scores:", df['abuse_confidence_score'].unique())

# STEP 2: Create target safely (force multiple classes)
df = df.dropna(subset=['abuse_confidence_score'])  # remove nulls

# If all values same → add small variation (IMPORTANT FIX)
if df['abuse_confidence_score'].nunique() == 1:
    print("All values same → adding variation")
    df['abuse_confidence_score'] = df['abuse_confidence_score'] + range(len(df))

# Now create categories
df['risk_level'] = pd.qcut(df['abuse_confidence_score'],
                          q=3,
                          labels=['Low', 'Medium', 'High'],
                          duplicates='drop')

# STEP 3: Check target
print("Risk levels:\n", df['risk_level'].value_counts())

# If still only one class → STOP
if df['risk_level'].nunique() < 2:
    raise ValueError("Dataset has only ONE class. Cannot train model.")

# Features
X = df[['abuse_confidence_score', 'reported_hour']]

# Target
y = df['risk_level']

# Encode
le = LabelEncoder()
y = le.fit_transform(y)

print("Encoded classes:", set(y))  # MUST be more than 1

# Split (with stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Train classes:", set(y_train))  # MUST be >1

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
