import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

data = {
    'Age': [25, 30, 35, np.nan, 45, 22, 50, np.nan],
    'Salary': [50000, 60000, np.nan, 80000, 100000, 45000, np.nan, 62000],
    'City': ['Chennai', 'Mumbai', 'Delhi', 'Chennai', 'Mumbai', 'Delhi', 'Chennai', 'Mumbai'],
    'Purchased': [0, 1, 0, 1, 1, 0, 1, 0]
}
df = pd.DataFrame(data)

X = df.drop('Purchased', axis=1)
y = df['Purchased']

numeric_features = ['Age', 'Salary']
categorical_features = ['City']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = OneHotEncoder()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_processed = preprocessor.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

print("✅ Data Preprocessing Complete!")
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")