# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load data
data = pd.read_csv('heart.csv')
df1 = data.copy()

# Label Encoding
le_sex = LabelEncoder(); df1['Sex'] = le_sex.fit_transform(df1['Sex'])
le_cp = LabelEncoder(); df1['ChestPainType'] = le_cp.fit_transform(df1['ChestPainType'])
le_angina = LabelEncoder(); df1['ExerciseAngina'] = le_angina.fit_transform(df1['ExerciseAngina'])
le_slope = LabelEncoder(); df1['ST_Slope'] = le_slope.fit_transform(df1['ST_Slope'])

# Scaling
df1['Oldpeak'] = MinMaxScaler().fit_transform(df1[['Oldpeak']])
df1['Age'] = StandardScaler().fit_transform(df1[['Age']])
df1['Cholesterol'] = StandardScaler().fit_transform(df1[['Cholesterol']])
df1['MaxHR'] = StandardScaler().fit_transform(df1[['MaxHR']])

# Drop unused
X = df1.drop(['HeartDisease', 'RestingBP', 'RestingECG'], axis=1)
y = df1['HeartDisease']

# Split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2, stratify=y)

# Model
estimators = [
    ('lg', LogisticRegression(random_state=0, C=10, penalty='l2')),
    ('dt', DecisionTreeClassifier(random_state=1000, max_depth=4, min_samples_leaf=1)),
    ('rf', RandomForestClassifier(max_depth=4, random_state=0)),
    ('svm', SVC(kernel='linear', C=0.1, probability=True)),
    ('knn', KNeighborsClassifier(leaf_size=1, n_neighbors=3, p=1))
]
vc = VotingClassifier(estimators, voting='soft')
vc.fit(x_train, y_train)

joblib.dump(vc, 'heart_failure_model.pkl')
print("Model saved! Features:", list(X.columns))