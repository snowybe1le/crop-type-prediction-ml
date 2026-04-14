import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier

from imblearn.over_sampling import SMOTE

# DATA PREPROCESSING 
df = pd.read_csv('crops_district_production.csv')

df = df.dropna(subset=['district', 'crop_type', 'crop_species', 'date'])
df['date'] = pd.to_datetime(df['date'])

df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

# Encoding
district_encoder = LabelEncoder()
crop_species_encoder = LabelEncoder()
crop_type_encoder = LabelEncoder()

df['district_encoded'] = district_encoder.fit_transform(df['district'])
df['crop_species_encoded'] = crop_species_encoder.fit_transform(df['crop_species'])
df['crop_type_encoded'] = crop_type_encoder.fit_transform(df['crop_type'])

df['district_month'] = df['district_encoded'] * df['month']

# FEATURES 
X = df[['district_encoded', 'year', 'month', 'crop_species_encoded', 'district_month']]
y = df['crop_type_encoded']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SMOTE 
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# SCALING 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)



# 1. Decision Tree 
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_res, y_train_res)
dt_pred = dt.predict(X_test)

dt_params = {
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}

dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42),
                       dt_params, cv=3, n_jobs=-1)
dt_grid.fit(X_train_res, y_train_res)

dt_tuned_pred = dt_grid.predict(X_test)

#  2. KNN 
knn = KNeighborsClassifier()
knn.fit(X_train_scaled, y_train_res)
knn_pred = knn.predict(X_test_scaled)

knn_params = {
    'n_neighbors': [3, 5, 7],
    'weights': ['uniform', 'distance']
}

knn_grid = GridSearchCV(KNeighborsClassifier(),
                        knn_params, cv=3, n_jobs=-1)
knn_grid.fit(X_train_scaled, y_train_res)

knn_tuned_pred = knn_grid.predict(X_test_scaled)

# 3. Random Forest 
rf = RandomForestClassifier(class_weight='balanced', random_state=42)
rf.fit(X_train_res, y_train_res)
rf_pred = rf.predict(X_test)

rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [10, None],
    'min_samples_split': [2, 5]
}

rf_grid = GridSearchCV(RandomForestClassifier(class_weight='balanced', random_state=42),
                       rf_params, cv=3, n_jobs=-1)
rf_grid.fit(X_train_res, y_train_res)

rf_tuned_pred = rf_grid.predict(X_test)

#  4. Gradient Boosting 
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train_res, y_train_res)
gb_pred = gb.predict(X_test)

gb_params = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [3, 5]
}

gb_grid = GridSearchCV(GradientBoostingClassifier(random_state=42),
                       gb_params, cv=3, n_jobs=-1)
gb_grid.fit(X_train_res, y_train_res)

gb_tuned_pred = gb_grid.predict(X_test)

#  5. Extra Trees 
et = ExtraTreesClassifier(random_state=42)
et.fit(X_train_res, y_train_res)
et_pred = et.predict(X_test)

et_params = {
    'n_estimators': [100, 200],
    'max_depth': [10, None],
    'min_samples_split': [2, 5]
}

et_grid = GridSearchCV(ExtraTreesClassifier(random_state=42),
                       et_params, cv=3, n_jobs=-1)
et_grid.fit(X_train_res, y_train_res)

et_tuned_pred = et_grid.predict(X_test)

# RESULTS 

print("Decision Tree:", accuracy_score(y_test, dt_tuned_pred))
print("KNN:", accuracy_score(y_test, knn_tuned_pred))
print("Random Forest:", accuracy_score(y_test, rf_tuned_pred))
print("Gradient Boosting:", accuracy_score(y_test, gb_tuned_pred))
print("Extra Trees:", accuracy_score(y_test, et_tuned_pred))

# COMPARISON 

model_names = ['Decision Tree', 'Extra Trees', 'KNN', 'Random Forest', 'Gradient Boosting']

before_acc = [
    accuracy_score(y_test, dt_pred),
    accuracy_score(y_test, et_pred),
    accuracy_score(y_test, knn_pred),
    accuracy_score(y_test, rf_pred),
    accuracy_score(y_test, gb_pred)
]

after_acc = [
    accuracy_score(y_test, dt_tuned_pred),
    accuracy_score(y_test, et_tuned_pred),
    accuracy_score(y_test, knn_tuned_pred),
    accuracy_score(y_test, rf_tuned_pred),
    accuracy_score(y_test, gb_tuned_pred)
]

summary_df = pd.DataFrame({
    'Model': model_names,
    'Before Tuning': [x * 100 for x in before_acc],
    'After Tuning': [x * 100 for x in after_acc]
})

summary_df.plot(x='Model', kind='bar', figsize=(10, 6))
plt.title("Accuracy Comparison Before vs After Tuning")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=45)
plt.grid(axis='y')
plt.tight_layout()
plt.show()
