from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

titanic_df = pd.read_csv("csv_files/train.csv")

label_encoder = LabelEncoder()

age_mean = titanic_df["Age"].mean()

label_encoder.fit(titanic_df["Embarked"])

titanic_df['Embarked'] = label_encoder.fit_transform(titanic_df["Embarked"])
titanic_df['Sex'] = label_encoder.fit_transform(titanic_df["Sex"])

# print(titanic_df["Sex"].value_counts())
# print(titanic_df.head())

titanic_df["FamSize"] = 1 + titanic_df["Parch"] + titanic_df["SibSp"]
titanic_df.drop(["PassengerId", "Ticket"], axis = 1, inplace= True)


def price_range(price):
    if 0 < price <= 20:
        return "0-20"
    if 20 < price <= 50:
        return "21-50"
    if 50 < price <= 100:
        return "51-100"
    if 100 < price <= 150:
        return "101-150"
    if 150 < price <= 200:
        return "151-200"
    if 200 < price <= 250:
        return "201-250"
    if 250 < price <= 300:
        return "251-300"
    if 301 < price <= 500:
        return "301-500"
    if price > 500:
        return "500-more"
    
titanic_df['Fare'] = titanic_df['Fare'].apply(price_range)
# print(titanic_df)

titanic_df['Fare'] = label_encoder.fit_transform(titanic_df["Fare"])
# print(titanic_df)

titanic_df["Cabin"] = titanic_df["Cabin"].fillna("U")
titanic_df["Age"] = titanic_df["Age"].fillna(age_mean)

titanic_df['CabinPrefix'] = titanic_df['Cabin'].str.extract('([A-Z])', expand=False)
titanic_df['CabinNumber'] = titanic_df['Cabin'].str.extract('(\d+)', expand=False)

titanic_df.drop(['Cabin', 'CabinNumber'], axis = 1, inplace= True)
titanic_df['CabinPrefix'] = label_encoder.fit_transform(titanic_df["CabinPrefix"])


def age_ranges(num):
    if 0 < num < 10:
        return "0-9"
    elif 10 <= num < 20:
        return "10-19"
    elif 20 <= num < 29:
        return "20-29"
    elif 29 <= num < 39:
        return "30-39"
    elif 39 <= num < 49:
        return "40-49"
    elif 49 <= num < 59:
        return "50-59"
    elif 59 <= num < 69:
        return "60-69"
    elif 69 <= num < 79:
        return "70-79"
    

titanic_df["AgeGrp"] = titanic_df['Age'].apply(age_ranges)
titanic_df['AgeGrp'] = label_encoder.fit_transform(titanic_df["AgeGrp"])



# df_null = titanic_df[titanic_df.isna().any(axis=1)]
# print(df_null)

# print(titanic_df)


ready_df = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'AgeGrp', 'FamSize', 'SibSp', 'Parch']


titanic_df['Title'] = titanic_df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
titanic_df['Title'] = titanic_df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Other')
titanic_df['Title'] = titanic_df['Title'].replace(['Mlle', 'Ms'], 'Miss')
titanic_df['Title'] = titanic_df['Title'].replace(['Mme'], 'Mrs')
titanic_df['Title'] = label_encoder.fit_transform(titanic_df['Title'])

titanic_df['Age_Pclass'] = titanic_df['Age'] * titanic_df['Pclass']

ready_df.append('Title')
ready_df.append('Age_Pclass')

# print(ready_df)

x_train, x_test, y_train, y_test = train_test_split(titanic_df[ready_df], titanic_df['Survived'], test_size = 0.15, random_state = 42)

print(f"X_train shape: {x_train.shape}, X_test shape: {x_test.shape}")
print(f"y_train shape: {y_train.shape}, y_test shape: {y_test.shape}")

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

param_grid = {'n_neighbors': list(range(1, 30, 2))}  # Test odd values of k (avoid ties)

grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='accuracy')
grid_search.fit(x_train, y_train)

best_k = grid_search.best_params_['n_neighbors']
print(f"Best k found: {best_k}")


# rf = RandomForestClassifier()
# rf.fit(x_train, y_train)
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(x_train, y_train)

y_pred_best = knn_best.predict(x_test)

# y_pred = rf.predict(x_test)
accuracy_best = accuracy_score(y_test, y_pred_best)
print(f"Improved Model Accuracy: {accuracy_best}")