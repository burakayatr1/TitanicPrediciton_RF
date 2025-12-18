import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")
data_sample = pd.read_csv("sample_submission.csv")

data["Transported"] = data["Transported"].astype(int)



data[['Deck', 'Extra', 'Side']] = data['Cabin'].str.extract(r'([A-Za-z])\/(\d+)\/([A-Za-z])')
test_data[['Deck', 'Extra', 'Side']] = test_data['Cabin'].str.extract(r'([A-Za-z])\/(\d+)\/([A-Za-z])')

categorical_columns = ["HomePlanet", "CryoSleep", "Destination", "VIP","Side","Deck"]

for col in categorical_columns:
    print(f"\n{col} dağılımı:")
    print(data.groupby(col)["Transported"].mean())

data["Harcamalar"] = data["RoomService"] + data["FoodCourt"] +data["ShoppingMall"] + data["Spa"] + data["VRDeck"]
data['CryoSleep'] = data['CryoSleep'].apply(lambda x: 1 if x == True else (0 if x == False else x))
data.loc[(data['Harcamalar'] == 0) & (data['CryoSleep'].isna()), 'CryoSleep'] = 1
################## nan degerler ###########################################
data = data.drop(['Name', 'Extra',"Cabin","Harcamalar"], axis=1)
test_data = test_data.drop(['Name', 'Extra',"Cabin"], axis=1)

survived_homeplanet = data[data['Transported'] == 1]['HomePlanet'].mode()[0]
not_survived_homeplanet = data[data['Transported'] == 0]['HomePlanet'].mode()[0]
data.loc[(data['Transported'] == 1) & (data['HomePlanet'].isna()), 'HomePlanet'] = survived_homeplanet
data.loc[(data['Transported'] == 0) & (data['HomePlanet'].isna()), 'HomePlanet'] = not_survived_homeplanet
test_data.loc[test_data['HomePlanet'].isna(), 'HomePlanet'] = survived_homeplanet

survived_destination = data[data['Transported'] == 1]['Destination'].mode()[0]
not_survived_destination = data[data['Transported'] == 0]['Destination'].mode()[0]
data.loc[(data['Transported'] == 1) & (data['Destination'].isna()), 'Destination'] = survived_destination
data.loc[(data['Transported'] == 0) & (data['Destination'].isna()), 'Destination'] = not_survived_destination
test_data.loc[test_data['Destination'].isna(), 'Destination'] = survived_destination

survived_cryo = data[data['Transported'] == 1]['CryoSleep'].mode()[0]
not_survived_cryo = data[data['Transported'] == 0]['CryoSleep'].mode()[0]
data.loc[(data['Transported'] == 1) & (data['CryoSleep'].isna()), 'CryoSleep'] = survived_cryo
data.loc[(data['Transported'] == 0) & (data['CryoSleep'].isna()), 'CryoSleep'] = not_survived_cryo
test_data.loc[test_data['CryoSleep'].isna(), 'CryoSleep'] = survived_cryo

data['Age'] = data['Age'].fillna(data['Age'].median())
test_data['Age'] = test_data['Age'].fillna(test_data['Age'].median())

data['VIP'] = data['VIP'].fillna(0)
data['VIP'] = data['VIP'].apply(lambda x: 1 if x == True else (0 if x == False else x))
test_data['VIP'] = test_data['VIP'].fillna(0)
test_data['VIP'] = test_data['VIP'].apply(lambda x: 1 if x == True else (0 if x == False else x))

columns = ["RoomService","ShoppingMall","Spa","VRDeck","FoodCourt"]
for col in columns:
    data[col] = data[col].fillna(0)
    test_data[col] = test_data[col].fillna(0)

data['Deck'] = data['Deck'].fillna(data['Deck'].mode()[0])
data['Side'] = data['Side'].fillna(data['Side'].mode()[0])
test_data['Deck'] = test_data['Deck'].fillna(data['Deck'].mode()[0])
test_data['Side'] = test_data['Side'].fillna(data['Side'].mode()[0])

nan_rows = data[data.isna().sum(axis=1) > 0]
########################################################################
data_counts = data['CryoSleep'].value_counts()

label_cols = ["HomePlanet", "Destination", "Deck", "Side"]
encoder_dict = {}

for col in label_cols:
    encoder = LabelEncoder()
    data[col] = encoder.fit_transform(data[col])
    test_data[col] = encoder.transform(test_data[col])
    encoder_dict[col] = encoder


print(data.info())
print(test_data.info())
#############################################################################################
X_train = data.drop(columns=['Transported', 'PassengerId'])
y_train = data['Transported']

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

X_test = test_data.drop(columns=['PassengerId'])
y_pred = rf_model.predict(X_test)


test_data['Transported'] = y_pred
test_data['Transported'] = test_data['Transported'].apply(lambda x: True if x == 1 else False)

submission = test_data[['PassengerId', 'Transported']]

submission.to_csv('submission.csv', index=False)

print(submission.head())
print(submission.info())
print(data_sample.info())

