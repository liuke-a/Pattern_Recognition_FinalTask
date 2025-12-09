# %%
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

# %%
df = pd.read_csv('../input/fraud-detection/creditcard.csv')
df.head()

# %%
df.drop(['Time'], axis=1, inplace=True)
df

# %%
df.info()

# %%
df.isna().sum()

# %%
df.describe().T

# %%
plt.figure(figsize=(15,10))
sns.heatmap(df.corr().drop('Class', axis=1), cmap='Blues')

# %%
sns.jointplot(x='V1', y='V2',hue='Class', data=df)

# %%
from sklearn.model_selection import train_test_split

# %%
X = df.copy()
X = df.drop('Class', axis=1)
X

# %%
y = df['Class'].copy()

# %%
train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=0)
train_x.shape, test_x.shape, train_y.shape, test_y.shape

# %%
from sklearn.neighbors import KNeighborsClassifier

# %% [markdown]
# # Training on unscaled data - knn

# %%
knn = KNeighborsClassifier()
knn.fit(train_x, train_y)
pred = knn.predict(test_x)

# %%
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# %%
cm = confusion_matrix(test_y, pred)
cm

# %%
sns.heatmap(cm, annot=True, cmap='Blues', fmt='g')

# %%
print(classification_report(test_y, pred), '\n')

# %%


# %% [markdown]
# # Training on scaled data - knn

# %%
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# %%
num_pipeline = Pipeline([
    ('missing_values', SimpleImputer(strategy='mean')),
    ('scale', StandardScaler())
])

# %%
def prepare_model(algorithm, train_x, train_y):
    model = Pipeline([
        ('data_preprocessing', num_pipeline),
        ('model', algorithm)
    ])
    model.fit(train_x, train_y)
    return model

# %%
model = prepare_model(knn, train_x, train_y)

# %%
pred = model.predict(test_x)

# %%
cm = confusion_matrix(test_y, pred)

# %%
cm

# %%
sns.heatmap(cm, annot=True, cmap='Blues', fmt='g')

# %%
print(classification_report(test_y, pred), '/n')

# %% [markdown]
# # Finding best algorithm

# %%
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier

# %%
algorithms = [KNeighborsClassifier(),RandomForestClassifier(), AdaBoostClassifier(), GradientBoostingClassifier(), BaggingClassifier(),\
             LogisticRegression(), SGDClassifier(), DecisionTreeClassifier(), SVC(), DummyClassifier()]

# %%
def prepare_cm(test_y, pred):
    cm = confusion_matrix(test_y, pred)
    plt.figure(figsize=(10,6))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='g')
    plt.show()

# %%
import time
from sklearn.metrics import f1_score

# %%
names = []
times = []
cms = []
f1s = []

for algorithm in algorithms:
    print(type(algorithm).__name__)
    names.append(type(algorithm).__name__)
    start_time = time.time()
    model = prepare_model(algorithm, train_x, train_y)
    pred = model.predict(test_x)
    end_time = time.time()
    times.append(end_time - start_time)
    print('Time taken: %s seconds' % (end_time - start_time))
    cm = confusion_matrix(test_y, pred)
    cms.append(cm)
    prepare_cm(test_y, pred)
    f1 = f1_score(test_y, pred)
    f1s.append(f1) 
    

# %%
results_dict = {'Algorithm': names, 'F1': f1s, 'Time': times, 'CMS': cms}

# %%
pd.DataFrame(results_dict).sort_values(by='F1', ascending=0)


