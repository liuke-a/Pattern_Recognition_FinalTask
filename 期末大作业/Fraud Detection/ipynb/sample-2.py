# %%
"""
The dataset contains transactions made by credit cards in September 2013 by European cardholders.
This dataset presents transactions that occurred in two days, where we have 492 frauds out of 284,807 transactions. 
The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions.
"""

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# %%
df = pd.read_csv('/kaggle/input/fraud-detection/creditcard.csv')

# %% [markdown]
# # Informações gerais sobre o conjunto

# %%
df.info()

# %%
df.describe()

# %%
"""
Esse é um problema de classificação desbalanceado. Se treinarmos um classificador
padrão (tipo uma regressão logística simples), provavelmente acertariamos quase
tudo como "não fraude", e ainda teria uma acurácia de mais de 99%, mas seria inútil.
"""
df['Class'].value_counts()

# %% [markdown]
# # Analise de Outliers
# Sabemos que para essa etapa vamos precisar olhar para quase todas as colunas.
# Vamos olhar individualmente e em grupo para compreender como os outliers se relacionam com os nossos dados

# %%
# Seleciona as colunas que queremos plotar
cols = ['Amount', 'Time'] + [f'V{i}' for i in range(1, 29)]

# Cria os subplots
plt.figure(figsize=(10, 5))

for i, col in enumerate(cols):
    plt.subplot(6, 5, i+1)  # 6 linhas, 5 colunas
    sns.boxplot(x=df[col], color='skyblue')
    plt.title(col, fontsize=10)
    plt.tight_layout()

plt.show()


# %%
selected_cols = ['Amount'] + [f'V{i}' for i in range(1, 29)]

plt.figure(figsize=(20, 30))

n_cols = 3
n_rows = (len(selected_cols) + n_cols - 1) // n_cols  # calcula número de linhas necessárias

for i, col in enumerate(selected_cols):
    plt.subplot(n_rows, n_cols, i + 1)
    sns.boxplot(data=df, x='Class', y=col, palette='Set2')
    plt.title(f'{col} vs Class')
    plt.xlabel('Classe (0 = normal, 1 = fraude)')
    plt.ylabel(col)

plt.tight_layout()
plt.show()

# %%
"""
Total de fraudes: 492 — esse é o universo total.

Fraudes entre outliers de Amount: 91 — ou seja, 
só cerca de 18,5% das fraudes totais estão nesses outliers.

Número total de outliers de Amount: 31.904 — ou seja, esses outliers são muitos,
mas a fraudes representam uma fatia minúscula disso.

Porcentagem de outliers que são fraudes: 0,29% — muito pequena,
então a maioria dos outliers de Amount são transações não fraudulentas.
"""


# Define os limites de outlier para 'Amount'
Q1 = df['Amount'].quantile(0.25)
Q3 = df['Amount'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Filtra os outliers
amount_outliers = df[(df['Amount'] < lower) | (df['Amount'] > upper)]

# Taxa de fraudes dentro e fora dos outliers
fraude_total = df['Class'].sum()
fraude_outliers = amount_outliers['Class'].sum()
total_outliers = len(amount_outliers)

print(f'Fraudes no total do dataset: {fraude_total}')
print(f'Fraudes entre os outliers de Amount: {fraude_outliers}')
print(f'Outliers de Amount: {total_outliers}')
print(f'Porcentagem de outliers de Amount que são fraudes: {fraude_outliers / total_outliers * 100:.2f}%')

# %%
results = []

for col in [f'V{i}' for i in range(1, 29)]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    num_outliers = len(outliers)
    fraude_outliers = outliers['Class'].sum()
    
    pct_fraude_outliers = (fraude_outliers / num_outliers * 100) if num_outliers > 0 else 0
    
    results.append({
        'Feature': col,
        'Num Outliers': num_outliers,
        'Fraudes entre outliers': fraude_outliers,
        'Percentual Fraudes nos outliers': pct_fraude_outliers
    })

outliers_fraudes_df = pd.DataFrame(results)

outliers_fraudes_df=outliers_fraudes_df.sort_values(by='Percentual Fraudes nos outliers', ascending=False)

# %%
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)

# %%
outliers_fraudes_df.head(20)

# %% [markdown]
# # Modelos

# %%
# pip install -U scikit-learn imbalanced-learn

# %%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# %%
# Criação da feature binária: é outlier em V11
Q1 = df['V11'].quantile(0.25)
Q3 = df['V11'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
df['V11_outlier'] = ((df['V11'] < lower) | (df['V11'] > upper)).astype(int)

# %%
X = df.drop(['Class'], axis=1)
y = df['Class']

# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

# %%
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# %%
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_smote, y_train_smote)

# Avaliar no teste
y_pred = model.predict(X_test)
print("Relatório de Classificação:\n", classification_report(y_test, y_pred))

# AUC-ROC
y_proba = model.predict_proba(X_test)[:, 1]
print("AUC-ROC:", roc_auc_score(y_test, y_proba))

# %% [markdown]
# AUC-ROC: 0.95, o que indica que o modelo separa bem fraudes de não fraudes
# 
# Classe 0 (normal): o modelo identifica corretamente quase todas as transações normais.
# 
# Classe 1 (fraude):
# 
# Recall = 0.78: o modelo encontra 78% das fraudes.
# 
# Precision = 0.86: das transações que o modelo classificou como fraude, 86% realmente eram fraude.
# 
# Isso mostra que o modelo não está simplesmente chutando tudo como normal, o que já é um grande avanço em problemas desbalanceados.
# ----------------------------------------------------------------------------------
# 
# * Aplicar SMOTE para balancear os dados
# 
# * Incluir variável de outlier em V11
# 
# * Escolher um modelo robusto como Random Forest
# 
# * Usar métricas certas (recall, F1, AUC)


