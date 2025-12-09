import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.utils.class_weight import compute_class_weight

# 读取数据
data = pd.read_csv('data/creditcard.csv')


# ======================
# 1. 数据介绍
# ======================
print("="*50)
print("数据集基本信息")
print("="*50)
print(f"总样本数:{len(data)}")
print(f"特征数:{data.shape[1]-1}")
print(f"欺诈交易: {(data['Class']==1).sum():,} ({data['Class'].mean():.4%})")
print(f"正常交易:{(data['Class']==0).sum():,}")
print(f"不平衡比率:{(data['Class']==0).sum() / (data['Class']==1).sum():.0f}:1")
print(f"缺失值: {data.isna().sum().sum()}")


# ======================
# 2. EDA
# ======================
# 设置可视化风格
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 10)

# (1) 类别分布可视化
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# 饼图
data['Class'].value_counts().plot.pie(
    ax=axes[0], 
    autopct='%1.2f%%',
    labels=['Normal', 'Fraud'],
    colors=['#66b3ff', '#ff6b6b']
)
axes[0].set_title('Class Distribution')

# 柱状图（对数刻度）
data['Class'].value_counts().plot.bar(ax=axes[1], color=['#66b3ff', '#ff6b6b'])
axes[1].set_yscale('log')
axes[1].set_title('Class Count (Log Scale)')
axes[1].set_xticklabels(['Normal', 'Fraud'], rotation=0)

plt.tight_layout()
plt.show()


# (2) Amount和Time的分布对比
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Amount对比
axes[0, 0].hist(data[data['Class']==0]['Amount'], bins=50, alpha=0.7, label='Normal')
axes[0, 0].hist(data[data['Class']==1]['Amount'], bins=50, alpha=0.7, label='Fraud')
axes[0, 0].set_title('Amount Distribution')
axes[0, 0].set_xlabel('Amount')
axes[0, 0].legend()

# Amount箱线图
sns.boxplot(data=data, x='Class', y='Amount', ax=axes[0, 1])
axes[0, 1].set_title('Amount by Class')

# Time对比
axes[1, 0].hist(data[data['Class']==0]['Time'], bins=50, alpha=0.7, label='Normal')
axes[1, 0].hist(data[data['Class']==1]['Time'], bins=50, alpha=0.7, label='Fraud')
axes[1, 0].set_title('Time Distribution')
axes[1, 0].set_xlabel('Time (seconds)')
axes[1, 0].legend()

# Time箱线图
sns.boxplot(data=data, x='Class', y='Time', ax=axes[1, 1])
axes[1, 1].set_title('Time by Class')

plt.tight_layout()
plt.show()



# (3) 相关性热图
plt.figure(figsize=(12, 10))
correlation = data.drop('Class', axis=1).corr()
sns.heatmap(correlation, cmap='coolwarm', center=0, 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# (4) 找出与Class相关性最高的特征
feature_class_corr = data.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
print("\nTop 10 features correlated with Class:")
print(feature_class_corr.head(10))


# (5) 离群值分析（重点分析与欺诈的关系）
def analyze_outliers(df, feature):
    """分析特征离群值中的欺诈占比"""
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    
    outliers = df[(df[feature] < Q1 - 1.5*IQR) | (df[feature] > Q3 + 1.5*IQR)]
    
    total_fraud = df['Class'].sum()
    outlier_fraud = outliers['Class'].sum()
    fraud_rate_in_outliers = outliers['Class'].mean()
    fraud_rate_overall = df['Class'].mean()
    
    return {
        'Feature': feature,
        'Total Outliers': len(outliers),
        'Fraud in Outliers': outlier_fraud,
        'Fraud % in Outliers': fraud_rate_in_outliers,
        'Fraud % Overall': fraud_rate_overall,
        'Enrichment Factor': fraud_rate_in_outliers / fraud_rate_overall if fraud_rate_overall > 0 else 0
    }

# 对所有V特征分析
v_features = [f'V{i}' for i in range(1, 29)] + ['Amount']
outlier_analysis = []

for feature in v_features:
    outlier_analysis.append(analyze_outliers(data, feature))

outlier_df = pd.DataFrame(outlier_analysis).sort_values('Enrichment Factor', ascending=False)

print("\nTop 10 features with highest fraud enrichment in outliers:")
print(outlier_df.head(10)[['Feature', 'Fraud % in Outliers', 'Enrichment Factor']])



# Time转换为更有意义的特征
data['Hour'] = (data['Time'] / 3600) % 24  # 小时
data['Day'] = (data['Time'] / 86400).astype(int)  # 第几天（0或1）

# 可视化Time模式
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# 每小时的欺诈率
hourly_fraud = data.groupby('Hour')['Class'].agg(['sum', 'count', 'mean'])
axes[0].plot(hourly_fraud.index, hourly_fraud['mean']*100, marker='o')
axes[0].set_xlabel('Hour of Day')
axes[0].set_ylabel('Fraud Rate (%)')
axes[0].set_title('Fraud Rate by Hour')
axes[0].grid(True, alpha=0.3)

# 每天的交易量
daily_trans = data.groupby('Day')['Class'].count()
axes[1].bar(daily_trans.index, daily_trans.values, color=['#66b3ff', '#ff6b6b'])
axes[1].set_xlabel('Day')
axes[1].set_ylabel('Number of Transactions')
axes[1].set_title('Transactions by Day')

plt.tight_layout()
plt.show()

# 标准化 Amount
scaler_robust = RobustScaler()

# 离群值特征
def create_outlier_features(X_train, X_test=None):
    """
    为特征创建离群值标识
    
    参数:
        X_train: 训练集(用于计算统计量)
        X_test: 测试集(可选,如果提供则使用训练集的统计量)
    
    返回:
        如果X_test为None: 返回增强后的X_train
        如果X_test不为None: 返回(X_train_enriched, X_test_enriched)
    """
    X_train_new = X_train.copy()
    
    v_features = [f'V{i}' for i in range(1, 29)] + ['Amount']
    
    # 存储训练集的统计量
    stats = {}
    
    for feature in v_features:
        # 只从训练集计算统计量
        Q1 = X_train[feature].quantile(0.25)
        Q3 = X_train[feature].quantile(0.75)
        IQR = Q3 - Q1
        
        stats[feature] = {'Q1': Q1, 'Q3': Q3, 'IQR': IQR}
        
        # 训练集特征工程
        X_train_new[f'{feature}_is_outlier'] = (
            (X_train[feature] < Q1 - 1.5*IQR) | 
            (X_train[feature] > Q3 + 1.5*IQR)
        ).astype(int)
        
        X_train_new[f'{feature}_outlier_degree'] = np.maximum(
            (Q1 - 1.5*IQR - X_train[feature]) / IQR,
            (X_train[feature] - Q3 - 1.5*IQR) / IQR
        ).clip(lower=0)
    
    # 如果提供了测试集,使用训练集的统计量
    if X_test is not None:
        X_test_new = X_test.copy()
        
        for feature in v_features:
            Q1 = stats[feature]['Q1']
            Q3 = stats[feature]['Q3']
            IQR = stats[feature]['IQR']
            
            # 测试集特征工程(使用训练集的阈值)
            X_test_new[f'{feature}_is_outlier'] = (
                (X_test[feature] < Q1 - 1.5*IQR) | 
                (X_test[feature] > Q3 + 1.5*IQR)
            ).astype(int)
            
            X_test_new[f'{feature}_outlier_degree'] = np.maximum(
                (Q1 - 1.5*IQR - X_test[feature]) / IQR,
                (X_test[feature] - Q3 - 1.5*IQR) / IQR
            ).clip(lower=0)
        
        return X_train_new, X_test_new
    
    return X_train_new


# 数据划分

# 定义特征和标签
X = data.drop(['Class', 'Time'], axis=1)  
y = data['Class']

# k 折交叉验证
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 在每一折上进行标准化
X_train_folds = []
X_test_folds = []
y_train_folds = []
y_test_folds = []

for train_idx, test_idx in skf.split(X, y):
    X_train_fold = X.iloc[train_idx].copy()
    X_test_fold = X.iloc[test_idx].copy()
    
    # 标准化Amount和Hour
    scaler = RobustScaler()
    X_train_fold[['Amount', 'Hour']] = scaler.fit_transform(X_train_fold[['Amount', 'Hour']])
    X_test_fold[['Amount', 'Hour']] = scaler.transform(X_test_fold[['Amount', 'Hour']])
    
    # 特征工程
    X_train_fold, X_test_fold = create_outlier_features(X_train_fold, X_test_fold)    

    X_train_folds.append(X_train_fold)
    X_test_folds.append(X_test_fold)
    y_train_folds.append(y.iloc[train_idx])
    y_test_folds.append(y.iloc[test_idx])

print(f"原始特征数: {X.shape[1]}")
print(f"增强后特征数: {X_train_folds[0].shape[1]}")

# 计算权重

scale_pos_weight = (y == 0).sum() / (y == 1).sum()

print(f"\nXGBoost的scale_pos_weight: {scale_pos_weight:.1f}")




from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import *
import time



# 2个模型 随机森林 XGBoost  
models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        max_depth=20,
        random_state=42,
        n_jobs=-1
    ),
    'XGBoost': XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, 
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        gamma=0.1,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )

}

all_results = []

for model_name, model in models.items():
    fold_results = []
    
    for X_train, X_test, y_train, y_test in zip(X_train_folds, X_test_folds, y_train_folds, y_test_folds):
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        fold_results.append({
            'AUPRC': average_precision_score(y_test, y_proba),
            'F1': f1_score(y_test, model.predict(X_test))
        })
    
    all_results.append({
        'Model': model_name,
        'AUPRC': np.mean([r['AUPRC'] for r in fold_results]),
        'F1': np.mean([r['F1'] for r in fold_results])
    })

results_df = pd.DataFrame(all_results)
print(results_df)