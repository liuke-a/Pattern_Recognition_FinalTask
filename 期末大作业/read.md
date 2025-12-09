# Fraud Detection

### **About Dataset**
It is important that credit card companies are able to recognize fraudulent credit card transactions so that customers are not charged for items that they did not purchase.

### **About Data**
The dataset contains transactions made by credit cards in September 2013 by European cardholders.
This dataset presents transactions that occurred in two days, where we have 492 frauds out of 284,807 transactions. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions.

It contains only numerical input variables which are the result of a PCA transformation. Unfortunately, due to confidentiality issues, we cannot provide the original features and more background information about the data. Features V1, V2, … V28 are the principal components obtained with PCA, the only features which have not been transformed with PCA are 'Time' and 'Amount'. Feature 'Time' contains the seconds elapsed between each transaction and the first transaction in the dataset. The feature 'Amount' is the transaction Amount, this feature can be used for example-dependant cost-sensitive learning. Feature 'Class' is the response variable and it takes value 1 in case of fraud and 0 otherwise.

Given the class imbalance ratio, we recommend measuring the accuracy using the Area Under the Precision-Recall Curve (AUPRC). Confusion matrix accuracy is not meaningful for unbalanced classification.

```python
"""
问题类型: 二分类（Binary Classification）
子类型: 极端不平衡分类（Imbalanced Classification）
业务目标: 最大化欺诈检测率（召回率）同时控制误报率
"""
```


```swift
数据探索 → 数据预处理 → 处理不平衡 → 模型训练 → 模型评估 → 优化调整
  ↓           ↓           ↓        ↓         ↓          ↓
EDA      特征工程     采样/加权    算法选择   合适指标   调参/集成
```

## 摘要

| 要素     | 内容               | 篇幅占比   |
| ------ | ---------------- | ------ |
| **背景** | 研究领域、问题重要性       | 15-20% |
| **问题** | 要解决的具体问题/现有方法的局限 | 15-20% |
| **方法** | 提出的解决方案/核心创新     | 25-30% |
| **实验** | 验证方式、数据集         | 15-20% |
| **结果** | 关键数值结果、性能提升      | 20-25% |

1. 研究背景与行业现状 ——为什么要做这个研究
2. 研究问题与核心目标 ——具体解决什么问题
3. 核心方法与自身工作 ——用什么方法解决
4. 试验结果 ——回答方法是否有效
5. 研究的价值与意义 ——回答研究有什么用

## 1. 引言


## 2. 问题定义

## 3. 算法设计


## 4. 数据分析

## 5. 记过分析

## 6. 结论