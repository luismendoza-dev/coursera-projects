# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: applied-data-science
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Credit Card Fraud Detection

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/luismendoza-dev/coursera-projects/blob/main/applied-data-science-python/project-3.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png"/>Run in Google Colab</a>

# %% [markdown]
# ---
#
# _Based on an [exercise](https://github.com/luismendoza-dev/applied-data-science-python/blob/main/Applied_Machine_Learning_in_Python/Week3/Labs/Assignment%203.ipynb) from the [Applied Data Science with Python Specialization](https://www.coursera.org/specializations/data-science-python) offered by the **University of Michigan**._
#
# ---

# %% [markdown]
# **Objective**: Train a Logistic Regression classifier to detect credit card fraud on an imbalanced dataset.

# %% [markdown]
# [Logistic Regression](https://en.wikipedia.org/wiki/Logistic_regression) is a supervised machine learning algorithm that predicts the probability of a categorical outcome using a sigmoid function. 
#
# An [imbalanced dataset](https://developers.google.com/machine-learning/crash-course/overfitting/imbalanced-datasets) is a classification dataset where one class (the majority class) has significantly more examples than another (the minority class), causing models to become biased toward the frequent class.

# %% [markdown]
# ## Import libraries

# %%
import kagglehub
from kagglehub import KaggleDatasetAdapter
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, precision_recall_curve
from sklearn.linear_model import LogisticRegression
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# Each row in the dataframe corresponds to a credit card transaction. Features include confidential variables `V1` through `V28` as well as `Amount` which is the amount of the transaction. The target is stored in the `Class` column, where a value of 1 corresponds to an instance of fraud and 0 corresponds to an instance of not fraud.

# %%
df = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS, "mlg-ulb/creditcardfraud/versions/3", "creditcard.csv")
df = df.drop("Time", axis=1)
# Reduce the dataset to 10% of the original size to speed up the analysis
frac = {1: 1.0, 0: 0.1}
df = pd.concat([group.sample(frac=frac[name], random_state=42) for name, group in df.groupby("Class")]).reset_index(drop=True)
df.head()

# %%
df.info()

# %% [markdown]
# ## Analyze the "Amount" feature

# %%
fig, axs = plt.subplots(1, 2, figsize=(15, 5))

sns.histplot(data=df, x="Amount", hue="Class", bins="doane", ax=axs[0])
axs[0].set_yscale('log')
axs[0].set_title("Histogram")

sns.boxplot(data=df, x="Class", y="Amount", hue="Class", ax=axs[1], legend=False)
axs[1].set_yscale('log')
axs[1].set_title("Box plot")

plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
target_feature = df.columns[-1]
target_values = df[target_feature]
class_names = ["non-fraud", "fraud"]
labels, sizes = sorted(target_values.unique()), target_values.value_counts().sort_index()
labels_ = [f"{i} ({class_names[i]})" for i in labels]

plt.figure()
g = sns.barplot(x=labels_, y=sizes)
g.bar_label(g.containers[0], [f"{round(100 * size / sum(sizes), 2)}% ({size})" for size in sizes])
plt.yscale("log")
plt.title(target_feature)
plt.show()

# %% [markdown]
# ## Split the dataset into training and test subsets

# %%
X = df.drop(target_feature, axis=1)
y = df[target_feature]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# %% [markdown]
# ## Train the model

# %%
alpha = [10**i for i in range(3, -4, -3)]
parameters = {'alpha': alpha}

logistic_regression_classifier = LogisticRegression(max_iter=1000)
clf_lr = GridSearchCV(logistic_regression_classifier, parameters, scoring='recall')
clf_lr.fit(X_train, y_train)

# %%
plt.figure()
plt.plot(alpha, clf_lr.cv_results_['mean_test_score'])
plt.scatter(clf_lr.best_params_['alpha'], clf_lr.best_score_, color='red')
plt.xlabel("alpha")
plt.ylabel("Mean recall score")
plt.xscale("log")
plt.xticks(alpha, alpha)
plt.show()

# %% [markdown]
# ## Evaluate the model

# %%
y_pred = clf_lr.best_estimator_.predict(X_test)
print(classification_report(y_test, y_pred, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=[f"{i} ({class_names[i]})" for i in labels])
plt.grid(False)
plt.show()

# %% [markdown]
# The [precision-recall curve]((https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)) shows the tradeoff between precision and recall for different thresholds. A high area under the curve represents both high recall and high precision. High precision is achieved by having few false positives in the returned results, and high recall is achieved by having few false negatives in the relevant results. High scores for both show that the classifier is returning accurate results (high precision), as well as returning a majority of all relevant results (high recall). Generally, it is used to measure the model performance when there is a moderate to large class imbalance.

# %%
y_proba = clf_lr.best_estimator_.predict_proba(X_test)[:, -1]
precision, recall, _ = precision_recall_curve(y_test, y_proba)

plt.figure()
plt.plot(precision, recall)
plt.title('Precision - Recall Curve')
plt.xlabel('Precision')
plt.ylabel('Recall')
plt.show()
