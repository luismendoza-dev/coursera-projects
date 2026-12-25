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
# # Spam Detection

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/luismendoza-dev/coursera-projects/blob/main/applied-data-science-python/project-5.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png"/>Run in Google Colab</a>

# %% [markdown]
# ---
#
# _Based on an [exercise](https://github.com/luismendoza-dev/applied-data-science-python/blob/main/Applied_Text_Mining_in_Python/Week3/Labs/Assignment%203.ipynb) from the [Applied Data Science with Python Specialization](https://www.coursera.org/specializations/data-science-python) offered by the **University of Michigan**._
#
# ---

# %% [markdown]
# **Objective**: Train a Multinomial Naive Bayes classifier to detect spam text messages.

# %% [markdown]
# [Multinomial Naive Bayes](https://developer.ibm.com/tutorials/awb-classifying-data-multinomial-naive-bayes-algorithm/) is a probabilistic classifier that assumes features follow a multinomial distribution, making it ideal for discrete count data such as word frequencies in text classification.

# %% [markdown]
# ## Import libraries

# %%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from scipy.sparse import csr_matrix, hstack
import kagglehub
from kagglehub import KaggleDatasetAdapter
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# The [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) dataset is a widely used benchmark for text classification, specifically designed for identifying spam SMS messages. It contains a collection of 5,574 SMS messages in English, labeled as either “spam” or “non-spam”.

# %%
df = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS, "uciml/sms-spam-collection-dataset/versions/1", "spam.csv", pandas_kwargs={"encoding": "latin-1"})
df = df.iloc[:, :2].rename(columns={'v1': 'target', 'v2': 'text'})
df["target"] = df["target"].astype('category').cat.codes
df.head()

# %%
df.info()

# %% [markdown]
# ## Visualize the class distribution

# %%
target_feature = df.columns[0]
target_values = df[target_feature]
class_names = ["non-spam", "spam"]
labels, sizes = sorted(target_values.unique()), target_values.value_counts().sort_index()

fig, ax = plt.subplots()
ax.pie(sizes, textprops={'color': "w", 'fontsize': '12'}, autopct=lambda pct: "{:.2f}%\n({:d})".format(pct, round(pct/100 * sum(sizes))))
ax.legend([f"{i} ({class_names[i]})" for i in labels])
ax.set_title(target_feature)
plt.show()

# %% [markdown]
# ## Preprocess the dataset

# %% [markdown]
# ### Convert the messages to a matrix of token counts

# %% [markdown]
# Count vectorization is a method used in [Natural Language Processing (NLP)](https://en.wikipedia.org/wiki/Natural_language_processing) to convert text documents into numerical vectors based on the frequency of words or tokens. It involves tokenizing the text, which means breaking it down into individual words or tokens, and then counting the occurrences of each token in the document. This process results in a matrix where each row represents a document and each column represents a unique token, with the cell values indicating the frequency of each token in the corresponding document.

# %%
vectorizer = CountVectorizer()
vectorizer.fit(df['text'])

# %% [markdown]
# Tokens with the largest lengths:

# %%
tokens = [(token, len(token)) for token in vectorizer.vocabulary_.keys()]
print("There are {} unique tokens.".format(len(tokens)))
tokens = pd.DataFrame(sorted(tokens, key=lambda item: item[1], reverse=True), columns=["token", "length"])
tokens.head(10)

# %%
plt.figure()
sns.histplot(data=tokens, x="length", bins="doane")
plt.title("Distribution of token lengths")
plt.xlabel("Token length")
plt.yscale("log")
plt.show()

# %% [markdown]
# ### Get the length of the messages

# %%
df['length'] = df['text'].str.len()
nonspam_mean_length = df[df['target'] == 0]['length'].mean()
spam_mean_length = df[df['target'] == 1]['length'].mean()

print("Average length of spam messages: {:.2f}".format(spam_mean_length))
print("Average length of non-spam messages: {:.2f}".format(nonspam_mean_length))

# %%
plt.figure()
sns.histplot(data=df, x="length", hue="target", bins="doane")
plt.title("Distribution of message lengths")
plt.xlabel("Message length")
plt.yscale("log")
plt.show()

# %% [markdown]
# ### Get the number of digits in the messages

# %%
df['digits'] = df['text'].str.findall(r'\d').str.len()
nonspam_mean_digits = df[df['target'] == 0]['digits'].mean()
spam_mean_digits = df[df['target'] == 1]['digits'].mean()

print("Average number of digits in spam messages: {:.2f}".format(spam_mean_digits))
print("Average number of digits in not spam messages: {:.2f}".format(nonspam_mean_digits))

# %%
plt.figure()
sns.histplot(data=df, x="digits", hue="target", bins="doane")
plt.title("Distribution of message digit counts")
plt.xlabel("Message digit count")
plt.yscale("log")
plt.show()

# %% [markdown]
# ### Get the number of non-word characters in the messages

# %%
df['non_word'] = df['text'].str.findall(r'\W').str.len()
nonspam_mean_non_word = df[df['target'] == 0]['non_word'].mean()
spam_mean_non_word = df[df['target'] == 1]['non_word'].mean()

print("Average number of non-word characters in spam messages: {:.2f}".format(spam_mean_non_word))
print("Average number of non-word characters in non-spam messages: {:.2f}".format(nonspam_mean_non_word))

# %%
plt.figure()
sns.histplot(data=df, x="non_word", hue="target", bins="doane")
plt.title("Distribution of message non-word counts")
plt.xlabel("Message non-word count")
plt.yscale("log")
plt.show()

# %%
df.head()


# %%
def add_feature(X, feature_to_add):
    """
    Returns sparse feature matrix with added feature.
    feature_to_add can also be a list of features.
    """
    return hstack([X, csr_matrix(feature_to_add).T], 'csr')

X_vectorized = vectorizer.transform(df['text'])
X_vectorized = add_feature(X_vectorized, [df['length'], df['digits'], df['non_word']])

# %% [markdown]
# ## Split the dataset into training and test subsets

# %%
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, df['target'], random_state=0)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# %% [markdown]
# ## Train the model

# %%
classifier = MultinomialNB(alpha=1e-3)
classifier.fit(X_train, y_train)

# %% [markdown]
# ## Evalute the model

# %%
y_pred = classifier.predict(X_test)
print(classification_report(y_test, y_pred, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=[f"{i} ({class_names[i]})" for i in labels])
plt.grid(False)
plt.show()
