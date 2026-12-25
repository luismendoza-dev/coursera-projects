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
# # Blight Violations in the City of Detroit

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/luismendoza-dev/coursera-projects/blob/main/applied-data-science-python/project-4.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png"/>Run in Google Colab</a>

# %% [markdown]
# ---
#
# _Based on an [exercise](https://github.com/luismendoza-dev/applied-data-science-python/blob/main/Applied_Machine_Learning_in_Python/Week4/Labs/Assignment%204.ipynb) from the [Applied Data Science with Python Specialization](https://www.coursera.org/specializations/data-science-python) offered by the **University of Michigan**._
#
# ---

# %% [markdown]
# **Objective**: Train a Random Forest classifier to predict whether a given blight ticket will be paid on time.

# %% [markdown]
# [Random forest](https://en.wikipedia.org/wiki/Random_forest) is an ensemble learning method that builds many decision trees on random data subsets and combines their predictions. ⁠In the case of classification, the majority vote (or averaged class probabilities) of all trees determines the predicted class.

# %% [markdown]
# ## Import libraries

# %%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_curve, roc_auc_score
import folium
import kagglehub
import seaborn as sns
import matplotlib.pyplot as plt
sns.set_style('whitegrid')

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# [Blight violations](https://data.detroitmi.gov/datasets/detroitmi::blight-violations/about) are issued by the city to individuals who allow their properties to remain in a deteriorated condition. Every year, the city of Detroit issues millions of dollars in fines to residents and every year, many of these fines remain unpaid. Enforcing unpaid blight fines is a costly and tedious process.
#
# Each row of the dataset corresponds to a single blight ticket, and includes information about when, why, and to whom each ticket was issued. The target variable is compliance, which is `True` if the ticket was paid early, on time, or within one month of the hearing data, `False` if the ticket was paid after the hearing date or not at all, and `Null` if the violator was found not responsible.
#
# File descriptions:
#
# - train.csv -> the dataset (all tickets issued 2004-2011)
# - addresses.csv & latlons.csv -> mapping from ticket id to addresses, and from addresses to lat/lon coordinates. 
#
# Data fields:
#
# - ticket_id -> unique identifier for tickets
# - agency_name -> Agency that issued the ticket
# - inspector_name -> Name of inspector that issued the ticket
# - violator_name -> Name of the person/organization that the ticket was issued to
# - violation_street_number, violation_street_name, violation_zip_code -> Address where the violation occurred
# - mailing_address_str_number, mailing_address_str_name, city, state, zip_code, non_us_str_code, country -> Mailing address of the violator
# - ticket_issued_date -> Date and time the ticket was issued
# - hearing_date -> Date and time the violator's hearing was scheduled
# - violation_code, violation_description -> Type of violation
# - disposition -> Judgment and judgement type
# - fine_amount -> Violation fine amount, excluding fees
# - admin_fee -> $20 fee assigned to responsible judgments
# - state_fee -> $10 fee assigned to responsible judgments
# - late_fee -> 10% fee assigned to responsible judgments
# - discount_amount -> discount applied, if any
# - clean_up_cost -> DPW clean-up or graffiti removal cost
# - judgment_amount -> Sum of all fines and fees
# - grafitti_status -> Flag for graffiti violations
# - payment_amount -> Amount paid, if any
# - payment_date -> Date payment was made, if it was received
# - payment_status -> Current payment status as of Feb 1 2017
# - balance_due -> Fines and fees still owed
# - collection_status -> Flag for payments in collections
# - compliance [target variable for prediction] 
#     - Null = Not responsible
#     - 0 = Responsible, non-compliant
#     - 1 = Responsible, compliant
# - compliance_detail -> More information on why each ticket was marked compliant or non-compliant
#
# **Note**: All tickets where the violators were found not responsible are not considered for the prediction task.

# %%
output_dir="/tmp/property-maintenance-blight-ticket-compliance"
kagglehub.dataset_download("arjunbhaybhang/property-maintenance-blight-ticket-compliance", output_dir=output_dir)

# %%
df_data = pd.read_csv(f'{output_dir}/train.csv', encoding='cp1252', low_memory=False)
df_data.head()

# %%
df_addresses = pd.read_csv(f'{output_dir}/addresses.csv')
df_addresses.head()

# %%
df_latlons = pd.read_csv(f'{output_dir}/latlons.csv')
df_latlons.head()

# %% [markdown]
# ## Preprocess the dataset

# %%
df_preprocessed = df_data.merge(df_addresses.merge(df_latlons, on="address"), on="ticket_id")

irrelevant_features = ['ticket_id', 'inspector_name', 'violator_name', 'violation_street_number', 'violation_street_name', 'violation_zip_code',
                       'mailing_address_str_number', 'mailing_address_str_name', 'city', 'state', 'zip_code', 'non_us_str_code', 'country',
                       'ticket_issued_date', 'hearing_date', 'violation_description', 'violation_code', 'admin_fee', 'state_fee', 'clean_up_cost',
                       'grafitti_status', 'payment_amount', 'balance_due', 'payment_date', 'collection_status', 'compliance_detail', 'address']

df_preprocessed = df_preprocessed[df_preprocessed['country'] == "USA"].drop(irrelevant_features, axis=1).dropna()
df_preprocessed = pd.get_dummies(df_preprocessed, drop_first=True)
df_preprocessed.head()

# %%
df_preprocessed.info()

# %% [markdown]
# ## Visualize the class distribution

# %%
target_feature = df_preprocessed.columns[4]
target_values = df_preprocessed[target_feature]
class_names = ["non-compliant", "compliant"]
labels, sizes = sorted(target_values.unique()), target_values.value_counts().sort_index()

fig, ax = plt.subplots(figsize=(6, 6))
ax.pie(sizes, textprops={'color': "w", 'fontsize': '12'}, autopct=lambda pct: "{:.2f}%\n({:d})".format(pct, round(pct/100 * sum(sizes))))
ax.legend([f"{int(i)} ({class_names[int(i)]})" for i in labels])
ax.set_title(target_feature)
plt.show()

# %% [markdown]
# ## Visualize the location of some samples

# %% [markdown]
# Red markers indicate `compliant` tickets, while blue markers indicate `non-compliant` tickets.

# %%
map = folium.Map(location=[42.36, -83.10], zoom_start=12)
feature_group = folium.FeatureGroup()
df_sample = df_preprocessed.sample(n=1000)

for point, compliance in zip(df_sample[["lat", "lon"]].to_numpy().tolist(), df_sample["compliance"].tolist()):
    params = ("compliant", "red") if compliance else ("non-compliant", "blue")
    feature_group.add_child(folium.Marker(point, popup=params[0], icon=folium.Icon(color=params[1])))

map.add_child(feature_group)
map

# %% [markdown]
# ## Split the dataset into training and test subsets

# %%
X = df_preprocessed.drop("compliance", axis=1)
y = df_preprocessed["compliance"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# %% [markdown]
# ##  Train the model

# %%
random_forest_classifier = RandomForestClassifier(random_state=42)
random_forest_classifier.fit(X_train, y_train)

# %% [markdown]
# ## Evaluate the model

# %%
y_pred = random_forest_classifier.predict(X_test)
print(classification_report(y_test, y_pred, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=[f"{int(i)} ({class_names[int(i)]})" for i in labels])
plt.grid(False)
plt.show()

# %% [markdown]
# A [ROC curve](https://en.wikipedia.org/wiki/Receiver_operating_characteristic) is a graphical plot used to illustrate the diagnostic ability of a binary classifier model at various threshold settings. It plots the true positive rate (TPR) against the false positive rate (FPR) at each threshold value. The curve helps in understanding how well the model can distinguish between the positive and negative classes across all possible classification thresholds.
#
# In the context of binary classification, the ROC curve can be used to evaluate the performance of a model by measuring the area under the curve (AUC), which summarizes the classifier's ability to discriminate between positive and negative classes. A higher AUC indicates better performance, with a perfect model having an AUC of 1 and a random model having an AUC of 0.5.
#
# However, it's important to note that the ROC curve and its AUC don't capture certain aspects of performance, such as precision and recall values, and sometimes the inclusion of areas with low sensitivity and specificity can distort the overall performance assessment.

# %%
y_proba = random_forest_classifier.predict_proba(X_test)[:, -1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
auc = roc_auc_score(y_test, y_proba)

plt.figure()
plt.plot(fpr, tpr)
plt.fill_between(fpr, tpr, alpha=0.25)
plt.title('ROC curve')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.text(0.5, 0.5, f'AUC = {auc:.4f}', fontsize=12, bbox=dict(facecolor='white', alpha=0.5))
plt.show()
