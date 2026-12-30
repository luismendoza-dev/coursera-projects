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
#     display_name: data-science-fundamentals-python-sql
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Teacher Evaluation

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/luismendoza-dev/coursera-projects/blob/main/data-science-fundamentals-python-sql/project-1.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png"/>Run in Google Colab</a>

# %% [markdown]
# ---
#
# _Based on an [exercise](https://github.com/luismendoza-dev/data-science-fundamentals-python-sql/blob/main/Statistics_for_Data_Science_with_Python/Week1/Labs/Descriptive_Statistics.ipynb) from the [Data Science Fundamentals with Python and SQL Specialization](https://www.coursera.org/specializations/data-science-fundamentals-python-sql) offered by **IBM**._
#
# ---

# %% [markdown]
# **Objective**: Perform an EDA on teacher evaluations and determine if there are external influences on their evaluation scores.

# %% [markdown]
# [Exploratory Data Analysis (EDA)](https://en.wikipedia.org/wiki/Exploratory_data_analysis) is an open-ended approach to examining a dataset using summary statistics and visualizations to uncover patterns, anomalies, and relationships before applying formal models.

# %% [markdown]
# ## Import libraries

# %%
from scipy.stats import norm, levene, ttest_ind, f_oneway, chi2_contingency, pearsonr
import statsmodels.api as sm
from statsmodels.formula.api import ols
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('whitegrid')

# %% [markdown]
# ## Load the dataset

# %%
file_url = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ST0151EN-SkillsNetwork/labs/teachingratings.csv'
df = pd.read_csv(file_url).loc[:, :"prof"]
df.head()

# %% [markdown]
# | Variable    | Description                                                                                                                                          |
# | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
# | minority    | Does the instructor belong to a minority (non-Caucasian) group?                                                                                      |
# | age         | The instructor's age                                                                                                                                  |
# | gender      | Indicating whether the instructor was male or female.                                                                                                |
# | credits     | Is the course a single-credit elective?                                                                                                              |
# | beauty      | Rating of the instructor's physical appearance by a panel of six students averaged across the six panelists and standardized to have a mean of zero. |
# | eval        | Course overall teaching evaluation score, on a scale of 1 (very unsatisfactory) to 5 (excellent).                                                    |
# | division    | Is the course an upper or lower division course?                                                                                                     |
# | native      | Is the instructor a native English speaker?                                                                                                          |
# | tenure      | Is the instructor on a tenure track?                                                                                                                 |
# | students    | Number of students that participated in the evaluation.                                                                                              |
# | allstudents | Number of students enrolled in the course.                                                                                                           |
# | prof        | Indicating instructor identifier.                                                                                                                    |

# %%
df.info()

# %% [markdown]
# ## Visualize the dataset

# %%
number_features = df.columns.size - 1
grid_columns = 3
grid_rows = -(-number_features // grid_columns) # ceiling division
fig, axs = plt.subplots(grid_rows, grid_columns, figsize=(15, 5 * grid_rows))

for ax, feature in zip(axs.flatten(), df.columns[:number_features]):
    if df[feature].dtype == 'O':
        value_counts = df[feature].value_counts().sort_index()
        labels, sizes = value_counts.keys(), value_counts.values
        sns.barplot(x=labels, y=sizes, hue=labels, ax=ax, legend=False)
        ax.set_xlabel("")
        ax.set_title(feature)
    else:
        sns.histplot(data=df, x=feature, ax=ax)
        ax.set_xlabel("")
        ax.set_title(feature)

for ax in axs.flatten()[number_features:]:
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Exploratory Data Analysis

# %% [markdown]
# ### Does the average beauty score vary by gender?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
gender_beauty_mean = df_subset.groupby('gender')["beauty"].mean().round(2)
print(gender_beauty_mean)

plt.figure()
sns.histplot(data=df_subset, x="beauty", hue="gender")
plt.axvline(gender_beauty_mean["female"], color="blue", linestyle='dashed', linewidth=2)
plt.axvline(gender_beauty_mean["male"], color="orange", linestyle='dashed', linewidth=2)
plt.show()

# %% [markdown]
# ### What percentage of men and women are tenured teachers?

# %%
gender_tenure_count = df[df.tenure == 'yes'].drop_duplicates(subset=['prof']).groupby('gender')["tenure"].count()
labels, sizes = gender_tenure_count.keys(), gender_tenure_count.values

fig, ax = plt.subplots()
ax.pie(sizes, textprops={'color': "w", 'fontsize': '12'}, autopct=lambda pct: "{:.2f}%\n({:d})".format(pct, round(pct/100 * sum(sizes))))
ax.legend(labels)
ax.set_title("Tenured teachers")
plt.show()

# %% [markdown]
# ### What percentage of teachers belonging to minority and non-minority groups are tenured?

# %%
minority_tenure_count = df[df.tenure == 'yes'].drop_duplicates(subset=['prof']).groupby('minority')["tenure"].count()
labels = ["non-minority" if i == "no" else "minority" for i in minority_tenure_count.keys()]
sizes = minority_tenure_count.values

fig, ax = plt.subplots()
ax.pie(sizes, textprops={'color': "w", 'fontsize': '12'}, autopct=lambda pct: "{:.2f}%\n({:d})".format(pct, round(pct/100 * sum(sizes))))
ax.legend(labels)
plt.title("Tenured teachers")
plt.show()

# %% [markdown]
# ### How does the age distribution differ between tenured and non-tenured teachers?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
tenure_age_mean = df_subset.groupby('tenure')["age"].mean().round(2)
print(tenure_age_mean)

plt.figure()
sns.histplot(data=df_subset, x="age", hue="tenure")
plt.axvline(tenure_age_mean["yes"], color="blue", linestyle="dashed", linewidth=2)
plt.axvline(tenure_age_mean["no"], color="orange", linestyle="dashed", linewidth=2)
plt.show()

# %% [markdown]
# ### What is the average evaluation score of tenured teachers?

# %%
tenure_eval_mean = df.groupby('tenure')["eval"].mean().round(2)
print(tenure_eval_mean)

plt.figure()
sns.histplot(data=df, x="eval", hue="tenure")
plt.axvline(tenure_eval_mean["yes"], color="blue", linestyle="dashed", linewidth=2)
plt.axvline(tenure_eval_mean["no"], color="orange", linestyle="dashed", linewidth=2)
plt.show()

# %% [markdown]
# ### Do teachers of lower-division courses receive higher average teaching evaluations?

# %%
division_eval_mean = df.groupby('division')["eval"].mean().round(2)
print(division_eval_mean)

plt.figure()
sns.histplot(data=df, x="eval", hue="division")
plt.axvline(division_eval_mean["lower"], color="orange", linestyle="dashed", linewidth=2)
plt.axvline(division_eval_mean["upper"], color="blue", linestyle="dashed", linewidth=2)
plt.show()

# %% [markdown]
# ### Do beauty scores vary according to course credits?

# %%
print(df.groupby('credits')["beauty"].describe().round(2).iloc[:, 1:])

plt.figure()
sns.boxplot(x="credits", y='beauty', hue="credits", data=df)
plt.show()

# %% [markdown]
# ### What is the number of courses taught by gender?

# %%
courses_gender_count = df["gender"].value_counts()
print(courses_gender_count)

plt.figure()
sns.countplot(data=df, x="gender", hue="gender")
plt.show()

# %% [markdown]
# ### What is the number of teachers by gender and tenure?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
gender_tenure_count = df_subset.groupby("gender")["tenure"].value_counts()
print(gender_tenure_count)

plt.figure()
sns.countplot(data=df_subset, x="gender", hue="tenure")
plt.show()

# %% [markdown]
# ### Does the average evaluation score vary by gender?

# %%
gender_eval_mean = df.groupby('gender')["eval"].mean().round(2)
print(gender_eval_mean)

plt.figure()
sns.histplot(data=df, x="eval", hue="gender")
plt.axvline(gender_eval_mean["female"], color="blue", linestyle='dashed', linewidth=2)
plt.axvline(gender_eval_mean["male"], color="orange", linestyle='dashed', linewidth=2)
plt.show()

# %% [markdown]
# ### What is the average age by gender?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
gender_eval_mean = df_subset.groupby('gender')["age"].mean().round(2)
print(gender_eval_mean)

plt.figure()
sns.histplot(data=df_subset, x="age", hue="gender")
plt.axvline(gender_eval_mean["female"], color="blue", linestyle='dashed', linewidth=2)
plt.axvline(gender_eval_mean["male"], color="orange", linestyle='dashed', linewidth=2)
plt.show()

# %% [markdown]
# ### What is the average age of teachers in each gender and tenure status group?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
print(df_subset.groupby(['tenure', "gender"])["age"].describe().round(2).iloc[:, 1:])

plt.figure()
sns.boxplot(x="tenure", y="age", hue="gender", data=df_subset)
plt.show()

# %% [markdown]
# ### Do native teachers have higher beauty scores?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
native_beauty_mean = df_subset.groupby('native')["beauty"].mean().round(2)
print(native_beauty_mean)

plt.figure()
sns.histplot(data=df_subset, x="beauty", hue="native")
plt.axvline(native_beauty_mean["yes"], color="blue", linestyle="dashed", linewidth=2)
plt.axvline(native_beauty_mean["no"], color="orange", linestyle="dashed", linewidth=2)
plt.show()

# %% [markdown]
# ### What is the average age of teachers belonging to minority and non-minority groups?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
print(df_subset.groupby(["minority"])["age"].describe().round(2).iloc[:, 1:])

plt.figure()
sns.boxplot(x="minority", y="age", hue="minority", data=df_subset)
plt.show()

# %% [markdown]
# ### What is the number of teachers by gender belonging to minority and non-minority groups?

# %%
df_subset = df.drop_duplicates(subset=['prof'])
gender_minority_count = df_subset.groupby("gender")["minority"].value_counts()
print(gender_minority_count)

plt.figure()
sns.countplot(data=df_subset, x="gender", hue="minority")
plt.show()

# %% [markdown]
# ### What is the probability of obtaining an evaluation score higher than 4.5?

# %%
eval_statistics = df["eval"].describe().round(2).iloc[1:]
probability = norm.cdf((4.5 - eval_statistics["mean"]) / eval_statistics["std"])
print(eval_statistics)
print("\n\033[1mProbability\033[0m = {:.2f}%".format(100*(1 - probability)))

plt.figure()
sns.boxplot(x='eval', data=df)
plt.show()

# %% [markdown]
# ### What is the probability of receiving an evaluation score higher than 3.5 and lower than 4.5?

# %%
probability_1 = norm.cdf((3.5 - eval_statistics["mean"]) / eval_statistics["std"])
probability_2 = norm.cdf((4.5 - eval_statistics["mean"]) / eval_statistics["std"])
print("\033[1mProbability\033[0m = {:.2f}%".format(100*(probability_2 - probability_1)))

# %% [markdown]
# ### Does gender influence teacher evaluation scores?

# %% [markdown]
# The following assumptions must be met when using [t-test](https://en.wikipedia.org/wiki/Student's_t-test) for independent samples:
#
# * One independent, categorical variable with two levels or groups.
# * One dependent continuous variable.
# * There is no relationship between the observations in each group.
# * The dependent variable must follow a normal distribution.
# * Assumption of homogeneity of variance.
#
# State the hypothesis:
#
# * $H_0: µ_1 = µ_2$ (There is no difference in evaluation scores between male and females)
# * $H_1: µ_1 ≠ µ_2$ (There is a difference in evaluation scores between male and females)

# %%
df.groupby("gender")["eval"].describe()

# %% [markdown]
# Use the [Levene's test](https://en.wikipedia.org/wiki/Levene's_test) to test the null hypothesis that all input samples are from populations with equal variances.

# %%
levene(df[df['gender'] == 'female']['eval'],  df[df['gender'] == 'male']['eval'], center='mean')

# %% [markdown]
# Since the [p-value](https://en.wikipedia.org/wiki/P-value) is greater than 0.05, we can assume equality of variance.

# %%
ttest_ind(df[df['gender'] == 'female']['eval'],  df[df['gender'] == 'male']['eval'], equal_var=True)

# %% [markdown]
# **ANSWER: _Since the p-value is less than 0.05, we can reject the null hypothesis as there is enough proof that there is a statistical difference in teaching evaluations based on gender._**

# %% [markdown]
# ### Do beauty scores vary by age?

# %% [markdown]
# The data must be grouped into categories as the one-way [Analysis of variance (ANOVA)](https://en.wikipedia.org/wiki/Analysis_of_variance) can't work with continuous variable, then the categories will be teachers that are:
#
# * 40 years old or younger.
# * Between 40 and 60 years old.
# * 60 years old or older.
#
# State the hypothesis:
#
# * $H_0: µ_1 = µ_2 = µ_3$ (The three population means are equal)
# * $H_1:$ At least one of the means differ.

# %%
df.loc[(df['age'] <= 40), 'age_group'] = '40 years old or younger'
df.loc[(df['age'] > 40) & (df['age'] < 60), 'age_group'] = 'between 40 and 60 years old'
df.loc[(df['age'] >= 60), 'age_group'] = '60 years old or older'

# %%
df.groupby("age_group")["beauty"].describe()

# %% [markdown]
# Test for equality of variance.

# %%
levene(df[df['age_group'] == '40 years old or younger']['beauty'],
        df[df['age_group'] == 'between 40 and 60 years old']['beauty'],
        df[df['age_group'] == '60 years old or older']['beauty'],
        center='mean')

# %% [markdown]
# Since the [p-value](https://en.wikipedia.org/wiki/P-value) is less than 0.05, the variances are not equal.

# %%
f_oneway(df[df['age_group'] == '40 years old or younger']['beauty'],
            df[df['age_group'] == 'between 40 and 60 years old']['beauty'],
            df[df['age_group'] == '60 years old or older']['beauty'])

# %% [markdown]
# **ANSWER: _Since the p-value is less than 0.05, we reject the null hypothesis as there is significant evidence that at least one of the means differs._**

# %% [markdown]
# ### Do teaching evaluation scores vary by age?

# %% [markdown]
# State the hypothesis:
#
# * $H_0: µ_1 = µ_2 = µ_3$ (The three population means are equal)
# * $H_1:$ At least one of the means differ.

# %%
df.groupby("age_group")["eval"].describe()

# %%
levene(df[df['age_group'] == '40 years old or younger']['eval'],
        df[df['age_group'] == 'between 40 and 60 years old']['eval'],
        df[df['age_group'] == '60 years old or older']['eval'],
        center='mean')

# %%
f_oneway(df[df['age_group'] == '40 years old or younger']['eval'],
        df[df['age_group'] == 'between 40 and 60 years old']['eval'],
        df[df['age_group'] == '60 years old or older']['eval'])

# %% [markdown]
# **ANSWER: _Since the p-value is greater than 0.05, we cannot reject the null hypothesis as there is no significant evidence that at least one of the means differs._**

# %% [markdown]
# ### Is tenure status associated with gender?

# %% [markdown]
# State the hypothesis:
#
# * $H_0:$ The proportion of teachers who are tenured is independent of gender.
# * $H_1:$ The proportion of teachers who are tenured is associated with gender.

# %%
cross_tenure_gender = pd.crosstab(df['tenure'], df['gender'])
cross_tenure_gender

# %% [markdown]
# A [chi-squared test](https://en.wikipedia.org/wiki/Chi-squared_test) is a statistical hypothesis test used in the analysis of contingency tables when the sample sizes are large.

# %%
chi2_contingency(cross_tenure_gender, correction=False)

# %% [markdown]
# **ANSWER: _Since the p-value is greater than 0.05, we cannot reject the null hypothesis as there is no sufficient evidence that teachers are tenured as a result of gender._**

# %% [markdown]
# ### Is teaching evaluation score correlated with beauty score?

# %% [markdown]
# State the hypothesis:
#
# * $H_0:$ Teaching evaluation score is not correlated with beauty score.
# * $H_1:$ Teaching evaluation score is correlated with beauty score.

# %%
sns.lmplot(data=df, x="beauty", y="eval", line_kws={"color": "red"})
plt.show()

# %% [markdown]
# The [Pearson correlation coefficient (PCC)](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient) is a correlation coefficient that measures linear correlation between two sets of data.

# %%
pearsonr(df['beauty'], df['eval'])

# %% [markdown]
# **ANSWER: _Since the p-value is less than 0.05, we reject the null hypothesis as there exists a relationship between beauty and teaching evaluation score._**

# %% [markdown]
# ### Are teaching evaluation scores associated with tenure status?

# %% [markdown]
# State the hypothesis
#
# * $H_0: µ_1 = µ_2$ (There is no difference in evaluation scores between tenured and non-tenured teachers)
# * $H_1: µ_1 ≠ µ_2$ (There is a difference in evaluation scores between tenured and non-tenured teachers)

# %%
df.groupby("tenure")["eval"].describe()

# %%
ttest_ind(df[df['tenure'] == 'yes']['eval'], df[df['tenure'] == 'no']['eval'], equal_var=True)

# %% [markdown]
# **ANSWER: _Since the p-value is less than 0.05, we reject the null hypothesis as there evidence that being tenured affects teaching evaluation scores._**

# %% [markdown]
# ### Is teachers’ age associated with tenure status?

# %% [markdown]
# State the hypothesis:
#
# * $H_0:$ There is no association between age and tenure status.
# * $H_1:$ There is an association between age and tenure status.

# %%
cross_tenure_age = pd.crosstab(df['tenure'], df['age_group'])
cross_tenure_age

# %%
chi2_contingency(cross_tenure_age, correction=True)

# %% [markdown]
# **ANSWER: _Since the p-value is less than 0.05, we reject the null hypothesis as there is evidence of an association between age and tenure._**

# %% [markdown]
# ### Is there an association between visible minorities and tenure status?

# %% [markdown]
# State the hypothesis:
#
# * $H_0:$ There is no association between tenure status and visible minorities.
# * $H_1:$ There is an association between tenure status and visible minorities.

# %%
cross_minority_tenure = pd.crosstab(df['minority'], df['tenure'])
cross_minority_tenure

# %%
chi2_contingency(cross_minority_tenure, correction=True)

# %% [markdown]
# **ANSWER: _Since the p-value is greater than 0.05, we cannot reject the null hypothesis as there is no evidence of an association between visible minorities and tenure._**

# %% [markdown]
# ### Does gender influence teaching evaluation scores?

# %% [markdown]
# State the hypothesis:
#
# * $H_0: β_1$ = 0 (Gender has no effect on teaching evaluation scores)
# * $H_1: β_1$ is not equal to 0 (Gender has an effect on teaching evaluation scores)

# %%
# X is the input variables (or independent variables)
X = df['gender'].map({"female": 1, "male": 0})

# y is the target/dependent variable
y = df['eval']

# Add an intercept (beta_0) to our model
X = sm.add_constant(X) 

# Ordinary Least Squares
model = sm.OLS(y, X).fit() 

# Print out the statistics
model.summary()

# %% [markdown]
# **ANSWER: _Since the p-value is less than 0.05, we reject the null hypothesis as there is evidence that there is a difference in mean evaluation scores based on gender. The coefficient `-0.1680` means that fwomen score 0.168 less than men._**

# %% [markdown]
# ### Do beauty scores vary by age?

# %% [markdown]
# State the hypothesis:
#
# * $H_0: µ_1 = µ_2 = µ_3$ (The three population means are equal)
# * $H_1:$ At least one of the means differ.

# %%
model = ols('beauty ~ age_group', data=df).fit()
anova_table = sm.stats.anova_lm(model)
anova_table

# %% [markdown]
# **ANSWER: _Since the p-value is less than 0.05, we reject the null hypothesis as there is significant evidence that at least one of the means differs._**

# %% [markdown]
# ### Does tenure status influence beauty scores?

# %% [markdown]
# State the hypothesis:
#
# * $H_0:$ The average beauty scores for tenured and non-tenured instructors are equal.
# * $H_1:$ There is a difference in the average beauty scores for tenured and non-tenured instructors.

# %%
# X is the input variables (or independent variables)
X = df['tenure'].map({"yes": 1, "no": 0})

# y is the target/dependent variable
y = df['beauty']

# Add an intercept (beta_0) to our model
X = sm.add_constant(X) 

# Ordinary Least Squares
model = sm.OLS(y, X).fit() 

# Print out the statistics
model.summary()

# %% [markdown]
# **ANSWER: _Since the p-value is greater than 0.05, we cannot reject the null hypothesis as there is no evidence that the mean difference of tenured and untenured instructors are different._**

# %% [markdown]
# ### Are more students assigned to native teachers?

# %% [markdown]
# State the hypothesis:
#
# * $H_0:$ The average number of students assigned to native english speakers vs non-native english speakers are equal.
# * $H_1:$ There is a difference in the average number of students assigned to native english speakers vs non-native english speakers.

# %%
# X is the input variables (or independent variables)
X = df["native"].map({"yes": 1, "no": 0})

# y is the target/dependent variable
y = df['allstudents']

# Add an intercept (beta_0) to our model
X = sm.add_constant(X) 

# Ordinary Least Squares
model = sm.OLS(y, X).fit() 

# Print out the statistics
model.summary()

# %% [markdown]
# **ANSWER: _Since the p-value is greater than 0.05, we cannot reject the null hypothesis as there is no evidence that being a native english speaker or a non-native english speaker affects the number of students assigned._**
