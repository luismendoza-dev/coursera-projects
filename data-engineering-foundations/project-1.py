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
#     display_name: data-engineering-foundations
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Chicago Indicators

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/luismendoza-dev/coursera-projects/blob/main/data-engineering-foundations/project-1.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png"/>Run in Google Colab</a>

# %% [markdown]
# ---
#
# _Based on an [exercise](https://github.com/luismendoza-dev/data-engineering-foundations/blob/main/Databases_and_SQL_for_Data_Science_with_Python/Week5/Labs/mod5_final_project.ipynb) from the [Data Engineering Foundations Specialization](https://www.coursera.org/specializations/data-engineering-foundations) offered by **IBM**._
#
# ---

# %% [markdown]
# **Objective**: Perform an EDA on real datasets that address various topics related to the city of Chicago using SQLite statements.

# %% [markdown]
# [Exploratory Data Analysis (EDA)](https://en.wikipedia.org/wiki/Exploratory_data_analysis) is an open-ended approach to examining a dataset using summary statistics and visualizations to uncover patterns, anomalies, and relationships before applying formal models.
#
# [SQLite](https://en.wikipedia.org/wiki/SQLite) is a self-contained, serverless, zero-configuration SQL database engine implemented as an in-process library that stores an entire database in a single cross-platform file. It's not suited for high-concurrency multi-writer scenarios or networked access.
#
# The most common SQLite statements are SELECT, INSERT, UPDATE, DELETE, CREATE TABLE, ALTER TABLE, and DROP TABLE. ⁠
#
# - **SELECT** — reads rows from a table; the command you write most often. ⁠
# - **INSERT INTO** — adds new rows to a table. ⁠
# - **UPDATE** — changes values in existing rows (always use a WHERE clause). ⁠
# - **DELETE FROM** — removes rows matching a condition. ⁠
# - **CREATE TABLE** — defines a new table and its columns. ⁠
# - **ALTER TABLE** — adds or renames a column, or renames a table. ⁠
# - **DROP TABLE** — deletes a table and all its data. ⁠
#
# These span three groups: DDL (CREATE TABLE, ALTER TABLE, DROP TABLE) for structure, DML (INSERT, UPDATE, DELETE) for row changes, and DQL (SELECT) for reading data. 

# %% [markdown]
# ## Import libraries

# %%
import pandas as pd
import sqlite3
import folium
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %%
census_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DB0201EN-SkillsNetwork/labs/FinalModule_Coursera_V5/data/ChicagoCensusData.csv"
schools_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DB0201EN-SkillsNetwork/labs/FinalModule_Coursera_V5/data/ChicagoPublicSchools.csv"
crime_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DB0201EN-SkillsNetwork/labs/FinalModule_Coursera_V5/data/ChicagoCrimeData.csv"

df_census = pd.read_csv(census_url)
df_schools = pd.read_csv(schools_url)
df_crime = pd.read_csv(crime_url)

# %% [markdown]
# ### 1. Socioeconomic Indicators in Chicago
#
# This dataset contains a selection of six socioeconomic indicators of public health significance and a `hardship index`, for each Chicago community area, for the years 2008 – 2012.
#
# A detailed description of this dataset and the original dataset can be obtained from the [Chicago Data Portal](https://data.cityofchicago.org/Health-Human-Services/Census-Data-Selected-socioeconomic-indicators-in-C/kn9c-c2s2).

# %%
df_census.head()

# %%
df_census.info()

# %% [markdown]
# ### 2. Chicago Public Schools
#
# This dataset shows all school level performance data used to create CPS School Report Cards for the 2011-2012 school year.
#
# A detailed description of this dataset and the original dataset can be obtained from the [Chicago Data Portal](https://data.cityofchicago.org/Education/Chicago-Public-Schools-Progress-Report-Cards-2011-/9xs2-f89t).

# %%
df_schools.head()

# %%
df_schools.info()

# %% [markdown]
# ### 3. Chicago Crime Data
#
# This dataset reflects reported incidents of crime (with the exception of murders where data exists for each victim) that occurred in the City of Chicago from 2001 to present, minus the most recent seven days.
#
# A detailed description of this dataset and the original dataset can be obtained from the [Chicago Data Portal](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-present/ijzp-q8t2).

# %%
df_crime.head()

# %%
df_crime.info()

# %% [markdown]
# Write records stored in DataFrames to SQL databases.

# %%
con = sqlite3.connect(":memory:")
cur = con.cursor()

df_census.to_sql("CHICAGO_CENSUS_DATA", con, if_exists='replace', index=False, method="multi");
df_schools.to_sql("CHICAGO_PUBLIC_SCHOOLS", con, if_exists='replace', index=False, method="multi");
df_crime.to_sql("CHICAGO_CRIME_DATA", con, if_exists='replace', index=False, method="multi");

# %% [markdown]
# ## Exploratory Data Analysis

# %% [markdown]
# ### Visualize the location of public schools and the places where crimes occurred

# %% [markdown]
# Red markers indicate where crimes occurred, while blue markers indicate the location of public schools.

# %%
map = folium.Map(location=[41.88, -87.62], zoom_start=12)
feature_group = folium.FeatureGroup()

for point in df_schools[["Latitude", "Longitude"]].dropna().to_numpy():
    feature_group.add_child(folium.Marker(point, popup='School', icon=folium.Icon(color='blue')))

for point in df_crime[["LATITUDE", "LONGITUDE"]].dropna().to_numpy():
    feature_group.add_child(folium.Marker(point, popup='Crime', icon=folium.Icon(color='red')))

map.add_child(feature_group)
map

# %% [markdown]
# ### What percentage of community areas have a hardship index above 50?

# %%
query = """
            SELECT (COUNT(CASE WHEN HARDSHIP_INDEX > 50 THEN 1 END) * 100 / COUNT(*)) || '%' AS Percentage
            FROM CHICAGO_CENSUS_DATA
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which community areas have the highest and lowest difficulty index?

# %%
query = """
            SELECT COMMUNITY_AREA_NAME, HARDSHIP_INDEX
            FROM CHICAGO_CENSUS_DATA
            WHERE HARDSHIP_INDEX IN ((SELECT MAX(HARDSHIP_INDEX) FROM CHICAGO_CENSUS_DATA),
                                     (SELECT MIN(HARDSHIP_INDEX) FROM CHICAGO_CENSUS_DATA))
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which community areas have per-capita incomes above $50,000?

# %%
query = """
            SELECT COMMUNITY_AREA_NAME, PER_CAPITA_INCOME
            FROM CHICAGO_CENSUS_DATA
            WHERE PER_CAPITA_INCOME > 50000
            ORDER BY PER_CAPITA_INCOME DESC
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What is the relationship between the `PER_CAPITA_INCOME` and `HARDSHIP_INDEX`?

# %%
query = """
            SELECT PER_CAPITA_INCOME, HARDSHIP_INDEX
            FROM CHICAGO_CENSUS_DATA
        """

plt.figure()
sns.scatterplot(x="PER_CAPITA_INCOME", y="HARDSHIP_INDEX", data=pd.read_sql_query(query, con))
plt.show()

# %% [markdown]
# ### How many schools of each type are there?

# %%
query = """
            SELECT "Elementary, Middle, or High School", COUNT(*) 
            FROM CHICAGO_PUBLIC_SCHOOLS 
            GROUP BY "Elementary, Middle, or High School"
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which schools have the highest and lowest safety scores?

# %%
query = """
            SELECT NAME_OF_SCHOOL, SAFETY_SCORE
            FROM CHICAGO_PUBLIC_SCHOOLS
            WHERE SAFETY_SCORE IN ((SELECT MAX(SAFETY_SCORE) FROM CHICAGO_PUBLIC_SCHOOLS),
                                   (SELECT MIN(SAFETY_SCORE) FROM CHICAGO_PUBLIC_SCHOOLS))
            ORDER BY SAFETY_SCORE ASC
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which five schools have the lowest safety scores?

# %%
query = """
            SELECT NAME_OF_SCHOOL, SAFETY_SCORE 
            FROM CHICAGO_PUBLIC_SCHOOLS
            WHERE SAFETY_SCORE IS NOT NULL
            ORDER BY SAFETY_SCORE ASC
            LIMIT 5
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which five schools have the highest average student attendance?

# %%
query = """ 
            SELECT NAME_OF_SCHOOL, AVERAGE_STUDENT_ATTENDANCE
            FROM CHICAGO_PUBLIC_SCHOOLS
            ORDER BY AVERAGE_STUDENT_ATTENDANCE DESC
            LIMIT 5
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which schools have an average student attendance below 70%?

# %%
query = """ 
            SELECT NAME_OF_SCHOOL, AVERAGE_STUDENT_ATTENDANCE
            FROM CHICAGO_PUBLIC_SCHOOLS
            WHERE AVERAGE_STUDENT_ATTENDANCE < 70
            ORDER BY AVERAGE_STUDENT_ATTENDANCE
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What is the hardship index for the five community areas with the lowest college enrollment?

# %%
query = """ 
            SELECT CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NAME, HARDSHIP_INDEX, SUM(COLLEGE_ENROLLMENT)
            FROM CHICAGO_CENSUS_DATA, CHICAGO_PUBLIC_SCHOOLS
            WHERE CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NUMBER = CHICAGO_PUBLIC_SCHOOLS.COMMUNITY_AREA_NUMBER
            GROUP BY CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NAME
            ORDER BY SUM(COLLEGE_ENROLLMENT) ASC
            LIMIT 5
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What is the hardship index for the five community areas with the highest total college enrollment?

# %%
query = """ 
            SELECT CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NAME, HARDSHIP_INDEX, SUM(COLLEGE_ENROLLMENT)
            FROM CHICAGO_CENSUS_DATA, CHICAGO_PUBLIC_SCHOOLS
            WHERE CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NUMBER = CHICAGO_PUBLIC_SCHOOLS.COMMUNITY_AREA_NUMBER
            GROUP BY CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NAME
            ORDER BY SUM(COLLEGE_ENROLLMENT) DESC
            LIMIT 5
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which community areas have a per-capita income below $11,000?

# %%
query = """
            SELECT COMMUNITY_AREA_NAME, PER_CAPITA_INCOME
            FROM CHICAGO_CENSUS_DATA
            WHERE PER_CAPITA_INCOME < 11000
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What are the case numbers for crimes involving minors?

# %%
query = """
            SELECT CASE_NUMBER, DESCRIPTION
            FROM CHICAGO_CRIME_DATA
            WHERE DESCRIPTION LIKE '%MINOR%'     
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What are the kidnapping crimes involving a child?

# %%
query = """
            SELECT CASE_NUMBER, PRIMARY_TYPE, DESCRIPTION
            FROM CHICAGO_CRIME_DATA
            WHERE PRIMARY_TYPE == "KIDNAPPING" AND DESCRIPTION LIKE '%CHILD%'    
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What kind of crimes were reported in schools?

# %%
query = """
            SELECT PRIMARY_TYPE, LOCATION_DESCRIPTION
            FROM CHICAGO_CRIME_DATA
            WHERE LOCATION_DESCRIPTION LIKE '%SCHOOL%'   
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What is the average safety score for each type of school?

# %%
query = """
            SELECT "Elementary, Middle, or High School", AVG(SAFETY_SCORE)
            FROM CHICAGO_PUBLIC_SCHOOLS
            GROUP BY "Elementary, Middle, or High School"
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### What are the five community areas with the highest percentage of households below the poverty line?

# %%
query = """
            SELECT COMMUNITY_AREA_NAME, PERCENT_HOUSEHOLDS_BELOW_POVERTY
            FROM CHICAGO_CENSUS_DATA
            ORDER BY PERCENT_HOUSEHOLDS_BELOW_POVERTY DESC 
            LIMIT 5
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which community areas are the most crime prone?

# %%
query = """
            SELECT CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NAME, COUNT(CHICAGO_CRIME_DATA.COMMUNITY_AREA_NUMBER) AS FREQUENCY
            FROM CHICAGO_CRIME_DATA, CHICAGO_CENSUS_DATA
            WHERE CHICAGO_CRIME_DATA.COMMUNITY_AREA_NUMBER == CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NUMBER
            GROUP BY CHICAGO_CRIME_DATA.COMMUNITY_AREA_NUMBER
            ORDER BY FREQUENCY DESC 
            LIMIT 5
        """

pd.read_sql_query(query, con)

# %% [markdown]
# ### Which community areas have the lowest number of crimes?

# %%
query = """
            SELECT CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NAME, COUNT(CHICAGO_CRIME_DATA.COMMUNITY_AREA_NUMBER) AS FREQUENCY
            FROM CHICAGO_CRIME_DATA, CHICAGO_CENSUS_DATA
            WHERE CHICAGO_CRIME_DATA.COMMUNITY_AREA_NUMBER == CHICAGO_CENSUS_DATA.COMMUNITY_AREA_NUMBER
            GROUP BY CHICAGO_CRIME_DATA.COMMUNITY_AREA_NUMBER
            ORDER BY FREQUENCY ASC
            LIMIT 5
        """

pd.read_sql_query(query, con)
