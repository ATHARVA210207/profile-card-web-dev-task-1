import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud


df = pd.read_csv('netflix_titles.csv')

print("--- First 10 Rows ---")
print(df.head(10))

print("\n--- Dataset Info ---")
df.info() 
print("\n--- Basic Statistics ---")
print(df.describe(include='all'))

df.drop_duplicates(subset='show_id', inplace=True)

df.drop(columns=['description'], inplace=True)


print("\n--- Missing Values Before Cleaning ---")
print(df.isnull().sum())

df['country'] = df['country'].fillna('Unknown')
df['director'] = df['director'].fillna('No Director Listed')

def extract_duration(row):
    try:
        val = str(row['duration']).split(' ')[0]
        if row['type'] == 'Movie':
            return int(val), np.nan
        else:
            return np.nan, int(val)
    except:
        return np.nan, np.nan

df[['duration_minutes', 'seasons']] = df.apply(
    lambda x: pd.Series(extract_duration(x)), axis=1
)

df['Is_Recent'] = df['release_year'].apply(lambda x: 1 if x >= 2015 else 0)


plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='type', palette='viridis')
plt.title('Distribution of Content Types (Movies vs TV Shows)')
plt.show()


plt.figure(figsize=(10, 6))
sns.histplot(df['release_year'], bins=30, kde=True, color='blue')
plt.title('Content Release Trends Over Years')
plt.show()


plt.figure(figsize=(12, 6))
top_countries = df['country'].value_counts().head(10)
sns.barplot(x=top_countries.values, y=top_countries.index, palette='magma')
plt.title('Top 10 Countries by Content Count')
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(data=df[df['type'] == 'Movie'], x='Is_Recent', y='duration_minutes')
plt.title('Movie Durations: Recent vs Older')
plt.xticks([0, 1], ['Older (<2015)', 'Recent (>=2015)'])
plt.show()

text = " ".join(genre for genre in df.listed_in)
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud of Genres')
plt.show()

plt.figure(figsize=(10, 8))
numeric_cols = df[['release_year', 'duration_minutes', 'seasons', 'Is_Recent']]
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()

print("\n--- Processing Complete ---")