"""
Vulgar Words Visualization Script

This script creates visualizations analyzing vulgar word usage across different cities.
It generates three main types of visualizations:
1. Top 5 most common vulgar words comparison (normalized by population)
2. Unique words by city with comparison charts
3. Top 10 words per city (normalized by population)

All counts are normalized per 100k population for fair comparison across cities.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Read the data files
df = pd.read_csv('vulgar_words_by_city_top50.csv')  # Top 50 vulgar words per city
population_df = pd.read_csv('vulgarity_by_city.csv')  # City population data

# Create a population lookup dictionary for normalization
population_dict = dict(zip(population_df['city'], population_df['population']))

# Add normalized counts (per 100k population) to allow fair comparison across cities of different sizes
df['normalized_count'] = df.apply(
    lambda row: (row['count'] / population_dict[row['city']]) * 100000
    if row['city'] in population_dict else row['count'],
    axis=1
)

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

# Define consistent color palette for all visualizations
# Using specific Set3 color indices for each city
all_cities = df['city'].unique()
base_colors = plt.cm.Set3(range(12))  # Set3 has 12 colors

# Use indices 0, 2, 3, 4, 5 for the 5 cities (skipping index 1)
color_indices = [0, 2, 3, 4, 5]
city_color_map = {}

for idx, city in enumerate(all_cities):
    city_color_map[city] = base_colors[color_indices[idx]]

# Find the top 5 most common words overall (by total normalized count across all cities)
top_words = df.groupby('vulgar_word')['normalized_count'].sum().nlargest(5).index.tolist()

# Filter data for these words
top_words_df = df[df['vulgar_word'].isin(top_words)]

# Pivot for grouped bar chart using normalized counts
pivot_top = top_words_df.pivot(index='vulgar_word', columns='city', values='normalized_count').fillna(0)

# Create grouped bar chart with consistent colors
fig, ax = plt.subplots(figsize=(12, 6))
colors_for_plot = [city_color_map[city] for city in pivot_top.columns]
pivot_top.plot(kind='bar', ax=ax, width=0.8, color=colors_for_plot)
ax.set_title('Top 5 Most Common Vulgar Words Across Cities (per 100k population)', fontsize=16, fontweight='bold')
ax.set_xlabel('Word', fontsize=12)
ax.set_ylabel('Count per 100k Population', fontsize=12)
ax.legend(title='City', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.savefig('vulgar_words_top5_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 2. UNIQUE WORDS ANALYSIS
# ============================================================================
# This section identifies words that appear in one city's top 50 but not in any other city's top 50.
# These "unique" words can reveal city-specific slang or linguistic preferences.


unique_words_data = []

# For each city, find words that only appear in that city's top 50
for city in all_cities:
    city_words = set(df[df['city'] == city]['vulgar_word'])
    other_cities_words = set(df[df['city'] != city]['vulgar_word'])
    unique_words = city_words - other_cities_words  # Set difference to find unique words

    # Extract the data for these unique words
    unique_df = df[(df['city'] == city) & (df['vulgar_word'].isin(unique_words))]

    for _, row in unique_df.iterrows():
        unique_words_data.append({
            'city': city,
            'word': row['vulgar_word'],
            'count': row['count'],
            'normalized_count': row['normalized_count'],
            'rank': row['rank']
        })

unique_df = pd.DataFrame(unique_words_data)

if len(unique_df) > 0:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, city in enumerate(all_cities):
        # Get top 15 unique words by normalized count for this city
        city_unique = unique_df[unique_df['city'] == city].sort_values('normalized_count', ascending=False).head(15)

        if len(city_unique) > 0:
            # Create horizontal bar chart to display the words with consistent colors
            y_pos = np.arange(len(city_unique))
            axes[idx].barh(y_pos, city_unique['normalized_count'].values, color=city_color_map[city])
            axes[idx].set_yticks(y_pos)
            axes[idx].set_yticklabels(city_unique['word'].values, fontsize=9)
            axes[idx].set_xlabel('Count per 100k', fontsize=9)
            axes[idx].set_title(f'{city.title()}: Unique Words', fontsize=11, fontweight='bold')
            axes[idx].invert_yaxis()  # Highest count at top
        else:
            # If no unique words, display placeholder text
            axes[idx].text(0.5, 0.5, 'No unique words', ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].set_title(f'{city.title()}: Unique Words', fontsize=11, fontweight='bold')
            axes[idx].axis('off')

    # Hide extra subplot if there are fewer cities than subplots
    if len(all_cities) < len(axes):
        axes[-1].axis('off')

    plt.tight_layout()
    plt.savefig('vulgar_words_unique_by_city.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2b. Comparison chart showing top 5 unique words across cities

    # Collect top 5 unique words for each city
    top5_unique_data = []
    for city in all_cities:
        city_unique = unique_df[unique_df['city'] == city].sort_values('normalized_count', ascending=False).head(5)
        for _, row in city_unique.iterrows():
            top5_unique_data.append({
                'city': city,
                'word': row['word'],
                'normalized_count': row['normalized_count']
            })

    top5_unique_df = pd.DataFrame(top5_unique_data)

    if len(top5_unique_df) > 0:
        # Create a grouped bar chart comparing unique word usage across cities
        fig, ax = plt.subplots(figsize=(14, 8))

        cities = top5_unique_df['city'].unique()
        x = np.arange(len(cities))
        width = 0.15

        # Get all unique words that appear in any city's top 5
        all_top_words = top5_unique_df['word'].unique()

        # Create a bar for each word, showing its usage across cities (0 if not in that city's data)
        for i, word in enumerate(all_top_words[:5]):  # Limit to 5 words to avoid overcrowding
            word_data = []
            for city in cities:
                city_word = top5_unique_df[(top5_unique_df['city'] == city) & (top5_unique_df['word'] == word)]
                if len(city_word) > 0:
                    word_data.append(city_word.iloc[0]['normalized_count'])
                else:
                    word_data.append(0)  # Word not in this city's top 5 unique words

            ax.bar(x + i * width, word_data, width, label=word)

        ax.set_xlabel('City', fontsize=12)
        ax.set_ylabel('Count per 100k Population', fontsize=12)
        ax.set_title('Top Unique Words Usage Comparison Across Cities', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels([city.title() for city in cities], rotation=45, ha='right')
        ax.legend(title='Word', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig('vulgar_words_unique_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

else:
    print("No completely unique words found (all words appear in multiple cities)")

# ============================================================================
# 3. TOP 10 WORDS PER CITY
# ============================================================================
# This section creates a small multiples visualization showing the top 10 vulgar words
# for each city side-by-side, normalized by population for fair comparison.

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, city in enumerate(all_cities):
    # Get the top 10 words for this city (lowest rank = most common)
    city_data = df[df['city'] == city].nsmallest(10, 'rank')

    # Create horizontal bar chart with normalized counts using consistent colors
    axes[idx].barh(range(len(city_data)), city_data['normalized_count'].values, color=city_color_map[city])
    axes[idx].set_yticks(range(len(city_data)))
    axes[idx].set_yticklabels(city_data['vulgar_word'].values)
    axes[idx].set_xlabel('Count per 100k Population', fontsize=10)
    axes[idx].set_title(f'{city.title()} - Top 10 Words', fontsize=12, fontweight='bold')
    axes[idx].invert_yaxis()  # Highest count at top

# Hide extra subplots if there are fewer cities than available spaces
if len(all_cities) < len(axes):
    axes[-1].axis('off')

plt.tight_layout()
plt.savefig('vulgar_words_top10_by_city.png', dpi=300, bbox_inches='tight')
plt.close()

