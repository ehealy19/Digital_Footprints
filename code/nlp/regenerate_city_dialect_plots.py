"""
Regenerate City Dialect Plots with Consistent Color Scheme

This script regenerates the city dialect visualizations using the same color scheme
as vulgar_words_top10_by_city.png for consistency across all NLP visualizations.

Color scheme (Set3 palette, indices 0, 2, 3, 4, 5):
- Chicago: Teal/mint green (index 0)
- Houston: Light purple/lavender (index 2)
- Los Angeles: Coral/salmon pink (index 3)
- New York: Blue (index 4)
- Philly: Orange (index 5)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Paths
CSV_DIR = "data/csv/nlp"
PLOTS_DIR = "data/plots/nlp"
WEBSITE_PLOTS_DIR = "website-source/plots/nlp"

# Ensure output directories exist
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(WEBSITE_PLOTS_DIR, exist_ok=True)

# Read the city dialect data
df = pd.read_csv(os.path.join(CSV_DIR, "city_dialect_top_tokens.csv"))

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

# Define consistent color palette matching vulgar_words visualizations
# Using specific Set3 color indices for each city (indices 0, 2, 3, 4, 5)
base_colors = plt.cm.Set3(range(12))  # Set3 has 12 colors
color_indices = [0, 2, 3, 4, 5]

# Map cities to colors in the same order as vulgar_words script
# The order matters - it matches the order cities appear in the original data
city_order = ['chicago', 'houston', 'los angeles', 'new york', 'philly']
city_color_map = {}

for idx, city in enumerate(city_order):
    city_color_map[city] = base_colors[color_indices[idx]]

print("City color mapping:")
for city, color in city_color_map.items():
    print(f"  {city}: RGBA{tuple(color)}")


def plot_top_tokens_by_city(df, top_n=10):
    """Create horizontal bar charts showing top tokens for each city (2x3 grid layout)."""
    pandas_df = df[df['rank'] <= top_n].copy()

    # Get cities in consistent order
    cities = [c for c in city_order if c in pandas_df['city'].unique()]

    # Use 2x3 grid layout like vulgar_words visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, city in enumerate(cities):
        city_data = pandas_df[pandas_df["city"] == city].sort_values("count", ascending=False).head(top_n)
        ax = axes[idx]

        # Create horizontal bar chart with consistent colors
        y_pos = range(len(city_data))
        ax.barh(y_pos, city_data["count"].values, color=city_color_map[city])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(city_data["token"].values, fontsize=10)
        ax.set_xlabel("Word Frequency", fontweight='bold', fontsize=11)
        ax.set_title(f"{city.title()} - Top {top_n} Words", fontweight='bold', fontsize=12)
        ax.invert_yaxis()  # Highest count at top
        ax.grid(axis='x', alpha=0.3)

    # Hide extra subplot if there are fewer cities than subplots
    if len(cities) < len(axes):
        axes[-1].axis('off')

    plt.tight_layout()

    # Save to both locations
    for output_dir in [PLOTS_DIR, WEBSITE_PLOTS_DIR]:
        path = os.path.join(output_dir, "city_dialect_top_tokens_by_city.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved: {path}")

    plt.close()


def plot_tfidf_by_city(df, top_n=10):
    """Create horizontal bar charts showing top tokens by TF-IDF for each city (2x3 grid layout)."""
    pandas_df = df[df['rank'] <= top_n].copy()

    # Get cities in consistent order
    cities = [c for c in city_order if c in pandas_df['city'].unique()]

    # Use 2x3 grid layout like vulgar_words visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, city in enumerate(cities):
        city_data = pandas_df[pandas_df["city"] == city].sort_values("tfidf", ascending=False).head(top_n)
        ax = axes[idx]

        # Create horizontal bar chart with consistent colors
        y_pos = range(len(city_data))
        ax.barh(y_pos, city_data["tfidf"].values, color=city_color_map[city])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(city_data["token"].values, fontsize=10)
        ax.set_xlabel("TF-IDF Score", fontweight='bold', fontsize=11)
        ax.set_title(f"{city.title()} - Top {top_n} Words by TF-IDF", fontweight='bold', fontsize=12)
        ax.invert_yaxis()  # Highest score at top
        ax.grid(axis='x', alpha=0.3)

    # Hide extra subplot if there are fewer cities than subplots
    if len(cities) < len(axes):
        axes[-1].axis('off')

    plt.tight_layout()

    # Save to both locations
    for output_dir in [PLOTS_DIR, WEBSITE_PLOTS_DIR]:
        path = os.path.join(output_dir, "city_dialect_tfidf_by_city.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved: {path}")

    plt.close()


def main():
    print("Regenerating city dialect plots with consistent color scheme...\n")

    # Generate plots (excluding heatmaps as requested)
    plot_top_tokens_by_city(df, top_n=15)
    plot_tfidf_by_city(df, top_n=15)

    print("\nDone! Plots regenerated with consistent color scheme.")


if __name__ == "__main__":
    main()
