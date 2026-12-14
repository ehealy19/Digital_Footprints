"""
Analyze city-topic distribution with meaningful topic labels
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
sns.set_palette("Set3")

# Meaningful topic labels based on analysis
TOPIC_LABELS = {
    0: "Recommendations & Local Advice",
    1: "Removed/Moderated Content",
    2: "Houston Community Q&A",
    3: "Daily Threads & Meta",
    4: "NBA & Basketball",
    5: "Baseball/Hockey Game Threads",
    6: "Baseball Season Discussion",
    7: "General Conversation",
    8: "Tickets & Events",
    9: "Sports Team Performance",
    10: "Personal Stories",
    11: "Moving & Housing Search",
    12: "Baseball Statistics",
    13: "City Life & Education",
    14: "News & Development"
}

# Short labels for visualizations
SHORT_LABELS = {
    0: "Recommendations",
    1: "Removed Posts",
    2: "Houston Q&A",
    3: "Daily Threads",
    4: "NBA/Basketball",
    5: "Game Threads",
    6: "Baseball Season",
    7: "Conversation",
    8: "Tickets/Events",
    9: "Team Performance",
    10: "Personal Stories",
    11: "Moving/Housing",
    12: "Baseball Stats",
    13: "City Life/Education",
    14: "News/Development"
}
def get_set3_skip2(n_colors=None):
    """Get Set3 palette with 2nd color (orange) removed"""
    full_palette = sns.color_palette("Set3", n_colors=12)
    colors = [full_palette[i] for i in range(12) if i != 1]  # Skip index 1
    
    if n_colors:
        while len(colors) < n_colors:
            colors.extend(colors)
        return colors[:n_colors]
    return colors

def load_data():
    """Load the city-topic distribution data."""
    df = pd.read_csv('../../data/csv/nlp/city_topic_distribution.csv')
    topics_df = pd.read_csv('../../data/csv/nlp/topic_words.csv')
    return df, topics_df

def add_topic_labels(df):
    """Add meaningful labels to topics."""
    df['topic_label'] = df['dominant_topic'].map(TOPIC_LABELS)
    df['topic_short'] = df['dominant_topic'].map(SHORT_LABELS)
    return df

def get_top_topics_by_city(df, top_n=5):
    """Get top N topics for each city."""
    results = {}
    for city in df['city'].unique():
        city_data = df[df['city'] == city].nlargest(top_n, 'count')
        results[city] = city_data[['dominant_topic', 'topic_label', 'count']].to_dict('records')
    return results

def calculate_topic_percentages(df):
    """Calculate what percentage of each city's posts fall into each topic."""
    # Get total posts per city
    city_totals = df.groupby('city')['count'].sum()
    
    # Calculate percentages
    df = df.copy()
    df['percentage'] = df.apply(
        lambda row: (row['count'] / city_totals[row['city']]) * 100, 
        axis=1
    )
    return df

def find_city_specialties(df):
    """Find topics that are uniquely popular in specific cities."""
    # Calculate percentage of each topic per city
    df_pct = calculate_topic_percentages(df)
    
    # For each topic, find which city discusses it most
    topic_leaders = {}
    for topic in df['dominant_topic'].unique():
        topic_data = df_pct[df_pct['dominant_topic'] == topic]
        if len(topic_data) > 0:
            leader = topic_data.nlargest(1, 'percentage').iloc[0]
            topic_leaders[topic] = {
                'topic': topic,
                'label': TOPIC_LABELS[topic],
                'city': leader['city'],
                'percentage': leader['percentage']
            }
    return topic_leaders

def plot_city_topic_breakdown(df, output_dir='../../data/plots/nlp'):
    """Create stacked bar chart showing topic distribution by city."""
    df_pct = calculate_topic_percentages(df)
    
    # Pivot for stacked bar chart
    pivot = df_pct.pivot_table(
        values='percentage',
        index='city',
        columns='dominant_topic',
        fill_value=0
    )
    
    # Sort cities by total posts
    city_order = df.groupby('city')['count'].sum().sort_values(ascending=False).index
    pivot = pivot.loc[city_order]
    
    # Create color map
    colors = plt.cm.tab20(np.linspace(0, 1, 15))
    
    fig, ax = plt.subplots(figsize=(14, 8))
    pivot.plot(kind='bar', stacked=True, ax=ax, color=colors, width=0.7)
    
    ax.set_title('Topic Distribution by City (% of Posts)', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('City', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Posts (%)', fontsize=12, fontweight='bold')
    ax.set_xticklabels([c.title() for c in pivot.index], rotation=45, ha='right')
    
    # Create legend with short labels
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, 
        [f"T{i}: {SHORT_LABELS[i]}" for i in range(15)],
        bbox_to_anchor=(1.05, 1), 
        loc='upper left',
        fontsize=9,
        title='Topics'
    )
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/city_topic_percentage_breakdown.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/city_topic_percentage_breakdown.png")

def plot_top_topics_comparison(df, output_dir='../data/plots/nlp', top_n=5):
    """Create side-by-side comparison of top topics per city."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()
    
    cities = sorted(df['city'].unique())
    
    for idx, city in enumerate(cities):
        city_data = df[df['city'] == city].nlargest(top_n, 'count')
        
        ax = axes[idx]
        bars = ax.barh(
            range(len(city_data)), 
            city_data['count'].values,
            color=plt.cm.Set3(np.linspace(0, 1, len(city_data)))
        )
        
        # Add labels
        labels = [f"T{row['dominant_topic']}: {row['topic_short']}" 
                  for _, row in city_data.iterrows()]
        ax.set_yticks(range(len(city_data)))
        ax.set_yticklabels(labels, fontsize=10)
        ax.invert_yaxis()
        
        ax.set_xlabel('Number of Posts', fontsize=11, fontweight='bold')
        ax.set_title(f'{city.title()}', fontsize=14, fontweight='bold', pad=10)
        
        # Add value labels on bars
        for i, (bar, count) in enumerate(zip(bars, city_data['count'].values)):
            ax.text(count, i, f' {count:,}', va='center', fontsize=9)
    
    # Hide extra subplot
    if len(cities) < 6:
        axes[-1].set_visible(False)
    
    fig.suptitle(f'Top {top_n} Topics by City', fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(f'{output_dir}/top_topics_comparison_labeled.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/top_topics_comparison_labeled.png")

def plot_topic_heatmap(df, output_dir='../../data/plots/nlp'):
    """Create heatmap with topic labels."""
    df_pct = calculate_topic_percentages(df)
    
    pivot = df_pct.pivot_table(
        values='percentage',
        index='city',
        columns='dominant_topic',
        fill_value=0
    )
    
    # Sort by total posts
    city_order = df.groupby('city')['count'].sum().sort_values(ascending=False).index
    pivot = pivot.loc[city_order]
    
    fig, ax = plt.subplots(figsize=(16, 8))
    sns.heatmap(
        pivot, 
        annot=True, 
        fmt='.1f', 
        cmap='YlOrRd', 
        ax=ax,
        cbar_kws={'label': 'Percentage of Posts (%)'}
    )
    
    # Set labels
    ax.set_xlabel('Topic Number', fontsize=12, fontweight='bold')
    ax.set_ylabel('City', fontsize=12, fontweight='bold')
    ax.set_yticklabels([c.title() for c in pivot.index], rotation=0)
    ax.set_title('Topic Distribution Heatmap (% of Posts per City)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    # Add topic labels below
    topic_labels_text = '\n'.join([f"Topic {i}: {SHORT_LABELS[i]}" for i in range(15)])
    fig.text(0.02, 0.02, topic_labels_text, fontsize=8, verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout(rect=[0.15, 0, 1, 1])
    plt.savefig(f'{output_dir}/topic_heatmap_labeled.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/topic_heatmap_labeled.png")

def print_analysis_report(df):
    """Print comprehensive analysis report."""
    print("\n" + "="*80)
    print("CITY TOPIC ANALYSIS REPORT")
    print("="*80)
    
    # Overall statistics
    total_posts = df['count'].sum()
    print(f"\nTotal Posts Analyzed: {total_posts:,}")
    print(f"Number of Cities: {df['city'].nunique()}")
    print(f"Number of Topics: {df['dominant_topic'].nunique()}")
    
    # Posts per city
    print("\n" + "-"*80)
    print("POSTS PER CITY")
    print("-"*80)
    city_totals = df.groupby('city')['count'].sum().sort_values(ascending=False)
    for city, count in city_totals.items():
        pct = (count / total_posts) * 100
        print(f"{city.title():20s}: {count:8,} posts ({pct:5.1f}%)")
    
    # Top topics by city
    print("\n" + "-"*80)
    print("TOP 5 TOPICS BY CITY")
    print("-"*80)
    
    df_labeled = add_topic_labels(df)
    df_pct = calculate_topic_percentages(df_labeled)
    
    for city in sorted(df['city'].unique()):
        print(f"\n{city.upper()}")
        city_data = df_pct[df_pct['city'] == city].nlargest(5, 'count')
        for i, row in enumerate(city_data.itertuples(), 1):
            print(f"  {i}. Topic {row.dominant_topic}: {row.topic_label}")
            print(f"     {row.count:,} posts ({row.percentage:.1f}% of {city} posts)")
    
    # Find city specialties
    print("\n" + "-"*80)
    print("CITY SPECIALTIES (Which city leads in each topic?)")
    print("-"*80)
    
    specialties = find_city_specialties(df_labeled)
    
    # Group by city
    city_specialties = {}
    for topic_id, info in specialties.items():
        city = info['city']
        if city not in city_specialties:
            city_specialties[city] = []
        city_specialties[city].append(info)
    
    for city in sorted(city_specialties.keys()):
        print(f"\n{city.upper()} leads in:")
        topics = sorted(city_specialties[city], key=lambda x: x['percentage'], reverse=True)
        for info in topics:
            print(f"  - Topic {info['topic']}: {info['label']} ({info['percentage']:.1f}% of {city} posts)")
    
    # Sports vs non-sports breakdown
    print("\n" + "-"*80)
    print("SPORTS vs NON-SPORTS BREAKDOWN")
    print("-"*80)
    
    sports_topics = {4, 5, 6, 9, 12}  # NBA, Game Threads, Baseball, Team Performance, Stats
    
    for city in sorted(df['city'].unique()):
        city_data = df[df['city'] == city]
        sports_posts = city_data[city_data['dominant_topic'].isin(sports_topics)]['count'].sum()
        non_sports_posts = city_data[~city_data['dominant_topic'].isin(sports_topics)]['count'].sum()
        total = sports_posts + non_sports_posts
        
        sports_pct = (sports_posts / total) * 100
        non_sports_pct = (non_sports_posts / total) * 100
        
        print(f"{city.title():20s}: Sports: {sports_pct:5.1f}% | Non-Sports: {non_sports_pct:5.1f}%")
    
    print("\n" + "="*80)

def plot_top_topics_comparison(df, output_dir='../../data/plots/nlp', top_n=5):
    """Create side-by-side comparison of top topics per city with improvements."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Get overall top topics (consistent across cities)
    overall_top_topics = df.groupby('dominant_topic')['count'].sum().nlargest(top_n).index
    
    # Get colors and create mapping
    colors = get_set3_skip2(n_colors=top_n)
    topic_color_map = {topic_id: colors[i] for i, topic_id in enumerate(overall_top_topics)}
    
    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    axes = axes.flatten()
    
    cities = sorted(df['city'].unique())
    
    # Find global max for consistent x-axis
    all_max = df[df['dominant_topic'].isin(overall_top_topics)]['count'].max()
    
    for idx, city in enumerate(cities):
        city_data = df[df['city'] == city]
        city_data = city_data[city_data['dominant_topic'].isin(overall_top_topics)]
        city_data = city_data.nlargest(top_n, 'count')
        
        ax = axes[idx]
        
        # Get colors based on topic ID
        bar_colors = [topic_color_map.get(row['dominant_topic'], colors[0]) 
                      for _, row in city_data.iterrows()]
        
        bars = ax.barh(
            range(len(city_data)), 
            city_data['count'].values,
            color=bar_colors,
            edgecolor='white',
            linewidth=1.5
        )
        
        # Highlight top bar
        bars[0].set_edgecolor('black')
        bars[0].set_linewidth(2.5)
        
        # Labels
        labels = [f"T{row['dominant_topic']}: {row['topic_short'][:35]}..." 
                  if len(row['topic_short']) > 35 
                  else f"T{row['dominant_topic']}: {row['topic_short']}"
                  for _, row in city_data.iterrows()]
        
        ax.set_yticks(range(len(city_data)))
        ax.set_yticklabels(labels, fontsize=10)
        ax.invert_yaxis()
        
        # Consistent x-axis
        ax.set_xlim(0, all_max * 1.15)
        
        ax.set_xlabel('Number of Posts', fontsize=11, fontweight='bold')
        ax.set_title(f'{city.title()}', fontsize=14, fontweight='bold', pad=15)
        ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.7)
        
        # Value labels with percentages
        city_total = city_data['count'].sum()
        for i, (bar, count) in enumerate(zip(bars, city_data['count'].values)):
            pct = (count / city_total) * 100
            label = f'{count:,} ({pct:.1f}%)'
            ax.text(count + all_max * 0.02, i, 
                   label, va='center', fontsize=9, fontweight='bold')
    
    # Hide extra subplot
    if len(cities) < 6:
        axes[-1].set_visible(False)
    
    # Add legend
    from matplotlib.patches import Patch
    topic_names = df[df['dominant_topic'].isin(overall_top_topics)].groupby('dominant_topic')['topic_short'].first()
    legend_elements = [
        Patch(facecolor=colors[i], edgecolor='black', linewidth=1,
              label=f'T{topic_id}: {topic_names[topic_id][:25]}...' if len(topic_names[topic_id]) > 25 else f'T{topic_id}: {topic_names[topic_id]}')
        for i, topic_id in enumerate(overall_top_topics)
    ]
    
    fig.legend(
        handles=legend_elements,
        loc='lower right',
        bbox_to_anchor=(0.98, 0.01),
        fontsize=10,
        title='Topics (Consistent Colors)',
        title_fontsize=11,
        frameon=True,
        fancybox=True,
        shadow=True
    )
    
    fig.suptitle(f'Top {top_n} Topics by City (Ranked by Frequency)', 
                 fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0.05, 1, 0.99])
    plt.savefig(f'{output_dir}/top_topics_comparison_improved.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir}/top_topics_comparison_improved.png")

def main():
    """Main analysis function."""
    print("Loading data...")
    df, topics_df = load_data()
    
    print("Adding topic labels...")
    df = add_topic_labels(df)
    
    print("\nGenerating analysis report...")
    print_analysis_report(df)
    
    print("\nCreating visualizations...")
    try:
        plot_top_topics_comparison(df)
        print("✓ Created: top_topics_comparison_improved.png")
    except Exception as e:
        print(f"✗ Error creating plot: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✓ Analysis complete!")

if __name__ == "__main__":
    main()