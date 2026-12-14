from pyspark.sql import SparkSession
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.decomposition import PCA
import pandas as pd

def get_set3_skip2(n_colors=None):
    """Get Set3 palette with 2nd color removed"""
    full_palette = sns.color_palette("Set3", n_colors=12)
    colors = [full_palette[i] for i in range(12) if i != 1]
    if n_colors:
        while len(colors) < n_colors:
            colors.extend(colors)
        return colors[:n_colors]
    return colors


def analyze_pca_components(pca, feature_names, output_dir='../../ml/data/output'):
    """Analyze what PC1 and PC2 represent"""
    print("\n" + "="*80)
    print("ANALYZING PRINCIPAL COMPONENTS")
    print("="*80)
    
    # Get top features for PC1
    pc1_weights = list(zip(feature_names, pca.components_[0]))
    pc1_sorted = sorted(pc1_weights, key=lambda x: abs(x[1]), reverse=True)[:15]
    
    print("\n📊 TOP 15 FEATURES DRIVING PC1 (Main Variation):")
    print("-"*60)
    for feat, weight in pc1_sorted:
        direction = "→" if weight > 0 else "←"
        print(f"  {direction} {feat:30s}: {weight:+.4f}")
    
    # Get top features for PC2
    pc2_weights = list(zip(feature_names, pca.components_[1]))
    pc2_sorted = sorted(pc2_weights, key=lambda x: abs(x[1]), reverse=True)[:15]
    
    print("\n📊 TOP 15 FEATURES DRIVING PC2 (Secondary Variation):")
    print("-"*60)
    for feat, weight in pc2_sorted:
        direction = "→" if weight > 0 else "←"
        print(f"  {direction} {feat:30s}: {weight:+.4f}")
    
    # Save to file
    pc_analysis = pd.DataFrame({
        'PC1_feature': [f[0] for f in pc1_sorted],
        'PC1_weight': [f[1] for f in pc1_sorted],
        'PC2_feature': [f[0] for f in pc2_sorted],
        'PC2_weight': [f[1] for f in pc2_sorted]
    })
    
    analysis_path = f'{output_dir}/pca_component_analysis.csv'
    pc_analysis.to_csv(analysis_path, index=False)
    print(f"\n✓ Saved component analysis to: {analysis_path}")
    
    # Visualize feature importance
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # PC1 features
    ax1 = axes[0]
    pc1_features = [f[0] for f in pc1_sorted[:10]]
    pc1_values = [f[1] for f in pc1_sorted[:10]]
    colors_pos = ['#4CAF50' if v > 0 else '#F44336' for v in pc1_values]
    
    ax1.barh(range(len(pc1_features)), pc1_values, color=colors_pos)
    ax1.set_yticks(range(len(pc1_features)))
    ax1.set_yticklabels(pc1_features, fontsize=9)
    ax1.set_xlabel('Component Weight', fontsize=11, fontweight='bold')
    ax1.set_title('Top 10 Features Driving PC1', fontsize=13, fontweight='bold')
    ax1.axvline(x=0, color='black', linewidth=0.8)
    ax1.grid(axis='x', alpha=0.3)
    
    # PC2 features
    ax2 = axes[1]
    pc2_features = [f[0] for f in pc2_sorted[:10]]
    pc2_values = [f[1] for f in pc2_sorted[:10]]
    colors_pos = ['#4CAF50' if v > 0 else '#F44336' for v in pc2_values]
    
    ax2.barh(range(len(pc2_features)), pc2_values, color=colors_pos)
    ax2.set_yticks(range(len(pc2_features)))
    ax2.set_yticklabels(pc2_features, fontsize=9)
    ax2.set_xlabel('Component Weight', fontsize=11, fontweight='bold')
    ax2.set_title('Top 10 Features Driving PC2', fontsize=13, fontweight='bold')
    ax2.axvline(x=0, color='black', linewidth=0.8)
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    importance_path = f'{output_dir}/pca_feature_importance.png'
    plt.savefig(importance_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved feature importance plot to: {importance_path}")
    plt.close()


def examine_outliers(features_2d, df_pandas, clustered_data, output_dir='../../ml/data/output'):
    """Identify and examine outlier posts"""
    print("\n" + "="*80)
    print("EXAMINING OUTLIERS")
    print("="*80)
    
    # Define outlier thresholds (posts far from center)
    pc1_outliers = (features_2d[:, 0] > 200) | (features_2d[:, 0] < -50)
    pc2_outliers = (features_2d[:, 1] > 100) | (features_2d[:, 1] < -50)
    all_outliers = pc1_outliers | pc2_outliers
    
    n_outliers = np.sum(all_outliers)
    print(f"\n🔍 Found {n_outliers} outliers ({n_outliers/len(features_2d)*100:.2f}% of data)")
    print(f"   - PC1 outliers: {np.sum(pc1_outliers)}")
    print(f"   - PC2 outliers: {np.sum(pc2_outliers)}")
    
    # Get outlier details
    outlier_indices = np.where(all_outliers)[0]
    outlier_data = df_pandas.iloc[outlier_indices].copy()
    outlier_data['pc1'] = features_2d[outlier_indices, 0]
    outlier_data['pc2'] = features_2d[outlier_indices, 1]
    
    # Cluster distribution of outliers
    print("\n📊 Outlier Distribution by Cluster:")
    outlier_cluster_dist = outlier_data['cluster'].value_counts().sort_index()
    for cluster, count in outlier_cluster_dist.items():
        pct = count / len(outlier_data) * 100
        print(f"   Cluster {cluster}: {count} outliers ({pct:.1f}%)")
    
    # City distribution of outliers
    print("\n📊 Outlier Distribution by City:")
    outlier_city_dist = outlier_data['city'].value_counts()
    for city, count in outlier_city_dist.items():
        pct = count / len(outlier_data) * 100
        print(f"   {city.title()}: {count} outliers ({pct:.1f}%)")
    
    # Get actual text for extreme outliers (need to fetch from Spark)
    print("\n📝 Examining Extreme Outliers...")
    
    # Get top 10 most extreme outliers
    outlier_data['distance'] = np.sqrt(outlier_data['pc1']**2 + outlier_data['pc2']**2)
    extreme_outliers = outlier_data.nlargest(10, 'distance')
    
    print("\nTop 10 Most Extreme Outliers:")
    print("-"*80)
    for idx, row in extreme_outliers.iterrows():
        print(f"\nOutlier #{idx}:")
        print(f"  Position: PC1={row['pc1']:.1f}, PC2={row['pc2']:.1f}")
        print(f"  Cluster: {row['cluster']}, City: {row['city']}")
        print(f"  Distance from center: {row['distance']:.1f}")
    
    # Save outlier details
    outlier_summary = outlier_data[['cluster', 'city', 'pc1', 'pc2', 'distance']].copy()
    outlier_path = f'{output_dir}/pca_outliers.csv'
    outlier_summary.to_csv(outlier_path, index=False)
    print(f"\n✓ Saved outlier analysis to: {outlier_path}")
    
    # Visualize outliers
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot normal points
    normal_mask = ~all_outliers
    ax.scatter(features_2d[normal_mask, 0], features_2d[normal_mask, 1],
              c='lightgray', alpha=0.3, s=20, label='Normal posts')
    
    # Plot outliers with different colors by cluster
    colors = get_set3_skip2(n_colors=int(df_pandas['cluster'].max() + 1))
    for cluster_id in outlier_data['cluster'].unique():
        cluster_mask = outlier_data['cluster'] == cluster_id
        cluster_outliers = outlier_data[cluster_mask]
        ax.scatter(cluster_outliers['pc1'], cluster_outliers['pc2'],
                  c=[colors[cluster_id]], s=100, alpha=0.8,
                  edgecolors='black', linewidth=1.5,
                  label=f'Cluster {cluster_id} outliers')
    
    # Mark extreme outliers
    ax.scatter(extreme_outliers['pc1'], extreme_outliers['pc2'],
              marker='*', s=500, c='red', edgecolors='black', linewidth=2,
              label='Extreme outliers', zorder=10)
    
    ax.set_xlabel('PC1', fontsize=12, fontweight='bold')
    ax.set_ylabel('PC2', fontsize=12, fontweight='bold')
    ax.set_title('PCA Outlier Analysis', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    outlier_plot_path = f'{output_dir}/pca_outliers.png'
    plt.savefig(outlier_plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved outlier visualization to: {outlier_plot_path}")
    plt.close()
    
    return outlier_data


def create_pca_from_saved_data(parquet_path='../../ml/data/output/political_posts_clustered.parquet',
                                output_dir='../../ml/data/output'):
    """Create PCA visualization from saved clustering results"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading clustered data...")
    spark = SparkSession.builder.appName("PCA Visualization").getOrCreate()
    clustered_data = spark.read.parquet(parquet_path)
    
    # Get number of clusters
    final_k = clustered_data.select('cluster').distinct().count()
    print(f"Number of clusters: {final_k}")
    
    # Get colors
    colors = get_set3_skip2(n_colors=final_k)
    
    # Convert to pandas and extract features
    print("Extracting features...")
    df_pandas = clustered_data.select('features', 'cluster', 'city').toPandas()
    
    # Convert Spark vectors to numpy array
    features_array = np.array([row.toArray() for row in df_pandas['features']])
    print(f"Features shape: {features_array.shape}")
    
    # Create feature names
    feature_names = ['tfidf_' + str(i) for i in range(50)] + [
        'sentiment_compound', 'sentiment_pos', 'sentiment_neg', 'sentiment_neu',
        'caps_ratio', 'exclamation_count', 'question_count', 
        'certainty_score', 'hedge_score', 'moral_care', 'moral_authority'
    ]
    
    # Apply PCA
    print("Applying PCA...")
    pca = PCA(n_components=2, random_state=42)
    features_2d = pca.fit_transform(features_array)
    
    print(f"Explained variance: PC1={pca.explained_variance_ratio_[0]:.2%}, "
          f"PC2={pca.explained_variance_ratio_[1]:.2%}")
    print(f"Total: {sum(pca.explained_variance_ratio_):.2%}")
    
    # NEW: Analyze what PC1 and PC2 represent
    analyze_pca_components(pca, feature_names, output_dir)
    
    # NEW: Examine outliers
    outlier_data = examine_outliers(features_2d, df_pandas, clustered_data, output_dir)
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Plot 1: By cluster
    ax1 = axes[0]
    for cluster_id in range(final_k):
        mask = df_pandas['cluster'] == cluster_id
        ax1.scatter(
            features_2d[mask, 0],
            features_2d[mask, 1],
            c=[colors[cluster_id]],
            label=f'Cluster {cluster_id}',
            alpha=0.6,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
    
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', 
                   fontsize=12, fontweight='bold')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', 
                   fontsize=12, fontweight='bold')
    ax1.set_title('PCA: Political Clusters', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=10, frameon=True, shadow=True)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: By city
    ax2 = axes[1]
    cities = sorted(df_pandas['city'].unique())
    city_colors = get_set3_skip2(n_colors=len(cities))
    
    for idx, city in enumerate(cities):
        mask = df_pandas['city'] == city
        ax2.scatter(
            features_2d[mask, 0],
            features_2d[mask, 1],
            c=[city_colors[idx]],
            label=city.title(),
            alpha=0.6,
            s=50,
            edgecolors='white',
            linewidth=0.5
        )
    
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', 
                   fontsize=12, fontweight='bold')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', 
                   fontsize=12, fontweight='bold')
    ax2.set_title('PCA: By City', fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=10, frameon=True, shadow=True)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = f'{output_dir}/pca_visualization.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {plot_path}")
    plt.close()
    
    print("\n" + "="*80)
    print("PCA ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print(f"  1. {output_dir}/pca_visualization.png")
    print(f"  2. {output_dir}/pca_component_analysis.csv")
    print(f"  3. {output_dir}/pca_feature_importance.png")
    print(f"  4. {output_dir}/pca_outliers.csv")
    print(f"  5. {output_dir}/pca_outliers.png")
    
    spark.stop()


if __name__ == "__main__":
    create_pca_from_saved_data()


## **What This Enhanced Script Does:**

### **1. `analyze_pca_components()`**
# - Shows top 15 features driving PC1 and PC2
# - Indicates positive (+) vs negative (-) weights
# - Saves analysis to CSV
# - Creates bar chart visualization showing feature importance
# - Color-codes positive (green) vs negative (red) contributions


### **2. `examine_outliers()`**
# - ✅ Identifies outliers (posts far from center)
# - ✅ Shows cluster and city distribution of outliers
# - ✅ Calculates distance from center
# - ✅ Highlights top 10 most extreme outliers
# - ✅ Saves outlier details to CSV
# - ✅ Creates visualization showing outliers vs normal posts

# **Output example:**
# ```
# 🔍 Found 247 outliers (2.34% of data)
#    - PC1 outliers: 189
#    - PC2 outliers: 58

# 📊 Outlier Distribution by Cluster:
#    Cluster 3: 89 outliers (36.0%)
#    Cluster 5: 67 outliers (27.1%)
#    ...
