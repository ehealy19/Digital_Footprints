from pyspark.sql import SparkSession
import numpy as np
import pandas as pd

def find_representative_and_outlier_posts(
    parquet_path='../../ml/data/output/political_posts_clustered.parquet',
    output_dir='../../ml/data/output'
):
    """
    Find posts near cluster centers and extreme outliers
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading clustered data...")
    spark = SparkSession.builder.appName("Find Representative Posts").getOrCreate()
    clustered_data = spark.read.parquet(parquet_path)
    
    # Get all data
    print("Extracting features and posts...")
    df_pandas = clustered_data.select(
        'id', 'cluster', 'city', 'full_text', 'features',
        'sentiment_compound', 'sentiment_pos', 'sentiment_neg'
    ).toPandas()
    
    # Convert features to numpy
    features_array = np.array([row.toArray() for row in df_pandas['features']])
    
    print(f"Total posts: {len(df_pandas)}")
    
    # Apply PCA
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    features_2d = pca.fit_transform(features_array)
    
    df_pandas['pc1'] = features_2d[:, 0]
    df_pandas['pc2'] = features_2d[:, 1]
    
    results = []
    
    print("\n" + "="*80)
    print("FINDING REPRESENTATIVE AND OUTLIER POSTS BY CLUSTER")
    print("="*80)
    
    # For each cluster
    for cluster_id in sorted(df_pandas['cluster'].unique()):
        cluster_data = df_pandas[df_pandas['cluster'] == cluster_id].copy()
        
        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster_id} ({len(cluster_data)} posts)")
        print(f"{'='*80}")
        
        # Calculate cluster center
        center_pc1 = cluster_data['pc1'].mean()
        center_pc2 = cluster_data['pc2'].mean()
        
        # Calculate distance from center for each point
        cluster_data['distance_from_center'] = np.sqrt(
            (cluster_data['pc1'] - center_pc1)**2 + 
            (cluster_data['pc2'] - center_pc2)**2
        )
        
        # Find post NEAREST to center (most representative)
        center_post = cluster_data.nsmallest(1, 'distance_from_center').iloc[0]
        
        print(f"\n🎯 MOST REPRESENTATIVE POST (Near Center):")
        print(f"   ID: {center_post['id']}")
        print(f"   City: {center_post['city'].title()}")
        print(f"   Position: PC1={center_post['pc1']:.1f}, PC2={center_post['pc2']:.1f}")
        print(f"   Distance from center: {center_post['distance_from_center']:.1f}")
        print(f"   Sentiment: {center_post['sentiment_compound']:.3f}")
        print(f"\n   TEXT:")
        print(f"   {'-'*76}")
        text_preview = center_post['full_text'][:500]
        print(f"   {text_preview}...")
        print(f"   {'-'*76}")
        
        # Find post FARTHEST from center (outlier within cluster)
        outlier_post = cluster_data.nlargest(1, 'distance_from_center').iloc[0]
        
        print(f"\n⚠️  OUTLIER POST (Farthest from Center):")
        print(f"   ID: {outlier_post['id']}")
        print(f"   City: {outlier_post['city'].title()}")
        print(f"   Position: PC1={outlier_post['pc1']:.1f}, PC2={outlier_post['pc2']:.1f}")
        print(f"   Distance from center: {outlier_post['distance_from_center']:.1f}")
        print(f"   Sentiment: {outlier_post['sentiment_compound']:.3f}")
        print(f"\n   TEXT:")
        print(f"   {'-'*76}")
        text_preview = outlier_post['full_text'][:500]
        print(f"   {text_preview}...")
        print(f"   {'-'*76}")
        
        # Save to results
        results.append({
            'cluster': cluster_id,
            'type': 'center',
            'id': center_post['id'],
            'city': center_post['city'],
            'pc1': center_post['pc1'],
            'pc2': center_post['pc2'],
            'distance': center_post['distance_from_center'],
            'sentiment': center_post['sentiment_compound'],
            'text': center_post['full_text']
        })
        
        results.append({
            'cluster': cluster_id,
            'type': 'outlier',
            'id': outlier_post['id'],
            'city': outlier_post['city'],
            'pc1': outlier_post['pc1'],
            'pc2': outlier_post['pc2'],
            'distance': outlier_post['distance_from_center'],
            'sentiment': outlier_post['sentiment_compound'],
            'text': outlier_post['full_text']
        })
    
    # Save to CSV
    results_df = pd.DataFrame(results)
    output_path = f'{output_dir}/cluster_representative_and_outlier_posts.csv'
    results_df.to_csv(output_path, index=False)
    print(f"\n✓ Saved all posts to: {output_path}")
    
    # Also create separate files for easy reading
    for cluster_id in sorted(df_pandas['cluster'].unique()):
        cluster_results = results_df[results_df['cluster'] == cluster_id]
        
        cluster_path = f'{output_dir}/cluster_{cluster_id}_representative_posts.txt'
        with open(cluster_path, 'w', encoding='utf-8') as f:
            f.write(f"CLUSTER {cluster_id} - REPRESENTATIVE AND OUTLIER POSTS\n")
            f.write("="*80 + "\n\n")
            
            center_row = cluster_results[cluster_results['type'] == 'center'].iloc[0]
            f.write(f"🎯 MOST REPRESENTATIVE (CENTER) POST:\n")
            f.write(f"ID: {center_row['id']}\n")
            f.write(f"City: {center_row['city']}\n")
            f.write(f"Position: PC1={center_row['pc1']:.1f}, PC2={center_row['pc2']:.1f}\n")
            f.write(f"Distance from center: {center_row['distance']:.1f}\n")
            f.write(f"Sentiment: {center_row['sentiment']:.3f}\n\n")
            f.write(f"TEXT:\n{'-'*80}\n{center_row['text']}\n{'-'*80}\n\n\n")
            
            outlier_row = cluster_results[cluster_results['type'] == 'outlier'].iloc[0]
            f.write(f"⚠️  OUTLIER POST:\n")
            f.write(f"ID: {outlier_row['id']}\n")
            f.write(f"City: {outlier_row['city']}\n")
            f.write(f"Position: PC1={outlier_row['pc1']:.1f}, PC2={outlier_row['pc2']:.1f}\n")
            f.write(f"Distance from center: {outlier_row['distance']:.1f}\n")
            f.write(f"Sentiment: {outlier_row['sentiment']:.3f}\n\n")
            f.write(f"TEXT:\n{'-'*80}\n{outlier_row['text']}\n{'-'*80}\n\n")
        
        print(f"✓ Saved Cluster {cluster_id} details to: {cluster_path}")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    
    spark.stop()
    
    return results_df


if __name__ == "__main__":
    results = find_representative_and_outlier_posts()