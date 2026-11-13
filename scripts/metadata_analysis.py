#!/usr/bin/env python3
"""
Metadata Analysis Script
Analyzes publication year, journal/publisher, and institution from article metadata
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt

# Set up paths
METADATA_DIR = 'data/Scopus_articles/metadata'
ARTICLES_DIR = 'hpc_results/Synthetic_data/output'
OUTPUT_DIR = 'Output'

# Set style
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

def load_matching_metadata():
    """Load metadata for articles that have output folders"""
    article_folders = [f for f in os.listdir(ARTICLES_DIR) 
                       if os.path.isdir(os.path.join(ARTICLES_DIR, f))]
    metadata_files = [f for f in os.listdir(METADATA_DIR) if f.endswith('.json')]
    
    print(f"Article folders: {len(article_folders)}")
    print(f"Metadata files: {len(metadata_files)}")
    
    folder_set = set(article_folders)
    matching_metadata = {}
    
    for meta_file in metadata_files:
        doi = meta_file[:-5]  # remove .json
        if doi in folder_set:
            try:
                with open(os.path.join(METADATA_DIR, meta_file), 'r', encoding='utf-8') as f:
                    matching_metadata[doi] = json.load(f)
            except Exception as e:
                print(f"Error loading {meta_file}: {e}")
    
    print(f"Matching articles: {len(matching_metadata)}")
    return matching_metadata

def extract_metadata_fields(metadata_dict):
    """Extract relevant fields from metadata"""
    data = []
    
    for doi, meta in metadata_dict.items():
        # Extract year from coverDate
        cover_date = meta.get('prism:coverDate', '')
        year = None
        if cover_date:
            year = cover_date[:4] if len(cover_date) >= 4 else None
        
        record = {
            'DOI': doi,
            'Title': meta.get('dc:title', 'N/A'),
            'Year': year,
            'Journal': meta.get('prism:publicationName', 'N/A'),
            'Publisher': meta.get('dc:creator', 'N/A'),  # May need adjustment
            'ISSN': meta.get('prism:issn', 'N/A'),
            'Volume': meta.get('prism:volume', 'N/A'),
            'CitedBy': meta.get('citedby-count', 'N/A'),
            'OpenAccess': meta.get('openaccess', 'N/A'),
        }
        data.append(record)
    
    return pd.DataFrame(data)

def analyze_year(df):
    """Analyze publication year distribution"""
    print("\n" + "="*50)
    print("PUBLICATION YEAR ANALYSIS")
    print("="*50)
    
    years = df['Year'].dropna()
    years = years[years != 'N/A']
    
    if len(years) > 0:
        years_int = years.astype(int)
        print(f"Total with year: {len(years_int)}")
        print(f"Year range: {years_int.min()} - {years_int.max()}")
        print(f"Mean year: {years_int.mean():.1f}")
        print(f"\nYear distribution:")
        print(years_int.value_counts().sort_index())
        
        # Visualization
        fig, ax = plt.subplots(figsize=(14, 6))
        year_counts = years_int.value_counts().sort_index()
        ax.bar(year_counts.index, year_counts.values, color='steelblue', edgecolor='black')
        ax.set_xlabel('Publication Year', fontsize=12)
        ax.set_ylabel('Number of Articles', fontsize=12)
        ax.set_title('Distribution of Articles by Publication Year', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'year_distribution.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSaved: {OUTPUT_DIR}/year_distribution.png")
    else:
        print("No year data available")

def analyze_journal(df):
    """Analyze journal distribution"""
    print("\n" + "="*50)
    print("JOURNAL ANALYSIS")
    print("="*50)
    
    journals = df['Journal'].dropna()
    journals = journals[journals != 'N/A']
    
    if len(journals) > 0:
        print(f"Total with journal: {len(journals)}")
        print(f"Unique journals: {journals.nunique()}")
        print(f"\nTop 15 journals:")
        print(journals.value_counts().head(15))
        
        # Visualization
        fig, ax = plt.subplots(figsize=(14, 8))
        top_journals = journals.value_counts().head(15)
        ax.barh(range(len(top_journals)), top_journals.values, color='coral', edgecolor='black')
        ax.set_yticks(range(len(top_journals)))
        ax.set_yticklabels(top_journals.index, fontsize=10)
        ax.set_xlabel('Number of Articles', fontsize=12)
        ax.set_title('Top 15 Journals', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'top_journals.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSaved: {OUTPUT_DIR}/top_journals.png")
    else:
        print("No journal data available")

def analyze_year_journal_trend(df):
    """Analyze year vs journal trends"""
    print("\n" + "="*50)
    print("YEAR vs JOURNAL TREND")
    print("="*50)
    
    df_valid = df[df['Year'].notna() & (df['Journal'] != 'N/A')].copy()
    df_valid['Year'] = df_valid['Year'].astype(int)
    
    if len(df_valid) > 0:
        top_journals = df_valid['Journal'].value_counts().head(8).index.tolist()
        df_top = df_valid[df_valid['Journal'].isin(top_journals)]
        
        fig, ax = plt.subplots(figsize=(16, 8))
        colors = plt.cm.tab10(range(len(top_journals)))
        
        for i, journal in enumerate(top_journals):
            journal_data = df_top[df_top['Journal'] == journal]
            year_counts = journal_data['Year'].value_counts().sort_index()
            ax.plot(year_counts.index, year_counts.values, marker='o', 
                   label=journal, linewidth=2, color=colors[i])
        
        ax.set_xlabel('Publication Year', fontsize=12)
        ax.set_ylabel('Number of Articles', fontsize=12)
        ax.set_title('Publication Trends by Top Journals', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'year_journal_trend.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {OUTPUT_DIR}/year_journal_trend.png")
    else:
        print("Not enough data for trend analysis")

def analyze_openaccess(df):
    """Analyze open access distribution"""
    print("\n" + "="*50)
    print("OPEN ACCESS ANALYSIS")
    print("="*50)
    
    oa = df['OpenAccess'].dropna()
    oa = oa[oa != 'N/A']
    
    if len(oa) > 0:
        print(oa.value_counts())
        
        fig, ax = plt.subplots(figsize=(8, 6))
        oa_counts = oa.value_counts()
        colors = ['lightgreen', 'lightcoral'] if len(oa_counts) > 1 else ['lightgreen']
        ax.pie(oa_counts.values, labels=oa_counts.index, autopct='%1.1f%%', 
               colors=colors, startangle=90)
        ax.set_title('Open Access Distribution', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'openaccess_distribution.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {OUTPUT_DIR}/openaccess_distribution.png")

def summary_stats(df):
    """Print summary statistics"""
    print("\n" + "="*50)
    print("SUMMARY STATISTICS")
    print("="*50)
    print(f"Total articles: {len(df)}")
    print(f"With year: {(df['Year'].notna() & (df['Year'] != 'N/A')).sum()}")
    print(f"With journal: {(df['Journal'].notna() & (df['Journal'] != 'N/A')).sum()}")
    print(f"With publisher: {(df['Publisher'].notna() & (df['Publisher'] != 'N/A')).sum()}")
    
    # Save to CSV
    output_csv = os.path.join(OUTPUT_DIR, 'metadata_analysis.csv')
    df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"\nSaved CSV: {output_csv}")

def main():
    print("Loading metadata...")
    metadata = load_matching_metadata()
    
    print("\nExtracting fields...")
    df = extract_metadata_fields(metadata)
    
    # Run analyses
    analyze_year(df)
    analyze_journal(df)
    analyze_year_journal_trend(df)
    analyze_openaccess(df)
    summary_stats(df)
    
    print("\n" + "="*50)
    print("ANALYSIS COMPLETE")
    print("="*50)

if __name__ == "__main__":
    main()