"""
Utility script to refresh the 30-day supply chain news feed.
"""
import sys
from pathlib import Path

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.nlp_engine import fetch_30day_supply_chain_news

if __name__ == "__main__":
    print("Initiating 30-day news refresh...")
    df = fetch_30day_supply_chain_news(max_records=50, force_refresh=True)
    print(f"\n[+] Refreshed News Range : {df['date'].min()} to {df['date'].max()}")
    print(f"[+] Total Articles Ingested : {len(df)}")
    print(f"[+] Mean Disruption Score   : {df['disruption_score'].mean():.4f}")
    print("\n[+] Disruption Level Breakdown:")
    print(df['disruption_level'].value_counts().to_string())
    print("\n[+] Latest 5 Articles:")
    for _, r in df.head(5).iterrows():
        title = r['title'].encode('ascii', errors='replace').decode('ascii')
        source = r['source'].encode('ascii', errors='replace').decode('ascii')
        print(f" - [{r['date']}] ({r['disruption_score']:.2f} | {r['disruption_level']}) {source}: {title[:70]}")
