import pandas as pd
from ucimlrepo import fetch_ucirepo
import os

def load_cdc_diabetes_data(save_dir='data'):
    """
    Fetches the CDC Diabetes Health Indicators dataset (ID 891)
    and saves it to CSV.
    """
    print("Fetching CDC Diabetes Health Indicators dataset (ID 891)...")
    try:
        cdc_diabetes_health_indicators = fetch_ucirepo(id=891) 
    except Exception as e:
        print(f"Error fetching dataset: {e}")
        return None, None
    
    X = cdc_diabetes_health_indicators.data.features 
    y = cdc_diabetes_health_indicators.data.targets 
    
    os.makedirs(save_dir, exist_ok=True)
    
    df = pd.concat([X, y], axis=1)
    
    # Balance classes to a 50-50 split by undersampling the majority class (70,692 total rows).
    df_pos = df[df['Diabetes_binary'] == 1]
    df_neg = df[df['Diabetes_binary'] == 0].sample(n=len(df_pos), random_state=42)
    df_balanced = pd.concat([df_pos, df_neg]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    csv_path = os.path.join(save_dir, 'cdc_diabetes_health_indicators.csv')
    df_balanced.to_csv(csv_path, index=False)
    print(f"Data saved to {csv_path}")
    
    print("\nDataset Info:")
    print(f"Shape: {df_balanced.shape}")
    print("\nColumns:")
    print(df_balanced.columns.tolist())
    
    return df_balanced.drop(columns=['Diabetes_binary']), df_balanced[['Diabetes_binary']]

if __name__ == '__main__':
    load_cdc_diabetes_data()
