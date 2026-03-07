#!/usr/bin/env python3
"""Download OWID CO2 data and World Bank indicators."""
import os
import pandas as pd
import wbgapi as wb

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# === 1. OWID CO2 Data ===
print("Downloading OWID CO2 data...")
owid_url = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
owid = pd.read_csv(owid_url)
owid.to_csv(os.path.join(DATA_DIR, 'owid-co2-data.csv'), index=False)
print(f"  OWID: {owid.shape[0]} rows, {owid.shape[1]} columns")
print(f"  Countries: {owid['country'].nunique()}")
print(f"  Years: {owid['year'].min()} - {owid['year'].max()}")

# === 2. World Bank Data ===
print("\nDownloading World Bank data...")
# Key indicators
indicators = {
    'NY.GDP.PCAP.KD': 'gdp_per_capita_wb',          # GDP per capita (constant 2015 USD)
    'SP.POP.TOTL': 'population_wb',                   # Population
    'EG.USE.PCAP.KG.OE': 'energy_per_capita_wb',     # Energy use per capita (kg of oil equiv)
    'EG.FEC.RNEW.ZS': 'renewables_share_wb',         # Renewable energy share (%)
    'SP.URB.TOTL.IN.ZS': 'urbanization_wb',          # Urban population (%)
    'NV.IND.TOTL.ZS': 'industry_va_share_wb',        # Industry value added (% of GDP)
    'NE.TRD.GNFS.ZS': 'trade_openness_wb',           # Trade (% of GDP)
    'EN.ATM.CO2E.PC': 'co2_per_capita_wb',           # CO2 emissions (metric tons per capita)
}

wb_frames = []
for code, name in indicators.items():
    print(f"  Fetching {code} ({name})...")
    try:
        df = wb.data.DataFrame(code, time=range(1990, 2024), labels=True)
        df = df.reset_index()
        # Melt from wide to long
        time_cols = [c for c in df.columns if c.startswith('YR')]
        id_cols = [c for c in df.columns if not c.startswith('YR')]
        df_long = df.melt(id_vars=id_cols, value_vars=time_cols,
                          var_name='year_str', value_name=name)
        df_long['year'] = df_long['year_str'].str.replace('YR', '').astype(int)
        df_long = df_long[['economy', 'year', name]]
        df_long = df_long.rename(columns={'economy': 'iso_code'})
        wb_frames.append(df_long)
    except Exception as e:
        print(f"    Warning: Could not fetch {code}: {e}")

if wb_frames:
    wb_merged = wb_frames[0]
    for df in wb_frames[1:]:
        wb_merged = wb_merged.merge(df, on=['iso_code', 'year'], how='outer')
    wb_merged.to_csv(os.path.join(DATA_DIR, 'world_bank_data.csv'), index=False)
    print(f"\n  World Bank merged: {wb_merged.shape[0]} rows, {wb_merged.shape[1]} columns")
else:
    print("  Warning: No World Bank data downloaded")

print("\nData download complete!")
