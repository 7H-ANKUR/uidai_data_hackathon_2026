

import os
import glob
import csv
import sqlite3
import traceback
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


DATA_DIR = r"C:\Users\ankur\OneDrive\Documents\projects\uidai"  # <- change if needed
OUT_DIR = "./insights"
DB_FNAME = "./aadhaar_processed.db"
PDF_OUT = "./Aadhaar_15_Insights_Report.pdf"
LOG_CSV = os.path.join(OUT_DIR, "insight_run_log.csv")

# Input file patterns (adjust if your filenames differ)
ENROLL_FILES = [
    os.path.join(DATA_DIR, "api_data_aadhar_enrolment_0_500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_enrolment_500000_1000000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_enrolment_1000000_1006029.csv"),
]
BIO_FILES = [
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_0_500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_500000_1000000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_1000000_1500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_biometric_1500000_1861108.csv"),
]
DEMO_FILES = [
    os.path.join(DATA_DIR, "api_data_aadhar_demographic_0_500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_demographic_500000_1000000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_demographic_1000000_1500000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_demographic_1500000_2000000.csv"),
    os.path.join(DATA_DIR, "api_data_aadhar_demographic_2000000_2071700.csv"),
]

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- Column mapping heuristics ----------------
COMMON_COLUMN_MAP = {
    # dates
    "enrolment_date": "date", "enrollment_date": "date", "enrol_date": "date",
    "date_of_enrolment": "date", "created_at": "date", "timestamp": "date", "ts": "date", "date": "date",
    # location
    "state_name": "state", "statecode": "state", "state": "state",
    "district_name": "district", "dist": "district", "district": "district",
    "pincode": "pincode", "pin_code": "pincode", "pin": "pincode",
    # ages
    "age_0_5": "age_0_5", "age_5_17": "age_5_17", "age_18_greater": "age_18_greater",
    "age": "age", "age_years": "age",
    "gender": "gender"
}

def map_columns_once(df):
    if df is None or df.empty:
        return df, {}
    rename = {}
    for c in list(df.columns):
        lc = c.strip().lower()
        if lc in COMMON_COLUMN_MAP:
            rename[c] = COMMON_COLUMN_MAP[lc]
        else:
            s = lc.replace(" ", "_").replace("-", "_")
            if s in COMMON_COLUMN_MAP:
                rename[c] = COMMON_COLUMN_MAP[s]
    if rename:
        df = df.rename(columns=rename)
    return df, rename

def read_and_normalize(path):
    """Read a CSV and normalize columns / dates / pincode cleanup."""
    if not os.path.exists(path):
        print(f"[WARN] file not found: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        print(f"[ERR] cannot read {path}: {e}")
        return pd.DataFrame()
    df.columns = [c.strip() for c in df.columns]
    df, mapping = map_columns_once(df)
    # pincode cleanup
    if 'pincode' in df.columns:
        df['pincode'] = df['pincode'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
        df.loc[df['pincode'].str.lower() == 'nan', 'pincode'] = None
    # detect date column if not already normalized
    if 'date' not in df.columns:
        for cand in df.columns:
            if 'date' in cand.lower() or 'time' in cand.lower() or 'ts' in cand.lower():
                df = df.rename(columns={cand: 'date'})
                break
    if 'date' in df.columns:
        # try parse with two attempts (month-first, then day-first) to maximize success
        df['date'] = pd.to_datetime(df['date'], errors='coerce', dayfirst=False)
        nat_frac = df['date'].isna().mean()
        if nat_frac > 0.3:
            df['date'] = pd.to_datetime(df['date'], errors='coerce', dayfirst=True)
        df['ymd'] = df['date'].dt.date
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        df['day_of_week'] = df['date'].dt.day_name()
        df['is_sunday'] = df['day_of_week'] == 'Sunday'
    return df

def concat_files(file_list, label):
    frames = []
    for f in file_list:
        df = read_and_normalize(f)
        if df is None or df.empty:
            continue
        frames.append(df)
        print(f"[LOAD] {label}: {os.path.basename(f)} -> shape={df.shape}")
    if not frames:
        print(f"[INFO] no files loaded for {label}")
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    print(f"[INFO] combined {label} shape: {out.shape}")
    return out

# ---------------- Load data ----------------
print("Loading enrollment / biometric / demographic files from:", DATA_DIR)
enroll_df = concat_files(ENROLL_FILES, "enroll")
bio_df = concat_files(BIO_FILES, "biometric")
demo_df = concat_files(DEMO_FILES, "demographic")

# create master for storage (do not use master for enrollment-only insights)
frames_store = []
if not enroll_df.empty:
    enroll_df['_record_type'] = 'enrollment'
    frames_store.append(enroll_df)
if not bio_df.empty:
    bio_df['_record_type'] = 'biometric'
    frames_store.append(bio_df)
if not demo_df.empty:
    demo_df['_record_type'] = 'demographic'
    frames_store.append(demo_df)
master_df = pd.concat(frames_store, ignore_index=True, sort=False) if frames_store else pd.DataFrame()
print("[INFO] master_df shape:", master_df.shape)

# ---------------- Detect enrollment shape ----------------
def detect_enrollment_shape(df):
    if df is None or df.empty:
        return "none"
    agg_cols = ['age_0_5','age_5_17','age_18_greater']
    present = [c for c in agg_cols if c in df.columns]
    if present:
        stats_sum = df[present].sum().sum()
        if stats_sum > len(df) * 1.2 or (df[present] > 1).any().any():
            return "aggregated"
    if 'age' in df.columns:
        return "event"
    if len(df) < 20000:
        return "aggregated"
    return "event"

enroll_shape = detect_enrollment_shape(enroll_df)
print("[INFO] detected enrollment data shape:", enroll_shape)

# ---------------- Prepare enrollment canonical frame ----------------
def prepare_enrollment(df, shape):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    # canonicalize simple variants
    for col in ['state','district','pincode','date','ymd','month','day_of_week','is_sunday']:
        if col not in df.columns:
            for alt in df.columns:
                if alt.strip().lower() == col:
                    df = df.rename(columns={alt: col})
                    break
    if shape == 'aggregated':
        for c in ['age_0_5','age_5_17','age_18_greater']:
            if c not in df.columns:
                df[c] = 0
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
        df['total_enrollments'] = df['age_0_5'] + df['age_5_17'] + df['age_18_greater']
        df['child_share_0_5'] = np.where(df['total_enrollments']>0, df['age_0_5']/df['total_enrollments'], 0)
        df['school_share_5_17'] = np.where(df['total_enrollments']>0, df['age_5_17']/df['total_enrollments'], 0)
        df['adult_share_18_plus'] = np.where(df['total_enrollments']>0, df['age_18_greater']/df['total_enrollments'], 0)
        if 'date' in df.columns and 'ymd' not in df.columns:
            df['ymd'] = df['date'].dt.date
        return df
    else:
        # event-level: aggregate to create age buckets per group
        if 'age_group' not in df.columns and 'age' in df.columns:
            df['age'] = pd.to_numeric(df['age'], errors='coerce')
            def ag(a):
                if pd.isna(a): return 'unknown'
                if a <= 5: return '0_5'
                if a <= 17: return '5_17'
                return '18_plus'
            df['age_group'] = df['age'].apply(ag)
        groups = ['date','state','district','pincode','ymd','month','day_of_week']
        group_cols = [g for g in groups if g in df.columns]
        if not group_cols:
            agg = df.groupby(['age_group']).size().reset_index(name='count')
            pivot = agg.pivot_table(index=[], columns='age_group', values='count', fill_value=0)
            pivot = pivot.rename(columns={'0_5':'age_0_5','5_17':'age_5_17','18_plus':'age_18_greater'}).reset_index(drop=True)
            for c in ['age_0_5','age_5_17','age_18_greater']:
                if c not in pivot.columns:
                    pivot[c] = 0
            pivot['total_enrollments'] = pivot[['age_0_5','age_5_17','age_18_greater']].sum(axis=1)
            pivot['child_share_0_5'] = np.where(pivot['total_enrollments']>0, pivot['age_0_5']/pivot['total_enrollments'], 0)
            pivot['school_share_5_17'] = np.where(pivot['total_enrollments']>0, pivot['age_5_17']/pivot['total_enrollments'], 0)
            pivot['adult_share_18_plus'] = np.where(pivot['total_enrollments']>0, pivot['age_18_greater']/pivot['total_enrollments'], 0)
            return pivot
        agg = df.groupby(group_cols + ['age_group']).size().reset_index(name='count')
        pivot = agg.pivot_table(index=group_cols, columns='age_group', values='count', fill_value=0)
        pivot = pivot.rename(columns={'0_5':'age_0_5','5_17':'age_5_17','18_plus':'age_18_greater'}).reset_index()
        for c in ['age_0_5','age_5_17','age_18_greater']:
            if c not in pivot.columns:
                pivot[c] = 0
        pivot['total_enrollments'] = pivot['age_0_5'] + pivot['age_5_17'] + pivot['age_18_greater']
        pivot['child_share_0_5'] = np.where(pivot['total_enrollments']>0, pivot['age_0_5']/pivot['total_enrollments'], 0)
        pivot['school_share_5_17'] = np.where(pivot['total_enrollments']>0, pivot['age_5_17']/pivot['total_enrollments'], 0)
        pivot['adult_share_18_plus'] = np.where(pivot['total_enrollments']>0, pivot['age_18_greater']/pivot['total_enrollments'], 0)
        return pivot

enroll_prepared = prepare_enrollment(enroll_df, enroll_shape)
print("[INFO] enroll_prepared shape:", enroll_prepared.shape)
print("[INFO] enrollment columns sample:", enroll_prepared.columns.tolist()[:40])

# ---------------- derived stats ----------------
def compute_derived_stats(enroll_df):
    if enroll_df is None or enroll_df.empty:
        return pd.DataFrame()
    for c in ['state','district','pincode']:
        if c not in enroll_df.columns:
            enroll_df[c] = None
    district_agg = enroll_df.groupby(['state','district']).agg(
        total_enrollment=('total_enrollments','sum'),
        unique_pincodes=('pincode','nunique'),
        avg_child_share=('child_share_0_5','mean'),
        avg_adult_share=('adult_share_18_plus','mean')
    ).reset_index()
    district_agg['district_saturation_index'] = np.where(district_agg['unique_pincodes']>0,
                                                         district_agg['total_enrollment']/district_agg['unique_pincodes'], 0)
    # sunday load ratio
    sunday_df = pd.DataFrame()
    if 'is_sunday' in enroll_df.columns and 'district' in enroll_df.columns:
        tmp = enroll_df.groupby(['district','is_sunday']).agg(sum_enroll=('total_enrollments','sum')).reset_index()
        pvt = tmp.pivot(index='district', columns='is_sunday', values='sum_enroll').fillna(0)
        col_map = {}
        for col in pvt.columns:
            col_map[col] = 'sunday_sum' if col==True else 'weekday_sum'
        pvt = pvt.rename(columns=col_map)
        pvt['weekday_avg'] = pvt.get('weekday_sum', 0) / 6.0
        pvt['sunday_load_ratio'] = np.where(pvt['weekday_avg']>0, pvt.get('sunday_sum',0)/pvt['weekday_avg'], np.nan)
        sunday_df = pvt.reset_index()
    # pincode concentration
    pincode_share = pd.DataFrame()
    if 'district' in enroll_df.columns and 'pincode' in enroll_df.columns:
        pc = enroll_df.groupby(['district','pincode']).agg(count=('total_enrollments','sum')).reset_index()
        tot = pc.groupby('district')['count'].sum().reset_index().rename(columns={'count':'district_total'})
        pc = pc.merge(tot, on='district', how='left')
        pc['share'] = np.where(pc['district_total']>0, pc['count']/pc['district_total'], 0)
        top_share = pc.sort_values(['district','share'], ascending=[True, False]).groupby('district').first().reset_index()
        top_share = top_share.rename(columns={'share':'top_pincode_share'})
        pincode_share = top_share[['district','pincode','top_pincode_share']]
    # volatility
    volatility = pd.DataFrame()
    if 'district' in enroll_df.columns and 'month' in enroll_df.columns:
        m = enroll_df.groupby(['district','month']).agg(monthly_count=('total_enrollments','sum')).reset_index()
        vol = m.groupby('district').agg(mean=('monthly_count','mean'), std=('monthly_count','std')).reset_index()
        vol['volatility'] = np.where(vol['mean']>0, vol['std']/vol['mean'], 0)
        volatility = vol
    # peak index
    peak_index = pd.DataFrame()
    if 'district' in enroll_df.columns and 'ymd' in enroll_df.columns:
        dd = enroll_df.groupby(['district','ymd']).agg(count=('total_enrollments','sum')).reset_index()
        stats = dd.groupby('district').agg(maxd=('count','max'), meand=('count','mean')).reset_index()
        stats['peak_load_index'] = np.where(stats['meand']>0, stats['maxd']/stats['meand'], 0)
        peak_index = stats[['district','peak_load_index']]
    # merge metrics
    if not sunday_df.empty:
        district_agg = district_agg.merge(sunday_df[['district','sunday_load_ratio']], on='district', how='left')
    if not pincode_share.empty:
        district_agg = district_agg.merge(pincode_share[['district','top_pincode_share']], on='district', how='left')
    if not volatility.empty:
        district_agg = district_agg.merge(volatility[['district','volatility']], on='district', how='left')
    if not peak_index.empty:
        district_agg = district_agg.merge(peak_index, on='district', how='left')
    district_agg = district_agg.fillna(0)
    return district_agg

derived_stats = compute_derived_stats(enroll_prepared)
print("[INFO] derived_stats shape:", derived_stats.shape)

# ---------------- Persist processed tables ----------------
print("[INFO] writing SQLite DB:", DB_FNAME)
conn = sqlite3.connect(DB_FNAME)
try:
    if not enroll_prepared.empty:
        enroll_prepared.to_sql("enroll", conn, if_exists="replace", index=False)
    if not bio_df.empty:
        bio_df.to_sql("bio", conn, if_exists="replace", index=False)
    if not demo_df.empty:
        demo_df.to_sql("demo", conn, if_exists="replace", index=False)
    if not master_df.empty:
        master_df.to_sql("master", conn, if_exists="replace", index=False)
    if not derived_stats.empty:
        derived_stats.to_sql("derived_stats", conn, if_exists="replace", index=False)
finally:
    conn.close()
print("[INFO] SQLite write complete.")

# ---------------- Utility functions ----------------
def save_fig(fig, fname):
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print("[SAVED]", path)
    return path

def placeholder_image(path, text):
    fig, ax = plt.subplots(figsize=(11,8.5))
    ax.text(0.5, 0.5, text, ha='center', va='center', fontsize=12, wrap=True)
    ax.axis('off')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print("[PLACEHOLDER SAVED]", path)

# ---------------- Insight functions (1..15) ----------------
# Each returns a matplotlib.Figure or None if missing required data.

def insight_01_sunday_surge():
    df = enroll_prepared
    if df.empty or 'day_of_week' not in df.columns:
        return None
    cols = ['age_0_5','age_5_17','age_18_greater']
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    pivot = df.groupby('day_of_week')[cols].sum()
    days_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    pivot = pivot.reindex(days_order).fillna(0)
    fig, ax = plt.subplots(figsize=(10,5))
    im = ax.imshow(pivot.values, aspect='auto')
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(['0-5','5-17','18+'], rotation=45)
    ax.set_title("Sunday Surge — Enrollments by Day-of-Week & Age Group")
    fig.colorbar(im, ax=ax).set_label("Enrollments")
    return fig

def insight_02_sunday_load_ratio():
    if derived_stats.empty or 'sunday_load_ratio' not in derived_stats.columns:
        return None
    df = derived_stats.copy()
    df['label'] = df['district'] + ", " + df['state'].fillna('')
    top = df.sort_values('sunday_load_ratio', ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    ax.barh(top['label'], top['sunday_load_ratio'])
    ax.invert_yaxis()
    ax.set_xlabel("Sunday Load Ratio (Sunday / weekday avg)")
    ax.set_title("Districts: Sunday Load Ratio — worker-constrained districts (proxy)")
    return fig

def insight_03_july_spike():
    df = enroll_prepared
    if df.empty or 'ymd' not in df.columns:
        return None
    if 'age_5_17' in df.columns and df['age_5_17'].sum() > 0:
        daily = df.groupby('ymd')['age_5_17'].sum().reset_index(name='count')
    else:
        daily = df.groupby('ymd')['total_enrollments'].sum().reset_index(name='count')
    if daily.empty:
        return None
    daily['ymd'] = pd.to_datetime(daily['ymd'])
    daily = daily.sort_values('ymd')
    fig, ax = plt.subplots(figsize=(14,4))
    ax.plot(daily['ymd'], daily['count'], lw=0.9)
    ax.fill_between(daily['ymd'], 0, daily['count'], where=daily['ymd'].dt.month==7, color='orange', alpha=0.2)
    ax.set_title("School Admission Hammer — Daily enrollments (July highlighted)")
    ax.set_ylabel("Enrollments (age 5-17 if available)")
    ax.set_xlabel("Date")
    return fig

def insight_04_monsoon_paralysis():
    df = enroll_prepared
    if df.empty or 'month' not in df.columns or 'state' not in df.columns:
        return None
    monthly = df.groupby(['state','month'])['total_enrollments'].sum().reset_index()
    top_states = monthly.groupby('state')['total_enrollments'].sum().nlargest(6).index.tolist()
    plot_df = monthly[monthly['state'].isin(top_states)].pivot(index='month', columns='state', values='total_enrollments').fillna(0)
    fig, ax = plt.subplots(figsize=(12,6))
    plot_df.plot(ax=ax)
    ax.axvspan(6-0.5, 8+0.5, color='lightblue', alpha=0.2)
    ax.set_title("Monsoon Paralysis — Monthly enrollments (Jun-Aug shaded)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Enrollments")
    return fig

def insight_05_biometric_cliff():
    df = enroll_prepared
    if df.empty or 'age_0_5' not in df.columns or 'district' not in df.columns:
        return None
    agg = df.groupby(['state','district'])['age_0_5'].sum().reset_index()
    agg['pred_2030'] = (agg['age_0_5'] * 0.9).round().astype(int)
    top = agg.sort_values('pred_2030', ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10,6))
    ax.barh(top['district'] + ", " + top['state'], top['pred_2030'])
    ax.invert_yaxis()
    ax.set_xlabel("Predicted MBUs (2030, 90% uptake)")
    ax.set_title("Biometric Cliff (2030) — Top 20 Districts")
    return fig

def insight_06_identity_maturity():
    df = enroll_prepared
    if df.empty or 'district' not in df.columns:
        return None
    cols = ['age_0_5','age_5_17','age_18_greater']
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    agg = df.groupby(['state','district'])[cols].sum().reset_index()
    agg['total'] = agg[cols].sum(axis=1)
    agg = agg[agg['total']>0]
    agg['identity_maturity_pct'] = agg['age_0_5'] / agg['total'] * 100
    top = agg.sort_values('identity_maturity_pct', ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    ax.barh(top['district'] + ", " + top['state'], top['identity_maturity_pct'])
    ax.invert_yaxis()
    ax.set_xlabel("Identity Maturity (%)")
    ax.set_title("Identity Maturity Index — Top districts by 0-5 share")
    return fig

def insight_07_service_deserts():
    df = enroll_prepared
    if df.empty or 'pincode' not in df.columns:
        return None
    pcounts = df.groupby('pincode')['total_enrollments'].sum().sort_values()
    pcounts = pcounts[~pcounts.index.isnull()]
    low = pcounts.head(30)
    if low.empty:
        return None
    fig, ax = plt.subplots(figsize=(8,9))
    low.plot(kind='barh', ax=ax)
    ax.invert_yaxis()
    ax.set_title("Aadhaar Service Deserts — Lowest 30 Pincodes")
    ax.set_xlabel("Enrollments")
    return fig

def insight_08_district_saturation():
    if derived_stats.empty:
        return None
    top = derived_stats.sort_values('district_saturation_index', ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    ax.barh(top['district'] + ", " + top['state'], top['district_saturation_index'])
    ax.invert_yaxis()
    ax.set_xlabel("Enrollments per unique pincode")
    ax.set_title("District Saturation Index — Top 30")
    return fig

def insight_09_pincode_concentration():
    if derived_stats.empty or 'top_pincode_share' not in derived_stats.columns:
        return None
    df = derived_stats.copy()
    df['label'] = df['district'] + ", " + df['state'].fillna('')
    top = df.sort_values('top_pincode_share', ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    ax.barh(top['label'], top['top_pincode_share'])
    ax.invert_yaxis()
    ax.set_xlabel("Top pincode share (fraction)")
    ax.set_title("Pincode Concentration Risk — Top 30 districts")
    return fig

def insight_10_service_load_forecast():
    df = enroll_prepared
    if df.empty or 'ymd' not in df.columns:
        return None
    daily = df.groupby('ymd')['total_enrollments'].sum().reset_index()
    daily['ymd'] = pd.to_datetime(daily['ymd'])
    daily = daily.sort_values('ymd')
    if daily.empty:
        return None
    daily['rolling_30'] = daily['total_enrollments'].rolling(window=30, min_periods=7).mean()
    fig, ax = plt.subplots(figsize=(12,4))
    ax.plot(daily['ymd'], daily['total_enrollments'], label='Daily', alpha=0.6)
    ax.plot(daily['ymd'], daily['rolling_30'], label='30-day rolling', lw=2)
    ax.legend(); ax.set_title("Service Load Forecast: daily + 30-day rolling")
    ax.set_xlabel("Date"); ax.set_ylabel("Enrollments")
    return fig

def insight_11_migration_magnet_proxy():
    df = enroll_prepared
    if df.empty or 'district' not in df.columns or 'adult_share_18_plus' not in df.columns:
        return None
    agg = df.groupby(['state','district'])[['adult_share_18_plus','total_enrollments']].mean().reset_index()
    agg = agg[agg['total_enrollments'] >= 50]
    top = agg.sort_values('adult_share_18_plus', ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    ax.barh(top['district'] + ", " + top['state'], (top['adult_share_18_plus']*100).round(2))
    ax.invert_yaxis()
    ax.set_xlabel("Adult share (%)")
    ax.set_title("Migration Magnet (proxy) — adult share by district")
    return fig

def insight_12_child_dropout_proxy():
    df = enroll_prepared
    if df.empty or 'state' not in df.columns:
        return None
    if 'age_0_5' not in df.columns or 'age_5_17' not in df.columns:
        return None
    enroll0 = df.groupby('state')['age_0_5'].sum()
    enroll5 = df.groupby('state')['age_5_17'].sum()
    merged = pd.concat([enroll0, enroll5], axis=1).fillna(0)
    merged.columns = ['enrolled_0_5','enrolled_5_17']
    merged = merged[merged['enrolled_0_5']>0]
    merged['retention_proxy'] = merged['enrolled_5_17'] / merged['enrolled_0_5']
    top = merged.sort_values('retention_proxy').head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    top['retention_proxy'].plot(kind='barh', ax=ax)
    ax.invert_yaxis(); ax.set_title("Child Aadhaar Drop-off (proxy): (5-17)/(0-5) by state")
    ax.set_xlabel("Retention proxy (higher = better)")
    return fig

def insight_13_enrollment_volatility():
    if derived_stats.empty or 'volatility' not in derived_stats.columns:
        return None
    top = derived_stats.sort_values('volatility', ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    ax.barh(top['district'] + ", " + top['state'], top['volatility'])
    ax.invert_yaxis(); ax.set_title("Enrollment Volatility (std/mean monthly) — Top 30 districts")
    return fig

def insight_14_peak_load_stress():
    if derived_stats.empty or 'peak_load_index' not in derived_stats.columns:
        return None
    top = derived_stats.sort_values('peak_load_index', ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(10,8))
    ax.barh(top['district'] + ", " + top['state'], top['peak_load_index'])
    ax.invert_yaxis(); ax.set_title("Peak Load Stress Index (max daily / avg daily) — Top 30 districts")
    return fig

def insight_15_non_human_pattern_detection():
    df = enroll_prepared
    if df.empty or 'pincode' not in df.columns or 'ymd' not in df.columns:
        return None
    daily = df.groupby(['pincode','ymd']).agg(cnt=('total_enrollments','sum')).reset_index()
    stats = daily.groupby('pincode')['cnt'].agg(['mean','std','count']).reset_index()
    if stats['std'].isna().all():
        return None
    fig, ax = plt.subplots(figsize=(10,5))
    ax.hist(stats['std'].dropna(), bins=80)
    ax.set_title("Distribution of daily std across pincodes — low-std tail flags anomalies (statistical only)")
    ax.set_xlabel("Std of daily enrollments")
    return fig

# ---------------- Run insights and save ----------------
insight_functions = [
    ("01_sunday_surge.png", insight_01_sunday_surge),
    ("02_sunday_load_ratio.png", insight_02_sunday_load_ratio),
    ("03_july_spike.png", insight_03_july_spike),
    ("04_monsoon_paralysis.png", insight_04_monsoon_paralysis),
    ("05_biometric_cliff.png", insight_05_biometric_cliff),
    ("06_identity_maturity.png", insight_06_identity_maturity),
    ("07_service_deserts.png", insight_07_service_deserts),
    ("08_district_saturation.png", insight_08_district_saturation),
    ("09_pincode_concentration.png", insight_09_pincode_concentration),
    ("10_service_load_forecast.png", insight_10_service_load_forecast),
    ("11_migration_magnet_proxy.png", insight_11_migration_magnet_proxy),
    ("12_child_dropout_proxy.png", insight_12_child_dropout_proxy),
    ("13_enrollment_volatility.png", insight_13_enrollment_volatility),
    ("14_peak_load_stress.png", insight_14_peak_load_stress),
    ("15_non_human_pattern_detection.png", insight_15_non_human_pattern_detection),
]

run_log = []
saved_pngs = []

def safe_run(fn):
    try:
        fig = fn()
        return fig, None
    except Exception as e:
        return None, f"EXCEPTION: {e}\n{traceback.format_exc()}"

for fname, fn in insight_functions:
    start = datetime.utcnow().isoformat()
    fig, err = safe_run(fn)
    if fig is None:
        msg = err if err else "missing required columns/data (insight skipped)"
        run_log.append({"insight": fname, "status": "skipped", "message": msg, "png": "", "started_at": start, "finished_at": datetime.utcnow().isoformat()})
        print(f"[SKIP] {fname} -> {msg}")
        continue
    try:
        path = save_fig(fig, fname)
        saved_pngs.append(path)
        run_log.append({"insight": fname, "status": "ok", "message": "saved", "png": path, "started_at": start, "finished_at": datetime.utcnow().isoformat()})
    except Exception as e:
        run_log.append({"insight": fname, "status": "error", "message": f"save_error: {e}", "png": "", "started_at": start, "finished_at": datetime.utcnow().isoformat()})
        print(f"[ERR] saving {fname}: {e}")

# write run log CSV (ensure directory exists)
os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)
with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["insight","status","message","png","started_at","finished_at"])
    writer.writeheader()
    for r in run_log:
        writer.writerow(r)
print("[INFO] insight run log written:", LOG_CSV)

# ---------------- combine saved PNGs into PDF ----------------
if saved_pngs:
    with PdfPages(PDF_OUT) as pdf:
        for p in sorted(saved_pngs):
            try:
                fig = plt.figure(figsize=(11,8.5))
                img = plt.imread(p)
                plt.imshow(img); plt.axis('off')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)
            except Exception as e:
                print("[WARN] failed to add to PDF:", p, e)
    print("[INFO] PDF created:", PDF_OUT)
else:
    print("[INFO] No visuals generated; PDF not created.")

print("DONE. Visuals (and log) are in:", OUT_DIR)
