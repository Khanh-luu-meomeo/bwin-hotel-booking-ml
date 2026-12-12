"""BWIN Team 33 | Member 2 | T-10: 300-DPI EDA figures.

Run from the repository or locally with:
    python3 notebooks/T10_EDA_300DPI.py

Uses the original hotel_bookings.csv when present. Otherwise reconstructs the
four EDA variables and labels from Member 2's existing *unencoded* train/test
splits. The holdout split includes all 119,390 source rows; no rows were dropped.

Do not use these descriptive figures to infer causation or future-time leakage.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'member2_preprocessing_results'
OUT = PROJECT_ROOT / 'member2_eda_results'
OUT.mkdir(parents=True, exist_ok=True)


def load_eda_data():
    csv = PROJECT_ROOT / 'hotel_bookings.csv'
    if csv.exists():
        df = pd.read_csv(csv, usecols=['hotel', 'deposit_type', 'market_segment', 'lead_time', 'is_canceled'])
        source = 'original hotel_bookings.csv'
    else:
        frames = []
        for s in ('train', 'test'):
            x = pd.read_csv(DATA_DIR / f'X_{s}_raw.csv', usecols=['hotel', 'deposit_type', 'market_segment', 'lead_time'])
            y = pd.read_csv(DATA_DIR / f'y_{s}.csv', usecols=['is_canceled'])
            assert len(x) == len(y), f'Length mismatch in {s}'
            x['is_canceled'] = y['is_canceled'].to_numpy()
            frames.append(x)
        df = pd.concat(frames, ignore_index=True)
        source = 'X_train_raw + X_test_raw, aligned with their y labels'
    assert len(df) == 119390, f'Unexpected total rows: {len(df)}'
    assert np.isclose(df['is_canceled'].mean(), 44224 / 119390, atol=1e-8)
    return df, source


def note_source(ax, detail):
    ax.text(0.0, -0.19, f'Source: Hotel Booking Demand, n=119,390. {detail}',
            transform=ax.transAxes, fontsize=8, color='#4b5563', va='top')


def save(fig, filename):
    fig.savefig(OUT / filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def bar_rates(df, col, title, filename, horizontal=False):
    grp = df.groupby(col, dropna=False)['is_canceled'].agg(['mean','size']).sort_values('size', ascending=False)
    names = grp.index.astype(str).tolist()
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    if horizontal:
        y = np.arange(len(names))
        bars = ax.barh(y, grp['mean'].to_numpy() * 100, color='#256d83', height=.64)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 125)
        for b, (rate, n) in zip(bars, zip(grp['mean'], grp['size'])):
            ax.text(b.get_width()+1.4, b.get_y()+b.get_height()/2,
                    f'{rate:.1%}  (n={n:,})', ha='left', va='center', fontsize=9)
        ax.set_xlabel('Booking cancellation rate (%)')
    else:
        x = np.arange(len(names))
        bars = ax.bar(x, grp['mean'].to_numpy() * 100, color='#256d83', width=.55)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 110)
        for b, (rate, n) in zip(bars, zip(grp['mean'], grp['size'])):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+2.0,
                    f'{rate:.1%}\nn={n:,}', ha='center', va='bottom', fontsize=9)
        ax.set_ylabel('Booking cancellation rate (%)')
    ax.set_title(title, fontsize=15, weight='bold', loc='left', pad=12)
    ax.grid(axis=('x' if horizontal else 'y'), alpha=.18)
    ax.set_axisbelow(True)
    note_source(ax, 'Descriptive association, not a causal effect.')
    fig.tight_layout()
    save(fig, filename)
    return grp


def lead_chart(df):
    lead = pd.to_numeric(df['lead_time'], errors='coerce')
    bins = [-np.inf, 0, 7, 30, 60, 90, 180, 365, np.inf]
    labels = ['0', '1–7', '8–30', '31–60', '61–90', '91–180', '181–365', '>365']
    grp = df.assign(lead_bin=pd.cut(lead, bins=bins, labels=labels)).groupby('lead_bin', observed=True)['is_canceled'].agg(['mean','size']).reindex(labels)
    fig, ax=plt.subplots(figsize=(10.2,5.8))
    x=np.arange(len(labels))
    bars=ax.bar(x, grp['mean'].to_numpy()*100, color='#256d83', width=.7)
    ax.set_xticks(x, labels)
    ax.set_xlabel('Booking lead time (days)')
    ax.set_ylabel('Cancellation rate (%)')
    ax.set_ylim(0, max(55, float(grp['mean'].max()*100)+13))
    for b,(rate,n) in zip(bars,zip(grp['mean'],grp['size'])):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.0,f'{rate:.1%}\nn={n:,}',ha='center',va='bottom',fontsize=8)
    ax.set_title('Booking cancellation rate by lead-time interval', fontsize=15, weight='bold', loc='left', pad=12)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    note_source(ax, 'Intervals are mutually exclusive; n includes both outcomes.')
    fig.tight_layout()
    save(fig, '03_cancellation_by_lead_time_300dpi.png')
    return grp


def main():
    df, source=load_eda_data()
    hotel=bar_rates(df,'hotel','Cancellation rates: City vs. Resort Hotel','01_cancellation_by_hotel_300dpi.png')
    deposit=bar_rates(df,'deposit_type','Cancellation rates by deposit type','02_cancellation_by_deposit_300dpi.png')
    lead=lead_chart(df)
    market=bar_rates(df,'market_segment','Cancellation rates by market segment','04_cancellation_by_market_segment_300dpi.png',horizontal=True)
    for name,grp in [('hotel',hotel),('deposit',deposit),('lead_time',lead),('market_segment',market)]:
        grp.to_csv(OUT / f'{name}_cancellation_summary.csv')
    lines=['BWIN | MEMBER 2 | T-10: 300 DPI EDA FIGURES','='*55,
            'Dataset: Hotel Booking Demand (n=119,390)','Source fields: '+source,
            'Target: is_canceled (1=canceled, 0=not canceled)',
            'Visualization: count-weighted descriptive cancellation rates;',
            'plot values are observed correlations, not causal or predictive effects.',
            'Caution: Undefined market_segment has n=2; do not generalize that rate.',
            'Note: Charts use 4 original included columns + labels, reconstructed',
            'from complete train/test rows if original dataset is not present.','',
            'Deliverables (300 DPI PNG):',
            ' - 01_cancellation_by_hotel_300dpi.png',
            ' - 02_cancellation_by_deposit_300dpi.png',
            ' - 03_cancellation_by_lead_time_300dpi.png',
            ' - 04_cancellation_by_market_segment_300dpi.png','',
            'Group-aware split and target handling are documented separately in',
            'member2_preprocessing_results/PREPROCESSING_REPORT.txt.',
            'This code never edits either the original CSV or train/test artifacts.']
    (OUT/'T10_EDA_README.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('DONE: 4 T-10 plots at 300 DPI, 4 CSV summaries + README')
    for p in sorted(OUT.iterdir()):print(p.name, p.stat().st_size)

if __name__=='__main__': main()
