"""
Data Quality Reporting Engine.

Generates:
- Column-level quality report (DataFrame)
- Missing-value heatmap (PNG)
- Duplicate summary
- Outlier summary
- Schema validation report
- Before-vs-after comparison
- Cleaning audit log (Markdown + CSV)
- Data Quality Score (transparent, documented formula)
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 150
sns.set_theme(style="whitegrid", palette="muted")


# ---------------------------------------------------------------------------
# Column-level quality report
# ---------------------------------------------------------------------------

def column_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Comprehensive per-column quality metrics.

    Returns DataFrame with columns:
      column, dtype, n_rows, n_unique, null_count, null_pct,
      min, max, mean, median, std, skew, kurtosis,
      is_numeric, is_categorical, is_date, top_values
    """
    records = []
    for col in df.columns:
        s = df[col]
        n = len(s)
        rec = {
            'column': col,
            'dtype': str(s.dtype),
            'n_rows': n,
            'n_unique': s.nunique(dropna=True),
            'null_count': int(s.isna().sum()),
            'null_pct': round(s.isna().mean() * 100, 2),
        }

        if pd.api.types.is_numeric_dtype(s):
            rec['is_numeric'] = True
            rec['min'] = s.min()
            rec['max'] = s.max()
            rec['mean'] = s.mean()
            rec['median'] = s.median()
            rec['std'] = s.std()
            rec['skew'] = s.skew()
            rec['kurtosis'] = s.kurtosis()
        else:
            rec['is_numeric'] = False
            rec['min'] = rec['max'] = rec['mean'] = rec['median'] = rec['std'] = rec['skew'] = rec['kurtosis'] = None

        # Categorical-ish
        is_cat = pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
        if is_cat:
            cardinality = s.nunique(dropna=True) / max(n, 1)
            is_cat = cardinality < 0.5
        rec['is_categorical'] = is_cat

        # Date-ish
        rec['is_date'] = pd.api.types.is_datetime64_any_dtype(s)

        # Top 3 values
        vc = s.value_counts(dropna=True).head(3)
        rec['top_values'] = '; '.join([f"{k} ({v})" for k, v in vc.items()])

        records.append(rec)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Missing-value heatmap
# ---------------------------------------------------------------------------

def plot_missing_heatmap(df: pd.DataFrame, output_path: Path, max_rows: int = 500) -> Path:
    """Plot a heatmap of missing values (rows x cols)."""
    fig, ax = plt.subplots(figsize=(12, max(6, min(12, df.shape[0] / 20))))
    heatmap_data = df.isna()
    if len(df) > max_rows:
        heatmap_data = heatmap_data.head(max_rows)
    sns.heatmap(heatmap_data, cbar=False, cmap='Reds', ax=ax,
                yticklabels=False, xticklabels=True)
    ax.set_title(f'Missing Value Heatmap (first {len(heatmap_data)} rows)', fontweight='bold', pad=15)
    ax.set_xlabel('Columns')
    ax.set_ylabel('Rows')
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    logger.info(f"Missing heatmap saved: {output_path}")
    return output_path


def plot_missing_bar(df: pd.DataFrame, output_path: Path) -> Path:
    """Bar chart of null percentage per column."""
    null_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#dc2626' if p > 20 else '#f59e0b' if p > 5 else '#16a34a' for p in null_pct]
    bars = ax.barh(range(len(null_pct)), null_pct, color=colors, edgecolor='none')
    ax.set_yticks(range(len(null_pct)))
    ax.set_yticklabels(null_pct.index, fontsize=9)
    ax.set_xlabel('Null Percentage (%)')
    ax.set_title('Missing Values by Column', fontweight='bold', pad=15)
    ax.invert_yaxis()
    for bar, pct in zip(bars, null_pct):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{pct:.1f}%', va='center', fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Duplicate summary
# ---------------------------------------------------------------------------

def duplicate_report(df: pd.DataFrame, key_columns: List[str] = None) -> Dict:
    """Generate duplicate summary statistics."""
    full_dupes = df.duplicated(keep=False).sum()
    full_dupes_remove = df.duplicated(keep='first').sum()
    result = {
        'full_duplicate_rows': int(full_dupes),
        'full_duplicate_groups': int(df.duplicated(keep='first').sum()),
        'full_duplicates_to_remove': int(full_dupes_remove),
        'total_rows': int(len(df)),
    }
    if key_columns:
        key_dupes = df.duplicated(subset=key_columns, keep=False).sum()
        key_dupes_remove = df.duplicated(subset=key_columns, keep='first').sum()
        result['key_duplicates'] = {
            'key_columns': key_columns,
            'duplicated_rows': int(key_dupes),
            'groups': int(df.duplicated(subset=key_columns, keep='first').sum()),
            'to_remove': int(key_dupes_remove),
        }
    return result


# ---------------------------------------------------------------------------
# Outlier summary
# ---------------------------------------------------------------------------

def outlier_summary(
    df: pd.DataFrame,
    numeric_columns: List[str] = None,
    methods: List[str] = None
) -> pd.DataFrame:
    """
    Identify outliers for numeric columns using IQR and/or z-score.

    Returns a DataFrame with per-column outlier counts.
    """
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    if methods is None:
        methods = ['iqr', 'zscore']

    from cleaning import identify_outliers_iqr, identify_outliers_zscore

    records = []
    for col in numeric_columns:
        s = pd.to_numeric(df[col], errors='coerce')
        if s.notna().sum() < 4:
            records.append({'column': col, 'method': 'insufficient_data', 'outliers': 0})
            continue

        if 'iqr' in methods:
            mask = identify_outliers_iqr(s)
            records.append({'column': col, 'method': 'IQR (1.5x)', 'outliers': int(mask.sum()),
                            'pct_of_total': round(mask.sum() / len(df) * 100, 2)})

        if 'zscore' in methods:
            mask = identify_outliers_zscore(s)
            records.append({'column': col, 'method': 'Z-score (>3)', 'outliers': int(mask.sum()),
                            'pct_of_total': round(mask.sum() / len(df) * 100, 2)})

    return pd.DataFrame(records)


def plot_outlier_boxplots(
    df: pd.DataFrame,
    columns: List[str],
    output_path: Path,
    max_cols: int = 4
) -> Path:
    """Boxplots for outlier visualization."""
    n = min(len(columns), max_cols)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 5), squeeze=False)
    for i, col in enumerate(columns[:n]):
        s = pd.to_numeric(df[col], errors='coerce')
        ax = axes[0, i]
        ax.boxplot(s.dropna(), vert=True, showfliers=True)
        ax.set_title(col, fontsize=10)
        ax.set_ylabel('Value')
    fig.suptitle('Outlier Detection: Boxplots', fontweight='bold', fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Schema validation report
# ---------------------------------------------------------------------------

def schema_validation_report(
    df: pd.DataFrame,
    expected: Dict[str, str]
) -> pd.DataFrame:
    """
    Compare actual vs expected schema.

    `expected` is {column_name: expected_dtype_category}
    where dtype_category in ['numeric', 'categorical', 'date', 'id'].
    """
    records = []
    for col, exp in expected.items():
        if col not in df.columns:
            records.append({'column': col, 'status': 'MISSING', 'actual_dtype': None,
                            'expected': exp, 'notes': 'Column absent from DataFrame'})
            continue
        s = df[col]
        actual = _categorize_dtype(s)
        status = 'MATCH' if actual == exp else 'MISMATCH'
        notes = ''
        if actual != exp:
            notes = f"Expected {exp} but found {actual}"
        records.append({'column': col, 'status': status, 'actual_dtype': str(s.dtype),
                        'expected': exp, 'notes': notes})
    # Check for unexpected columns
    for col in df.columns:
        if col not in expected:
            records.append({'column': col, 'status': 'UNEXPECTED', 'actual_dtype': str(df[col].dtype),
                            'expected': 'N/A', 'notes': 'Column not in expected schema'})
    return pd.DataFrame(records)


def _categorize_dtype(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        return 'date'
    if pd.api.types.is_numeric_dtype(s):
        return 'numeric'
    if s.nunique(dropna=True) == len(s):
        return 'id'
    return 'categorical'


# ---------------------------------------------------------------------------
# Before-vs-after comparison
# ---------------------------------------------------------------------------

def before_after_comparison(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Summarize key metrics before and after cleaning."""
    records = []
    metrics = [
        ('rows', lambda df: len(df)),
        ('columns', lambda df: len(df.columns)),
        ('total_nulls', lambda df: int(df.isna().sum().sum())),
        ('null_pct', lambda df: round(df.isna().mean().mean() * 100, 2)),
        ('duplicate_rows', lambda df: int(df.duplicated().sum())),
        ('numeric_cols', lambda df: len(df.select_dtypes(include=[np.number]).columns)),
        ('categorical_cols', lambda df: len(df.select_dtypes(include=['object', 'string']).columns)),
        ('date_cols', lambda df: len(df.select_dtypes(include=['datetime64']).columns)),
    ]
    for name, fn in metrics:
        records.append({
            'metric': name,
            'before': fn(before),
            'after': fn(after),
            'delta': fn(after) - fn(before) if isinstance(fn(before), (int, float)) else 'N/A',
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Audit log export
# ---------------------------------------------------------------------------

def write_audit_log(
    audit_df: pd.DataFrame,
    output_md: Path,
    output_csv: Path
) -> Tuple[Path, Path]:
    """Write audit log as both Markdown and CSV."""
    # CSV
    audit_df.to_csv(output_csv, index=False)

    # Markdown
    md_lines = [
        "# Cleaning Audit Log",
        "",
        f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Total steps:** {len(audit_df)}",
        f"**Rows before:** {audit_df['before_rows'].iloc[0] if len(audit_df) else 'N/A'}",
        f"**Rows after:** {audit_df['after_rows'].iloc[-1] if len(audit_df) else 'N/A'}",
        f"**Total affected rows:** {audit_df['affected_rows'].sum()}",
        "",
        "## Step-by-Step",
        "",
        "| Step | Operation | Decision | Rationale | Before | After | Affected | Detail |",
        "|------|-----------|----------|-----------|--------|-------|----------|--------|",
    ]
    for _, r in audit_df.iterrows():
        md_lines.append(
            f"| {r['step']} | {r['operation']} | {r['decision']} | "
            f"{r['rationale']} | {r['before_rows']} | {r['after_rows']} | "
            f"{r['affected_rows']} | {r['detail']} |"
        )
    md_lines.extend(["", "---", "*End of audit log*"])
    output_md.write_text('\n'.join(md_lines), encoding='utf-8')
    return output_md, output_csv


# ---------------------------------------------------------------------------
# Data Quality Score
# ---------------------------------------------------------------------------

def calculate_dq_score(
    df: pd.DataFrame,
    audit_df: pd.DataFrame,
    weights: Dict[str, float] = None
) -> Dict:
    """
    Transparent, documented Data Quality Score (0-100).

    Default weights (sum to 1.0):
    - Completeness (null_pct): 0.30
    - Uniqueness (duplicates): 0.20
    - Validity (type conformance): 0.20
    - Consistency (categorical/std formats): 0.15
    - Accuracy proxy (outliers flagged): 0.15

    Each sub-score is 0-100. The final score is weighted sum.
    """
    if weights is None:
        weights = {
            'completeness': 0.30,
            'uniqueness': 0.20,
            'validity': 0.20,
            'consistency': 0.15,
            'accuracy': 0.15,
        }

    n = len(df)
    if n == 0:
        return {'score': 0, 'components': {}, 'notes': 'Empty DataFrame'}

    # 1. Completeness: inverse of overall null percentage
    null_pct = (df.isna().sum().sum() / (n * len(df.columns))) * 100
    completeness = max(0, 100 - null_pct * 2)  # 50% nulls -> 0, 0% nulls -> 100

    # 2. Uniqueness: inverse of duplicate percentage
    dup_pct = (df.duplicated().sum() / n) * 100
    uniqueness = max(0, 100 - dup_pct * 10)  # 10% dupes -> 0

    # 3. Validity: fraction of columns matching expected types (simple heuristic)
    # We score based on whether numeric columns are truly numeric, dates are parseable, etc.
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    date_cols = df.select_dtypes(include=['datetime64']).columns
    cat_cols = df.select_dtypes(include=['object', 'string']).columns
    validity = 100.0
    # Penalize if expected numeric columns have nulls that couldn't be parsed
    for c in numeric_cols:
        if df[c].isna().any():
            validity -= 5
    for c in date_cols:
        if df[c].isna().any():
            validity -= 5
    validity = max(0, validity)

    # 4. Consistency: categorical columns with low variation (standardized)
    consistency = 100.0
    for c in cat_cols:
        vc = df[c].value_counts()
        if len(vc) > 1:
            # Check for case/space variants that suggest inconsistency
            variants = [str(v).strip().lower() for v in vc.index]
            if len(set(variants)) < len(variants):
                consistency -= 3
    consistency = max(0, consistency)

    # 5. Accuracy proxy: outlier flags present (shows we identified them)
    # Count outlier columns from audit log
    outlier_steps = audit_df[audit_df['operation'].str.contains('outlier', case=False)]
    accuracy = min(100, 100 * (1 - len(outlier_steps) * 0.05))  # slight penalty per outlier col

    score = sum(weights[k] * v for k, v in {
        'completeness': completeness,
        'uniqueness': uniqueness,
        'validity': validity,
        'consistency': consistency,
        'accuracy': accuracy,
    }.items())

    return {
        'score': round(score, 1),
        'components': {
            'completeness': round(completeness, 1),
            'uniqueness': round(uniqueness, 1),
            'validity': round(validity, 1),
            'consistency': round(consistency, 1),
            'accuracy': round(accuracy, 1),
        },
        'weights': weights,
        'formula': ('score = Σ weight_i × component_i; '
                    'completeness = 100 - 2×null%; '
                    'uniqueness = 100 - 10×dup%; '
                    'validity = 100 - 5×bad_numeric_cols - 5×bad_date_cols; '
                    'consistency = 100 - 3×inconsistent_categoricals; '
                    'accuracy = 100 - 5×outlier_cols'),
        'notes': 'All sub-scores capped at [0, 100]. Formula is intentionally transparent '
                 'and adjustable via weights.'
    }


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def generate_html_report(
    output_path: Path,
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    col_quality: pd.DataFrame,
    audit_df: pd.DataFrame,
    dq_score: Dict,
    schema_report: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    figures_dir: Path,
    dataset_meta: Dict = None
) -> Path:
    """Generate a self-contained HTML report with embedded figures."""
    import base64

    def embed(fname):
        fpath = figures_dir / fname
        if fpath.exists():
            with open(fpath, 'rb') as f:
                b64 = base64.b64encode(f.read()).decode()
            return f'<img src="data:image/png;base64,{b64}" style="max-width:100%;border:1px solid #e5e7eb;border-radius:6px">'
        return f'<p style="color:#dc2626">Missing: {fname}</p>'

    ba = before_after_comparison(before_df, after_df)

    html = f'''<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Data Quality Report</title>
<style>
*{{box-sizing:border-box}}body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;padding:20px;background:#f8f9fa;color:#1f2937}}
.wrap{{max-width:1100px;margin:0 auto;background:#fff;border-radius:14px;box-shadow:0 4px 20px rgba(0,0,0,0.06);overflow:hidden}}
header{{background:linear-gradient(135deg,#2b5c8f,#1e3a5f);color:#fff;padding:28px 32px}}
h1{{margin:0;font-size:24px}}h2{{font-size:18px;color:#1e3a5f;border-bottom:2px solid #2b5c8f;padding-bottom:6px;margin-top:0}}
section{{padding:26px 32px;border-bottom:1px solid #f0f0f0}}section:last-child{{border-bottom:none}}
.fig{{text-align:center;margin:18px 0}}
table{{border-collapse:collapse;width:100%;margin-top:12px;font-size:13px}}th,td{{padding:7px 10px;border:1px solid #e5e7eb;text-align:center}}
th{{background:#f3f4f6;font-weight:600}}tr:nth-child(even) td{{background:#fafbfc}}
.badge{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600}}
.badge-ok{{background:#dcfce7;color:#166534}}.badge-warn{{background:#fef9c3;color:#854d0e}}.badge-bad{{background:#fee2e2;color:#991b1b}}
.kpi{{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}}
.kpi-item{{background:#f3f4f6;padding:12px 20px;border-radius:8px;min-width:140px}}
.kpi-label{{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em}}
.kpi-value{{font-size:20px;font-weight:700;color:#1e3a5f}}
footer{{padding:18px;text-align:center;font-size:12px;color:#9ca3af;background:#fafafa}}
</style></head><body>
<div class="wrap">
<header><h1>Data Quality & Cleaning Report</h1>
<p>{dataset_meta.get("name","Titanic Messy Dataset")} — {dataset_meta.get("raw_rows","N/A")} rows × {dataset_meta.get("raw_columns","N/A")} cols</p></header>

<section><h2>📊 Executive Summary</h2>
<div class="kpi">
<div class="kpi-item"><div class="kpi-label">Data Quality Score</div><div class="kpi-value">{dq_score["score"]}/100</div></div>
<div class="kpi-item"><div class="kpi-label">Rows Processed</div><div class="kpi-value">{len(after_df):,}</div></div>
<div class="kpi-item"><div class="kpi-label">Cleaning Steps</div><div class="kpi-value">{len(audit_df)}</div></div>
<div class="kpi-item"><div class="kpi-label">Rows Removed</div><div class="kpi-value">{len(before_df) - len(after_df):,}</div></div>
</div>

<h3>Component Scores</h3>
<table><tr><th>Dimension</th><th>Weight</th><th>Score</th></tr>
{"".join(f'<tr><td>{k}</td><td>{dq_score["weights"].get(k,0):.0%}</td><td>{dq_score["components"].get(k,0):.1f}</td></tr>' for k in ["completeness","uniqueness","validity","consistency","accuracy"])}
</table>
<p><em>Formula: {dq_score["formula"]}</em></p>
</section>

<section><h2>🔍 Before vs After</h2>
{ba.to_html(border=0, index=False, classes='')}
</section>

<section><h2>📋 Column Quality Profile</h2>
{col_quality.to_html(border=0, index=False, float_format=lambda v: f'{v:.2f}')}
</section>

<section><h2>✅ Schema Validation</h2>
{schema_report.to_html(border=0, index=False)}
</section>

<section><h2>🎯 Outlier Summary</h2>
{outlier_summary.to_html(border=0, index=False)}
</section>

<section><h2>📈 Visualizations</h2>
<h3>Missing Values — Bar</h3>
{embed('missing_bar.png')}
<h3>Missing Values — Heatmap</h3>
{embed('missing_heatmap.png')}
<h3>Outlier Boxplots</h3>
{embed('outlier_boxplots.png')}
</section>

<footer>Generated by Data Cleaning Pipeline — all metrics computed from actual data. No fabricated values.</footer>
</div></body></html>'''

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding='utf-8')
    logger.info(f"HTML report generated: {output_path}")
    return output_path


def generate_full_report(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    output_dir: Path,
    figures_dir: Path,
    dataset_meta: Dict = None
) -> Dict:
    """
    Orchestrates the entire reporting pipeline:
    - Column quality profile
    - Missing heatmap + bar
    - Outlier boxplots
    - Schema validation report
    - Outlier summary
    - Before/after comparison
    - Data quality score
    - HTML report + Markdown audit log
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Generate figures
    plot_missing_bar(after_df, figures_dir / 'missing_bar.png')
    plot_missing_heatmap(after_df, figures_dir / 'missing_heatmap.png')

    numeric_cols = after_df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        plot_outlier_boxplots(after_df, numeric_cols, figures_dir / 'outlier_boxplots.png')

    # Column quality
    col_quality = column_quality_report(after_df)

    # Schema validation (expected schema for this dataset)
    expected = {
        'passenger_id': 'id',
        'survived': 'categorical',
        'pclass': 'categorical',
        'full_name': 'categorical',
        'sex': 'categorical',
        'age': 'numeric',
        'siblings_spouse': 'numeric',
        'parents_children': 'numeric',
        'ticket': 'categorical',
        'fare': 'numeric',
        'cabin': 'categorical',
        'embarked': 'categorical',
        'joined_date': 'date',
    }
    schema_report = schema_validation_report(after_df, expected)

    # Outlier summary
    outlier_df = outlier_summary(after_df)

    # Data quality score
    dq_score = calculate_dq_score(after_df, audit_df)

    # HTML report
    html_path = output_dir / 'data_quality_report.html'
    generate_html_report(html_path, before_df, after_df, col_quality, audit_df,
                        dq_score, schema_report, outlier_df, figures_dir, dataset_meta)

    # Markdown audit log
    audit_md, audit_csv = write_audit_log(audit_df, output_dir / 'cleaning_audit_report.md',
                                          output_dir / 'cleaning_audit_log.csv')

    logger.info(f"Full report generated in {output_dir}")
    return {
        'html_report': str(html_path),
        'audit_md': str(audit_md),
        'audit_csv': str(audit_csv),
        'dq_score': dq_score,
        'figures': [str(f) for f in figures_dir.glob('*.png')],
    }
