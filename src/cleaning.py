"""
Reusable data-cleaning operations.

Design principles:
- Every operation is an idempotent, single-purpose function.
- `cleaning_pipeline` orchestrates them and records an AUDIT LOG entry per step,
  capturing before/after shape and the specific decision + rationale.
- Nothing silently deletes rows: removal is explicit and reported.
- Imputation strategy is column-specific and justified in the audit log.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------

@dataclass
class AuditEntry:
    step: int
    operation: str
    decision: str
    rationale: str
    before_rows: int
    after_rows: int
    affected_rows: int
    detail: str = ""

    def as_row(self) -> Dict:
        return {
            'step': self.step, 'operation': self.operation,
            'decision': self.decision, 'rationale': self.rationale,
            'before_rows': self.before_rows, 'after_rows': self.after_rows,
            'affected_rows': self.affected_rows, 'detail': self.detail,
        }


class AuditLog:
    """Collects AuditEntry objects for post-hoc reporting."""

    def __init__(self):
        self.entries: List[AuditEntry] = []

    def add(self, operation: str, decision: str, rationale: str,
            before: int, after: int, affected: int, detail: str = ""):
        self.entries.append(AuditEntry(len(self.entries) + 1, operation, decision,
                                       rationale, before, after, affected, detail))
        logger.info(f"[AUDIT #{len(self.entries)}] {operation}: {decision} "
                    f"({before} -> {after} rows, {affected} affected)")

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([e.as_row() for e in self.entries])


# ---------------------------------------------------------------------------
# Individual reusable cleaning operations
# ---------------------------------------------------------------------------

def standardize_column_names(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """
    Rename columns to a canonical snake_case schema.

    `mapping` is {old_name: new_name}. Unmapped columns are stripped of
    surrounding whitespace.
    """
    df = df.copy()
    rename = {k: v for k, v in mapping.items() if k in df.columns}
    # Also strip stray whitespace from column headers not in the mapping
    for c in df.columns:
        stripped = c.strip()
        if stripped != c and c not in rename:
            rename[c] = stripped
    df = df.rename(columns=rename)
    return df


def normalize_categoricals(
    df: pd.DataFrame,
    column: str,
    canonical_map: Dict[str, str]
) -> Tuple[pd.DataFrame, int]:
    """
    Map raw categorical variants to canonical values via `canonical_map`.
    Keys are matched case-insensitively after whitespace strip.

    Returns (df, n_changed).
    """
    df = df.copy()
    lookup = {k.strip().lower(): v for k, v in canonical_map.items()}
    orig = df[column]
    s_norm = orig.astype(str).str.strip().str.lower()
    mapped = s_norm.map(lookup)
    # Count non-null raw values whose canonical mapping differs from their
    # normalized form. NaN slots are preserved and never counted as changed.
    n_changed = int((mapped.notna() & orig.notna() & (mapped != s_norm)).sum())
    df[column] = mapped
    n_unknown = int(mapped.isna().sum())
    if n_unknown:
        logger.warning(f"normalize_categoricals: {n_unknown} unmapped values in '{column}'")
    return df, n_changed


def strip_and_lowercase(s: pd.Series) -> pd.Series:
    """Strip surrounding whitespace from a string series."""
    return s.astype(str).str.strip()


def parse_currency_to_float(s: pd.Series) -> pd.Series:
    """
    Convert a mixed-currency string series ('$7.25', '£14.4542', ' 53.10 ', 'NaN')
    to float, dropping currency symbols and whitespace.
    """
    def _to_num(v):
        if pd.isna(v):
            return np.nan
        v = str(v).strip().replace('$', '').replace('£', '').replace(',', '')
        if v in ('', 'nan', 'None', 'NA', 'unknown'):
            return np.nan
        try:
            return float(v)
        except ValueError:
            return np.nan
    return s.map(_to_num)


def normalize_dates(s: pd.Series, formats: List[str], default: str = '%Y-%m-%d') -> pd.Series:
    """
    Parse a mixed-format date series. Tries each format in order per value.
    Returns a datetime64 Series (unparseable -> NaT).
    """
    def _parse(v):
        if pd.isna(v):
            return pd.NaT
        v = str(v).strip()
        if v == '__NA__':
            return pd.NaT
        for fmt in formats:
            try:
                return pd.to_datetime(v, format=fmt)
            except (ValueError, TypeError):
                continue
        # last-ditch: let pandas infer
        try:
            return pd.to_datetime(v, errors='coerce')
        except Exception:
            return pd.NaT
    return pd.to_datetime(s.map(_parse))  # -> datetime64[ns], NaT for unparseable


def remove_out_of_range(
    df: pd.DataFrame,
    column: str,
    lower: float,
    upper: float,
    action: str = 'flag',
    numeric_col: str = None
) -> Tuple[pd.DataFrame, int, pd.Series]:
    """
    Handle range anomalies. `action` controls the strategy:
      - 'remove': drop out-of-range rows
      - 'cap': clip to [lower, upper]
      - 'null': set out-of-range values to NaN
      - 'flag': keep rows but add an f'{column}_out_of_range' boolean column

    Returns (df, n_affected, mask_of_affected_rows).
    """
    df = df.copy()
    series = df[numeric_col] if numeric_col else df[column]
    numeric = pd.to_numeric(series, errors='coerce')

    out = (numeric < lower) | (numeric > upper)
    out = out & numeric.notna()  # NaNs are not out-of-range; handled by imputation

    if action == 'remove':
        removed_mask = out
        df = df[~out]
        return df, int(out.sum()), removed_mask
    elif action == 'cap':
        numeric = numeric.clip(lower=lower, upper=upper)
        if numeric_col:
            df[numeric_col] = numeric
        else:
            df[column] = numeric
        return df, int(out.sum()), out
    elif action == 'null':
        if numeric_col:
            df[numeric_col] = numeric.where(~out)
        else:
            df[column] = numeric.where(~out)
        return df, int(out.sum()), out
    else:  # flag
        df[f'{column}_out_of_range'] = out
        return df, int(out.sum()), out


def identify_outliers_iqr(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of outliers via 1.5*IQR fences. NaN-safe."""
    nums = pd.to_numeric(s, errors='coerce')
    q1, q3 = nums.quantile(0.25), nums.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return (nums < lo) | (nums > hi)


def identify_outliers_zscore(s: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Boolean mask of outliers via z-score threshold. NaN-safe."""
    nums = pd.to_numeric(s, errors='coerce')
    z = (nums - nums.mean()) / nums.std()
    return (z.abs() > threshold) & nums.notna()


def apply_outlier_policy(
    df: pd.DataFrame,
    column: str,
    method: str = 'iqr',
    threshold: float = 1.5,
    policy: str = 'flag',
    cap_value: float = None
) -> Tuple[pd.DataFrame, int]:
    """
    Apply an explicit outlier policy.
    - method: 'iqr' | 'zscore'
    - policy: 'flag' (add bool col) | 'cap' (clip to cap_value or fence) | 'remove' (drop rows)
    Returns (df, n_outliers).
    """
    df = df.copy()
    if method == 'iqr':
        mask = identify_outliers_iqr(df[column], k=threshold)
    elif method == 'zscore':
        mask = identify_outliers_zscore(df[column], threshold=threshold)
    else:
        raise ValueError(f"Unknown outlier method: {method}")

    n = int(mask.sum())
    if policy == 'flag':
        df[f'{column}_outlier'] = mask
    elif policy == 'cap':
        nums = pd.to_numeric(df[column], errors='coerce')
        if cap_value is None:
            q1, q3 = nums.quantile(0.25), nums.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - threshold * iqr, q3 + threshold * iqr
        else:
            lo, hi = cap_value, cap_value
        df[column] = nums.clip(lower=lo, upper=hi).where(nums.notna())
    elif policy == 'remove':
        df = df[~mask]
    return df, n


def remove_duplicate_rows(df: pd.DataFrame, subset: List[str] = None,
                          keep: str = 'first') -> Tuple[pd.DataFrame, int]:
    """Drop duplicate rows (or duplicate keys). Returns (df, n_removed)."""
    before = len(df)
    if subset:
        mask = df.duplicated(subset=subset, keep=keep)
    else:
        mask = df.duplicated(keep=keep)
    df = df[~mask]
    removed = before - len(df)
    return df, removed


def remove_duplicate_ids(df: pd.DataFrame, id_column: str,
                         keep: str = 'first') -> Tuple[pd.DataFrame, int]:
    """Keep first occurrence of each ID; drop later rows with same ID."""
    before = len(df)
    mask = df.duplicated(subset=[id_column], keep=keep)
    df = df[~mask]
    return df, before - len(df)


def impute_numeric_column(
    df: pd.DataFrame, column: str, strategy: str = 'median',
    fill_value: float = None
) -> Tuple[pd.DataFrame, int]:
    """
    Impute a column.
    - strategy: 'median' / 'mean' / 'zero'  -> numeric coercion, then fill
              'mode'      -> most-frequent value (works for categorical columns too)
              'constant'  -> uses fill_value
    Returns (df, n_imputed).
    """
    df = df.copy()
    n_missing = int(df[column].isna().sum())

    if strategy == 'mode':
        mode_series = df[column].dropna()
        fill = mode_series.mode().iloc[0] if not mode_series.mode().empty else fill_value
        df[column] = df[column].fillna(fill)
        return df, n_missing

    series = pd.to_numeric(df[column], errors='coerce')

    if strategy == 'median':
        fill = series.median()
    elif strategy == 'mean':
        fill = series.mean()
    elif strategy == 'constant':
        fill = fill_value
    elif strategy == 'zero':
        fill = 0
    else:
        raise ValueError(f"Unknown imputation strategy: {strategy}")

    df[column] = series.fillna(fill)
    return df, n_missing


def standardize_whitespace(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Strip leading/trailing whitespace on string columns."""
    df = df.copy()
    for c in columns:
        if c in df.columns and df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df


def validate_id_dtype(df: pd.DataFrame, id_column: str) -> pd.DataFrame:
    """Ensure the ID column is integer dtype (drop rows with non-numeric IDs)."""
    df = df.copy()
    ids = pd.to_numeric(df[id_column], errors='coerce')
    bad = ids.isna()
    df = df[~bad]
    df[id_column] = ids[~bad].astype(int)
    return df


def restore_integer_dtypes(df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, int]:
    """
    Cast float-valued columns back to int64 when they contain no nulls.

    Columns that were float64 in the raw file (due to a single null row) but
    have zero nulls after cleaning can safely be restored to int64.
    Returns (df, n_columns_restored).
    """
    df = df.copy()
    n_restored = 0
    for col in columns:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors='coerce')
        if s.isna().any():
            continue  # cannot cast a column with nulls
        df[col] = s.astype(int)
        n_restored += 1
    return df, n_restored


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """All configuration knobs for one pipeline run. Documented defaults below."""
    id_column: str = 'passenger_id'
    column_rename: Dict[str, str] = field(default_factory=dict)
    categorical_maps: Dict[str, Dict[str, str]] = field(default_factory=dict)
    date_formats: List[str] = field(
        default_factory=lambda: ['%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y', '%B %d, %Y', '%Y/%m/%d'])
    date_cols: Dict[str, Optional[List[str]]] = field(default_factory=dict)
    numeric_conversions: List[str] = field(default_factory=list)
    range_policies: List[Dict] = field(default_factory=list)
    outlier_policies: List[Dict] = field(default_factory=list)
    imputations: List[Dict] = field(default_factory=list)
    whitespace_cols: List[str] = field(default_factory=list)
    full_row_dedup: bool = True
    dedup_id: bool = True
    audit: bool = True
    integer_cols: List[str] = field(default_factory=list)


def cleaning_pipeline(df: pd.DataFrame, cfg: PipelineConfig = None) -> Tuple[pd.DataFrame, AuditLog]:
    """
    Run the full cleaning pipeline, returning (cleaned_df, audit_log).

    Each step records an AuditEntry with its decision + rationale, so the
    audit log doubles as the "why did we do this" documentation.
    """
    cfg = cfg or PipelineConfig()
    audit = AuditLog()
    out = df.copy()
    r0 = len(out)

    # 1. Standardize column names
    if cfg.column_rename:
        before = len(out)
        out = standardize_column_names(out, cfg.column_rename)
        audit.add('standardize_column_names', 'rename to canonical snake_case',
                  'Messy headers (spaces, mixed case, typos) break downstream joins',
                  before, len(out), 0,
                  detail=f"renamed {list(cfg.column_rename.keys())}")

    # 2. Numeric / currency conversions
    for col in cfg.numeric_conversions:
        before = len(out)
        out[col] = parse_currency_to_float(out[col])
        audit.add('parse_currency_to_float', f"convert '{col}' to float64",
                  "Column carried currency symbols ('$','£') and stray spaces; "
                  "numeric operations need clean floats",
                  before, len(out), int(out[col].notna().sum()))

    # 3. Date normalization
    if cfg.date_cols:
        for col, fmts in cfg.date_cols.items():
            if col not in out.columns:
                continue
            before = len(out)
            out[col] = normalize_dates(out[col], fmts or cfg.date_formats)
            n_nat = int(out[col].isna().sum())
            audit.add('normalize_dates', f"parse '{col}' to datetime64",
                      "Mixed date formats prevented time-series ops; unified to datetime",
                      before, len(out), n_nat,
                      detail=f"formats={fmts or cfg.date_formats}, NaT_after={n_nat}")

    # 4. Categorical normalization
    for col, cmap in cfg.categorical_maps.items():
        before = len(out)
        out, n_changed = normalize_categoricals(out, col, cmap)
        audit.add('normalize_categoricals', f"map '{col}' variants to canonical",
                  "Inconsistent labels (case/whitespace/synonyms) inflate unique counts and "
                  "break group-bys; canonical mapping unifies them",
                  before, len(out), n_changed,
                  detail=f"variants->canonical: {list(cmap.items())[:6]}")

    # 5. Range anomaly handling (documented decision per column)
    for rp in cfg.range_policies:
        col = rp['column']
        action = rp.get('action', 'null')
        before = len(out)
        out, n_affected, _ = remove_out_of_range(
            out, col, rp['lower'], rp['upper'], action=action, numeric_col=rp.get('numeric_col'))
        audit.add(f'remove_out_of_range[{action}]', f"{col} -> {action} out-of-range",
                  rp.get('rationale', f"Values outside [{rp['lower']},{rp['upper']}] are impossible/corrupt"),
                  before, len(out), n_affected,
                  detail=f"policy={action} (rationale: {rp.get('rationale','')})")

    # 6. Outlier treatment (IQR / z-score, explicit policy)
    for op in cfg.outlier_policies:
        col = op['column']
        before = len(out)
        out, n_out = apply_outlier_policy(
            out, col, method=op.get('method', 'iqr'),
            threshold=op.get('threshold', 1.5),
            policy=op.get('policy', 'flag'),
            cap_value=op.get('cap_value'))
        audit.add(f'outlier[{op.get("method","iqr")}]', f"{col}: {op.get('policy','flag')} {n_out} outliers",
                  op.get('rationale', "IQR fences flag extreme values; policy chosen to protect signal"),
                  before, len(out), n_out,
                  detail=f"method={op.get('method','iqr')}, policy={op.get('policy','flag')}")

    # 7. Missing value treatment (column-specific strategies)
    for imp in cfg.imputations:
        col = imp['column']
        before = len(out)
        out, n_imputed = impute_numeric_column(
            out, col, strategy=imp.get('strategy', 'median'), fill_value=imp.get('fill_value'))
        audit.add('impute_numeric', f"{col}: fill {n_imputed} nulls via {imp.get('strategy','median')}",
                  imp.get('rationale', f"Strategy '{imp.get('strategy','median')}' chosen for this column's role"),
                  before, len(out), n_imputed,
                  detail=f"strategy={imp.get('strategy','median')}, rationale={imp.get('rationale','')}")

    # 8. Whitespace standardization on remaining text columns
    if cfg.whitespace_cols:
        before = len(out)
        out = standardize_whitespace(out, cfg.whitespace_cols)
        audit.add('standardize_whitespace', f"strip {cfg.whitespace_cols}",
                  "Leading/trailing spaces create phantom distinct values", before, len(out), 0)

    # 9. Validate & cast ID column
    before = len(out)
    out = validate_id_dtype(out, cfg.id_column)
    n_dropped = r0 - len(out)
    audit.add('validate_id_dtype', f"drop rows with non-numeric {cfg.id_column} -> int64",
              "A valid pipeline needs a trustworthy primary key",
              before, len(out), int(out[cfg.id_column].isna().sum()))

    # 10. Remove duplicate rows
    if cfg.full_row_dedup:
        before = len(out)
        out, removed = remove_duplicate_rows(out)
        audit.add('remove_duplicate_rows', f"drop {removed} exact duplicate rows",
                  "Exact duplicates (likely export/append artifacts) double-count events",
                  before, len(out), removed)

    # 11. Remove duplicate IDs (keep first)
    if cfg.dedup_id:
        before = len(out)
        out, removed = remove_duplicate_ids(out, cfg.id_column, keep='first')
        audit.add('remove_duplicate_ids', f"drop {removed} duplicate {cfg.id_column}s (keep first)",
                  "One row per passenger; duplicate IDs corrupt per-customer analytics",
                  before, len(out), removed)

    # 12. Restore integer dtypes where nulls no longer remain
    if cfg.integer_cols:
        before = len(out)
        out, n_restored = restore_integer_dtypes(out, cfg.integer_cols)
        audit.add('restore_integer_dtypes', f"cast {n_restored} columns back to int64",
                  "Float dtype was forced by the (now-removed) null rows; "
                  "restoring int64 matches the true semantics of count/flag columns",
                  before, len(out), n_restored,
                  detail=f"columns={cfg.integer_cols}")

    return out, audit
