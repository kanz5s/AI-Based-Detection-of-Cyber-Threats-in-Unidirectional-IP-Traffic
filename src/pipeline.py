import ipaddress
import json
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ALIASES = {
    "source ip": ["src ip", "source ip", "src_ip", "source address", "src address"],
    "destination ip": ["dst ip", "destination ip", "dst_ip", "destination address", "dst address"],
    "source port": ["src port", "source port", "src_port"],
    "destination port": ["dst port", "destination port", "dst_port"],
    "protocol": ["protocol", "proto"],
    "duration": ["flow duration", "duration", "flow_duration"],
    "packets": ["total fwd packets", "tot fwd pkts", "total packets", "packet count", "packets"],
    "bytes": ["total length of fwd packets", "totlen fwd pkts", "total bytes", "byte count", "bytes"],
}

_IDENTIFIER_COLS = {"source_ip", "destination_ip"}
_LARGE_DATASET_THRESHOLD = 50_000
_MAX_ANOMALY_FIT_ROWS = 100_000
_MAX_DT_FIT_ROWS = 100_000
_PREDICT_CHUNK_SIZE = 50_000
_QUANTILE_EXACT_LIMIT = 200_000
_QUANTILE_SAMPLE_SIZE = 100_000
_HIGH_CARDINALITY_THRESHOLD = 64
_MAX_CAT_CARDINALITY = 32
_F32_SAFE_MAX = 3.0e38
_DEFAULT_EVIDENCE = (
    "No single extreme numeric indicator was identified; "
    "review the flow features and dataset context."
)


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).strip().lower()).strip()


def _find_col(df, candidates):
    normalized = {_norm(c): c for c in df.columns}
    for candidate in candidates:
        key = _norm(candidate)
        if key in normalized:
            return normalized[key]
    return None


def _is_numeric_col(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _to_float_array(series, min_valid_ratio=0.0):
    """Convert a Series to a clean float64 numpy array with non-finite values as NaN.

    For non-numeric columns, probes a sample first so pure-text columns (e.g., IPs or
    timestamps) are rejected quickly without parsing millions of rows.
    """
    if pd.api.types.is_bool_dtype(series):
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
    elif pd.api.types.is_numeric_dtype(series):
        arr = series.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    else:
        non_null = series.dropna()
        if non_null.empty:
            return None
        sample = pd.to_numeric(non_null.iloc[:1000], errors="coerce")
        if sample.notna().mean() < 0.5:
            return None
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)

    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return None
    if min_valid_ratio > 0.0 and finite_mask.mean() <= min_valid_ratio:
        return None
    if not finite_mask.all():
        arr = np.where(finite_mask, arr, np.nan)
    return arr


def _has_numeric_variation(arr):
    """O(N) variation check avoiding full hash-table construction."""
    finite = arr[np.isfinite(arr)]
    return finite.size > 0 and finite.min() != finite.max()


def _has_string_variation(series):
    """O(N) string variation check avoiding full hash-table construction."""
    if len(series) <= 1:
        return False
    first = series.iloc[0]
    return bool((series != first).any())


def _sample_finite_for_quantiles(arr):
    finite = arr[np.isfinite(arr)]
    if finite.size > _QUANTILE_EXACT_LIMIT:
        step = max(1, finite.size // _QUANTILE_SAMPLE_SIZE)
        return finite[::step]
    return finite


def _clip_and_cast_float32(arr):
    """Clip numeric array to [0.1%, 99.9%] quantiles and downcast to float32."""
    sample = _sample_finite_for_quantiles(arr)
    if sample.size == 0:
        return None
    lo, hi = np.nanquantile(sample, [0.001, 0.999])
    lo = float(np.clip(lo, -_F32_SAFE_MAX, _F32_SAFE_MAX))
    hi = float(np.clip(hi, -_F32_SAFE_MAX, _F32_SAFE_MAX))
    clipped = np.clip(arr, lo, hi)
    return clipped.astype(np.float32, copy=False)


def _ip_is_private_flags(series):
    """Map unique IP strings to private-address flags (1.0/0.0/NaN) in O(unique IPs)."""
    unique_ips = series.unique()
    if len(unique_ips) == 0:
        return None
    mapping = {}
    for val in unique_ips:
        if not val or val == "unknown":
            mapping[val] = np.nan
            continue
        try:
            mapping[val] = 1.0 if ipaddress.ip_address(val).is_private else 0.0
        except ValueError:
            mapping[val] = np.nan
    arr = series.map(mapping).to_numpy(dtype=np.float32, na_value=np.nan)
    return arr if _has_numeric_variation(arr) else None


def prepare_dataset(df, label_column=None):
    if df is None or len(df) == 0:
        raise ValueError("The uploaded dataset is empty.")

    # Shallow copy avoids duplicating large underlying buffers while normalizing column headers.
    data = df.copy(deep=False)
    data.columns = [str(c).strip() for c in data.columns]
    notes = []

    if label_column is None:
        label_column = _find_col(data, ["Label", "label", "class", "target", "attack"])
    elif label_column not in data.columns:
        raise ValueError("Selected label column does not exist.")

    mapped = {}
    for key, aliases in ALIASES.items():
        col = _find_col(data, aliases)
        if col is not None:
            mapped[key] = col

    feature_cols = {}
    string_cols = set()

    for key in ["source ip", "destination ip"]:
        if key in mapped:
            name = key.replace(" ", "_")
            s = data[mapped[key]].fillna("unknown").astype(str)
            feature_cols[name] = s
            string_cols.add(name)
            priv = _ip_is_private_flags(s)
            if priv is not None:
                prefix = "src" if key == "source ip" else "dst"
                feature_cols[f"{prefix}_is_private"] = priv

    if "protocol" in mapped:
        feature_cols["protocol"] = data[mapped["protocol"]].fillna("unknown").astype(str)
        string_cols.add("protocol")

    raw_numeric = {}
    for key in ["source port", "destination port", "duration", "packets", "bytes"]:
        if key in mapped:
            arr = _to_float_array(data[mapped[key]])
            if arr is not None:
                name = key.replace(" ", "_")
                raw_numeric[name] = arr

    excluded = set(mapped.values()) | ({label_column} if label_column else set())
    for col in data.columns:
        if col in excluded:
            continue
        arr = _to_float_array(data[col], min_valid_ratio=0.8)
        if arr is not None and _has_numeric_variation(arr):
            safe_name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(col)).strip("_")[:55]
            if safe_name and safe_name not in feature_cols and safe_name not in raw_numeric:
                raw_numeric[safe_name] = arr

    if "duration" in raw_numeric and "packets" in raw_numeric:
        dur = raw_numeric["duration"]
        valid_dur = np.isfinite(dur) & (dur != 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            pkt_rate = np.where(valid_dur, raw_numeric["packets"] / dur, np.nan)
        pkt_rate = np.where(np.isfinite(pkt_rate), pkt_rate, np.nan)
        if np.isfinite(pkt_rate).any():
            raw_numeric["derived_packet_rate"] = pkt_rate

    if "duration" in raw_numeric and "bytes" in raw_numeric:
        dur = raw_numeric["duration"]
        valid_dur = np.isfinite(dur) & (dur != 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            byte_rate = np.where(valid_dur, raw_numeric["bytes"] / dur, np.nan)
        byte_rate = np.where(np.isfinite(byte_rate), byte_rate, np.nan)
        if np.isfinite(byte_rate).any():
            raw_numeric["derived_byte_rate"] = byte_rate

    # Filter constant columns and clip numeric features in float32.
    cleaned_cols = {}
    for name, s in feature_cols.items():
        if name in string_cols:
            if _has_string_variation(s):
                cleaned_cols[name] = s
        else:
            if _has_numeric_variation(s):
                cleaned_cols[name] = s

    for name, arr in raw_numeric.items():
        if _has_numeric_variation(arr):
            clipped = _clip_and_cast_float32(arr)
            if clipped is not None:
                cleaned_cols[name] = clipped

    if not cleaned_cols:
        raise ValueError(
            "No varying usable features remain after cleaning. "
            "Include numeric traffic features such as ports, duration, packets or bytes."
        )

    feature = pd.DataFrame(cleaned_cols, index=data.index)

    labels = None
    if label_column:
        raw_labels = data[label_column]
        labels_str = raw_labels.astype("string").str.strip()
        invalid = labels_str.isna() | (labels_str == "") | (labels_str.str.lower() == "nan")
        labels_str = labels_str.mask(invalid)
        upper = labels_str.str.upper()
        labels_str = labels_str.where(~upper.isin(["BENIGN", "NORMAL"]), "BENIGN")
        valid_mask = labels_str.notna().to_numpy()
        if not valid_mask.all():
            feature = feature.loc[valid_mask]
            labels_str = labels_str.loc[valid_mask]
        labels = labels_str.astype(str)
        notes.append(f"Using '{label_column}' as the supervised target.")
        if labels.nunique() < 2:
            labels = None
            notes.append("Only one label class found; supervised training is unavailable.")
    else:
        notes.append("No label column detected/selected; only unsupervised anomaly screening will run.")

    notes.append(f"Retained {len(feature.columns)} feature columns and {len(feature):,} records.")
    notes.append(
        "Source/destination fields are retained separately when present; "
        "verify original dataset directionality before claiming packet-level unidirectional capture."
    )

    feature_names = list(feature.columns)
    if labels is not None:
        feature["__target__"] = labels.to_numpy()
    return feature.reset_index(drop=True), feature_names, notes


def _make_preprocessor(X):
    """Build a float32, high-cardinality-safe ColumnTransformer for tree ensembles."""
    nums = [c for c in X.columns if _is_numeric_col(X[c])]
    num_set = set(nums)
    cats = [
        c
        for c in X.columns
        if c not in num_set
        and c not in _IDENTIFIER_COLS
        and X[c].nunique(dropna=True) <= _HIGH_CARDINALITY_THRESHOLD
    ]
    if not nums and not cats:
        cats = [c for c in X.columns if c not in num_set]

    transformers = []
    if nums:
        transformers.append(("num", SimpleImputer(strategy="median"), nums))
    if cats:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=_MAX_CAT_CARDINALITY,
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ])
        transformers.append(("cat", cat_pipe, cats))
    return ColumnTransformer(transformers)


def train_models(prepared, feature_names):
    X = prepared[feature_names]
    y = prepared["__target__"] if "__target__" in prepared else None

    # Fit IsolationForest on up to 100k representative records (trees subsample 256 anyway).
    prep_all = _make_preprocessor(X)
    if len(X) > _MAX_ANOMALY_FIT_ROWS:
        rng = np.random.default_rng(42)
        fit_idx = rng.choice(len(X), size=_MAX_ANOMALY_FIT_ROWS, replace=False)
        X_anom_fit = X.iloc[fit_idx]
    else:
        X_anom_fit = X
    X_all = prep_all.fit_transform(X_anom_fit)
    anomaly = IsolationForest(
        n_estimators=150,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    anomaly.fit(X_all)

    bundle = {
        "preprocessor": prep_all,
        "anomaly_preprocessor": prep_all,
        "anomaly_model": anomaly,
        "classifier": None,
        "feature_importance": [],
    }
    if y is None or y.nunique() < 2:
        return bundle, {"status": "unlabeled"}

    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None
    test_size = max(0.2, min(0.35, (y.nunique() / len(y)) if len(y) else 0.2))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    pre = _make_preprocessor(X_train)
    Xt = pre.fit_transform(X_train)
    Xv = pre.transform(X_test)

    n_train = len(X_train)
    if n_train <= _LARGE_DATASET_THRESHOLD:
        rf_kwargs = {"n_estimators": 160, "max_depth": 24, "min_samples_leaf": 2}
    else:
        max_samples = min(n_train, max(75_000, int(0.2 * n_train)), 150_000)
        n_estimators = 120 if n_train <= 250_000 else 100
        rf_kwargs = {
            "n_estimators": n_estimators,
            "max_depth": 20,
            "max_samples": max_samples,
            "min_samples_leaf": 3,
        }

    rf = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        **rf_kwargs,
    )
    rf.fit(Xt, y_train)
    pred = rf.predict(Xv)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    classes = sorted(y.unique().tolist())

    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = [f"feature_{i}" for i in range(len(rf.feature_importances_))]
    importances = sorted(zip(names, rf.feature_importances_), key=lambda x: x[1], reverse=True)[:15]

    # Fit transparent Decision Tree baseline (stratified cap on very large training sets).
    dt = DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42)
    if n_train > _MAX_DT_FIT_ROWS:
        dt_strat = y_train if y_train.value_counts().min() >= 2 else None
        Xt_dt, _, y_dt, _ = train_test_split(
            Xt, y_train, train_size=_MAX_DT_FIT_ROWS, random_state=42, stratify=dt_strat
        )
        dt.fit(Xt_dt, y_dt)
    else:
        dt.fit(Xt, y_train)
    dt_pred = dt.predict(Xv)
    dt_acc = accuracy_score(y_test, dt_pred)

    bundle.update({
        "preprocessor": pre,
        "classifier_preprocessor": pre,
        "classifier": rf,
        "decision_tree": dt,
        "feature_importance": importances,
        "test_X": X_test,
        "test_y": y_test,
        "test_pred": pred,
        "classes": classes,
    })
    metrics = {
        "status": "trained",
        "accuracy": accuracy_score(y_test, pred),
        "precision": p,
        "recall": r,
        "f1": f,
        "report": report,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=classes).tolist(),
        "class_names": classes,
        "decision_tree_accuracy": dt_acc,
        "test_size": len(y_test),
        "train_size": n_train,
    }
    return bundle, metrics


def _build_evidence_vectorized(X, anomaly_unusual, predictions):
    """Generate per-flow evidence strings in O(N * F) vectorized chunks."""
    n_rows = len(X)
    num_cols = [c for c in X.columns if _is_numeric_col(X[c])]

    active_cols = []
    med_list = []
    spread_list = []
    for col in num_cols:
        arr = X[col].to_numpy(dtype=np.float32, copy=False)
        sample = _sample_finite_for_quantiles(arr)
        if sample.size == 0:
            continue
        q25, med, q75 = np.nanquantile(sample, [0.25, 0.5, 0.75])
        spread = float(q75 - q25)
        if np.isfinite(med) and spread > 0.0:
            active_cols.append(col)
            med_list.append(float(med))
            spread_list.append(spread)

    evidence = np.full(n_rows, _DEFAULT_EVIDENCE, dtype=object)
    is_non_benign = ~np.isin(predictions, ["BENIGN", "UNLABELED_NORMAL"])

    if not active_cols:
        flagged = np.flatnonzero(anomaly_unusual | is_non_benign)
        for i in flagged:
            bits = []
            if anomaly_unusual[i]:
                bits.append(
                    "Isolation Forest flagged this flow as unusual relative to the analyzed feature distribution."
                )
            if is_non_benign[i]:
                bits.append(f"Classifier category: {predictions[i]}.")
            evidence[i] = " ".join(bits)
        return evidence

    med_vec = np.asarray(med_list, dtype=np.float32)
    thresh_vec = np.asarray(spread_list, dtype=np.float32) * np.float32(2.5)

    for start in range(0, n_rows, _PREDICT_CHUNK_SIZE):
        end = min(start + _PREDICT_CHUNK_SIZE, n_rows)
        block = X[active_cols].iloc[start:end].to_numpy(dtype=np.float32, copy=False)
        outlier_mask = np.isfinite(block) & (np.abs(block - med_vec) > thresh_vec)
        has_outlier = outlier_mask.any(axis=1)
        chunk_anom = anomaly_unusual[start:end]
        chunk_non_benign = is_non_benign[start:end]
        need_text = np.flatnonzero(has_outlier | chunk_anom | chunk_non_benign)

        for r in need_text:
            bits = []
            if chunk_anom[r]:
                bits.append(
                    "Isolation Forest flagged this flow as unusual relative to the analyzed feature distribution."
                )
            if has_outlier[r]:
                # Pick up to 3 extreme numeric indicators for this flow.
                row_outliers = np.flatnonzero(outlier_mask[r])
                for c_idx in row_outliers[:3]:
                    val = float(block[r, c_idx])
                    bits.append(
                        f"{active_cols[c_idx]} is far from the dataset median ({val:.3g} vs {med_list[c_idx]:.3g})."
                    )
            if chunk_non_benign[r]:
                bits.append(f"Classifier category: {predictions[start + r]}.")
            if bits:
                evidence[start + r] = " ".join(bits)

    return evidence


def predict_flows(prepared, feature_names, bundle):
    X = prepared[feature_names]
    n_rows = len(X)
    anomaly_prep = bundle.get("anomaly_preprocessor", bundle["preprocessor"])
    anomaly_model = bundle["anomaly_model"]
    clf_prep = bundle.get("classifier_preprocessor", bundle["preprocessor"])
    clf = bundle.get("classifier")

    anomaly_unusual = np.empty(n_rows, dtype=bool)
    if clf is not None:
        has_proba = hasattr(clf, "predict_proba")
        scores = np.full(n_rows, np.nan, dtype=np.float32)
        if has_proba:
            classes = np.asarray(clf.classes_)
            pred_indices = np.empty(n_rows, dtype=np.int32)
        else:
            pred_values = np.empty(n_rows, dtype=object)

    for start in range(0, n_rows, _PREDICT_CHUNK_SIZE):
        end = min(start + _PREDICT_CHUNK_SIZE, n_rows)
        X_chunk = X.iloc[start:end]

        anom_t = anomaly_prep.transform(X_chunk)
        anomaly_unusual[start:end] = anomaly_model.predict(anom_t) == -1

        if clf is not None:
            clf_t = clf_prep.transform(X_chunk)
            if has_proba:
                proba = clf.predict_proba(clf_t)
                best_idx = proba.argmax(axis=1)
                pred_indices[start:end] = best_idx
                scores[start:end] = proba[np.arange(len(best_idx)), best_idx].astype(np.float32)
            else:
                pred_values[start:end] = clf.predict(clf_t)

    result = prepared.drop(columns=["__target__"], errors="ignore").copy()
    result["Anomaly"] = np.where(anomaly_unusual, "Unusual", "Normal-like")

    if clf is not None:
        predictions = classes[pred_indices] if has_proba else pred_values
        result["Prediction"] = predictions
        result["Model Score"] = scores
    else:
        predictions = np.where(anomaly_unusual, "UNLABELED_ANOMALY", "UNLABELED_NORMAL")
        result["Prediction"] = predictions
        result["Model Score"] = np.nan

    result["Evidence"] = _build_evidence_vectorized(X, anomaly_unusual, predictions)
    return result


def evaluate_model(model, X_test, y_test):
    """Evaluate trained threat-detection model on test data."""
    predictions = model.predict(X_test)
    accuracy = float((predictions == y_test).mean())
    return {"accuracy": accuracy}


def json_bytes(payload) -> bytes:
    """Serialize an analysis report dictionary/object into UTF-8 JSON bytes."""
    return json.dumps(payload, indent=2, default=str).encode("utf-8")
