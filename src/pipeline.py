import json
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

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
def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).strip().lower()).strip()

def _find_col(df, candidates):
    normalized = {_norm(c): c for c in df.columns}
    for candidate in candidates:
        if _norm(candidate) in normalized:
            return normalized[_norm(candidate)]
    return None

def prepare_dataset(df, label_column=None):
    if df is None or len(df) == 0:
        raise ValueError("The uploaded dataset is empty.")
    data = df.copy()
    data.columns = [str(c).strip() for c in data.columns]
    notes = []
    if label_column is None:
        label_column = _find_col(data, ["Label", "label", "class", "target", "attack"])
    elif label_column not in data.columns:
        raise ValueError("Selected label column does not exist.")
    # Identify common fields and create a normalized feature frame.
    mapped = {}
    for key, aliases in ALIASES.items():
        col = _find_col(data, aliases)
        if col is not None:
            mapped[key] = col
    feature = pd.DataFrame(index=data.index)
    for key in ["source ip", "destination ip"]:
        if key in mapped:
            feature[key.replace(" ", "_")] = data[mapped[key]].astype(str).fillna("unknown")
    if "protocol" in mapped:
        feature["protocol"] = data[mapped["protocol"]].astype(str).fillna("unknown")
    for key in ["source port", "destination port", "duration", "packets", "bytes"]:
        if key in mapped:
            feature[key.replace(" ", "_")] = pd.to_numeric(data[mapped[key]], errors="coerce")
    # Include other numeric columns as useful dataset-specific features, excluding labels and obvious identifiers.
    excluded = set(mapped.values()) | ({label_column} if label_column else set())
    for col in data.columns:
        if col in excluded:
            continue
        numeric = pd.to_numeric(data[col], errors="coerce")
        if numeric.notna().mean() > 0.8 and numeric.nunique(dropna=True) > 1:
            safe_name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(col)).strip("_")[:55]
            if safe_name and safe_name not in feature.columns:
                feature[safe_name] = numeric
    if "duration" in mapped and "packets" in mapped:
        duration = pd.to_numeric(data[mapped["duration"]], errors="coerce").replace(0, np.nan)
        packets = pd.to_numeric(data[mapped["packets"]], errors="coerce")
        feature["derived_packet_rate"] = packets / duration
    if "duration" in mapped and "bytes" in mapped:
        duration = pd.to_numeric(data[mapped["duration"]], errors="coerce").replace(0, np.nan)
        byte_count = pd.to_numeric(data[mapped["bytes"]], errors="coerce")
        feature["derived_byte_rate"] = byte_count / duration
    if feature.empty:
        raise ValueError("No usable feature columns found. Include numeric traffic features such as ports, duration, packets or bytes.")
    # Remove completely empty and constant columns.
    feature = feature.replace([np.inf, -np.inf], np.nan)
    feature = feature.dropna(axis=1, how="all")
    feature = feature.loc[:, feature.nunique(dropna=True) > 1]
    if feature.empty:
        raise ValueError("No varying usable features remain after cleaning.")
    # Cap extreme numeric values to robust quantiles to reduce corrupt-value impact.
    for col in feature.select_dtypes(include=np.number):
        feature[col] = feature[col].clip(feature[col].quantile(.001), feature[col].quantile(.999))
    labels = None
    if label_column:
        labels = data[label_column].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
        labels = labels.apply(lambda value: "BENIGN" if isinstance(value, str) and value.strip().upper() in {"BENIGN", "NORMAL"} else value)
        valid = labels.notna()
        feature = feature.loc[valid]
        labels = labels.loc[valid]
        notes.append(f"Using '{label_column}' as the supervised target.")
        if labels.nunique() < 2:
            labels = None
            notes.append("Only one label class found; supervised training is unavailable.")
    else:
        notes.append("No label column detected/selected; only unsupervised anomaly screening will run.")
    notes.append(f"Retained {len(feature.columns)} feature columns and {len(feature):,} records.")
    notes.append("Source/destination fields are retained separately when present; verify original dataset directionality before claiming packet-level unidirectional capture.")
    if labels is not None:
        feature["__target__"] = labels
    return feature.reset_index(drop=True), [c for c in feature.columns if c != "__target__"], notes

def _make_preprocessor(X):
    cats = list(X.select_dtypes(include=["object", "category"]).columns)
    nums = [c for c in X.columns if c not in cats]
    transformers = []
    if nums:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), nums))
    if cats:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cats))
    return ColumnTransformer(transformers)

def train_models(prepared, feature_names):
    X = prepared[feature_names].copy()
    y = prepared["__target__"] if "__target__" in prepared else None
    # Anomaly model is fit on all available records for screening.
    prep_all = _make_preprocessor(X)
    X_all = prep_all.fit_transform(X)
    anomaly = IsolationForest(n_estimators=150, contamination="auto", random_state=42)
    anomaly.fit(X_all)
    bundle = {"preprocessor": prep_all, "anomaly_preprocessor": prep_all,
              "anomaly_model": anomaly, "classifier": None, "feature_importance": []}
    if y is None or y.nunique() < 2:
        return bundle, {"status": "unlabeled"}
    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None
    test_size = max(.2, min(.35, (y.nunique() / len(y)) if len(y) else .2))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)
    pre = _make_preprocessor(X_train)
    Xt = pre.fit_transform(X_train)
    Xv = pre.transform(X_test)
    # Random Forest is the primary model; Decision Tree is retained as a transparent baseline.
    rf = RandomForestClassifier(n_estimators=160, class_weight="balanced", random_state=42, n_jobs=-1, min_samples_leaf=2)
    rf.fit(Xt, y_train)
    pred = rf.predict(Xv)
    p,r,f,_ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    classes = sorted(y.unique().tolist())
    names = []
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = [f"feature_{i}" for i in range(len(rf.feature_importances_))]
    importances = sorted(zip(names, rf.feature_importances_), key=lambda x: x[1], reverse=True)[:15]
    # Fit baseline for comparison.
    dt = DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42)
    dt.fit(Xt, y_train)
    dt_pred = dt.predict(Xv)
    dt_acc = accuracy_score(y_test, dt_pred)
    bundle.update({
        "preprocessor": pre, "classifier_preprocessor": pre,
        "classifier": rf, "decision_tree": dt,
        "feature_importance": importances,
        "test_X": X_test, "test_y": y_test, "test_pred": pred,
        "classes": classes
    })
    metrics = {
        "status": "trained", "accuracy": accuracy_score(y_test, pred),
        "precision": p, "recall": r, "f1": f,
        "report": report, "confusion_matrix": confusion_matrix(y_test, pred, labels=classes).tolist(),
        "class_names": classes, "decision_tree_accuracy": dt_acc,
        "test_size": len(y_test), "train_size": len(y_train)
    }
    return bundle, metrics

def predict_flows(prepared, feature_names, bundle):
    X = prepared[feature_names].copy()
    anomaly_transformed = bundle["anomaly_preprocessor"].transform(X)
    anomaly_pred = bundle["anomaly_model"].predict(anomaly_transformed)
    classifier_preprocessor = bundle.get("classifier_preprocessor", bundle["preprocessor"])
    transformed = classifier_preprocessor.transform(X)
    result = prepared.copy().drop(columns=["__target__"], errors="ignore")
    result["Anomaly"] = np.where(anomaly_pred == -1, "Unusual", "Normal-like")
    clf = bundle.get("classifier")
    if clf is not None:
        pred = clf.predict(transformed)
        if hasattr(clf, "predict_proba"):
            scores = clf.predict_proba(transformed).max(axis=1)
        else:
            scores = np.full(len(pred), np.nan)
        result["Prediction"] = pred
        result["Model Score"] = scores
    else:
        result["Prediction"] = np.where(result["Anomaly"] == "Unusual", "UNLABELED_ANOMALY", "UNLABELED_NORMAL")
        result["Model Score"] = np.nan
    result["Evidence"] = result.apply(lambda row: _evidence(row, X, bundle), axis=1)
    return result

def _evidence(row, X, bundle):
    bits = []
    # Provide simple, inspectable row-level context against feature medians.
    for col in X.select_dtypes(include=np.number).columns:
        val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        med = pd.to_numeric(X[col], errors="coerce").median()
        q1, q3 = X[col].quantile(.25), X[col].quantile(.75)
        spread = q3 - q1
        if pd.notna(val) and pd.notna(med) and spread > 0 and abs(val-med) > 2.5*spread:
            bits.append(f"{col} is far from the dataset median ({val:.3g} vs {med:.3g}).")
        if len(bits) >= 3:
            break
    if row.get("Anomaly") == "Unusual":
        bits.insert(0, "Isolation Forest flagged this flow as unusual relative to the analyzed feature distribution.")
    if row.get("Prediction") not in ["BENIGN", "UNLABELED_NORMAL"]:
        bits.append(f"Classifier category: {row.get('Prediction')}.")
    return " ".join(bits) if bits else "No single extreme numeric indicator was identified; review the flow features and dataset context."
def evaluate_model(model, X_test, y_test):
    """Evaluate trained threat-detection model on test data."""
    predictions = model.predict(X_test)
    accuracy = float((predictions == y_test).mean())
    return {"accuracy": accuracy}
def json_bytes(payload) -> bytes:
    """Serialize an analysis report dictionary/object into UTF-8 JSON bytes."""
    return json.dumps(payload, indent=2, default=str).encode("utf-8")