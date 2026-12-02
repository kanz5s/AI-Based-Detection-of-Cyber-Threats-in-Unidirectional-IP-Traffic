from datetime import datetime, timezone

def build_report(source, results, metrics):
    counts = results["Prediction"].value_counts().to_dict()
    anomalies = results["Anomaly"].value_counts().to_dict()
    return {
        "project": "Tracker — AI-Based Detection of Cyber Threats in Unidirectional IP Traffic",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "records_analyzed": int(len(results)),
        "prediction_counts": {str(k): int(v) for k,v in counts.items()},
        "anomaly_counts": {str(k): int(v) for k,v in anomalies.items()},
        "model_metrics": metrics,
        "limitations": [
            "Predictions are screening aids, not proof of malicious activity.",
            "Metrics depend on the dataset and held-out split.",
            "Verify source dataset directionality before describing it as strictly unidirectional."
        ]
    }
