import numpy as np
import pandas as pd

def make_demo_data(n=1200, seed=17):
    """Create explicitly synthetic educational flow records; not real network traffic."""
    rng = np.random.default_rng(seed)
    benign_n = int(n * 0.78)
    suspicious_n = n - benign_n
    duration_b = rng.gamma(2.0, 1.5, benign_n) + 0.05
    packets_b = rng.poisson(18, benign_n) + 1
    bytes_b = packets_b * rng.normal(620, 130, benign_n).clip(80, 1400)
    duration_s = rng.gamma(1.2, 0.25, suspicious_n) + 0.01
    packets_s = rng.poisson(95, suspicious_n) + 15
    bytes_s = packets_s * rng.normal(180, 70, suspicious_n).clip(40, 500)
    duration = np.concatenate([duration_b, duration_s])
    packets = np.concatenate([packets_b, packets_s])
    byte_count = np.concatenate([bytes_b, bytes_s]).astype(int)
    labels = np.array(["BENIGN"] * benign_n + ["SUSPICIOUS"] * suspicious_n)
    protocols = np.concatenate([
        rng.choice(["TCP", "UDP"], benign_n, p=[.78,.22]),
        rng.choice(["TCP", "UDP"], suspicious_n, p=[.35,.65])
    ])
    dst_ports = np.concatenate([
        rng.choice([53,80,443,22,8080], benign_n),
        rng.choice([23,445,3389,8080,9999], suspicious_n)
    ])
    src_ports = rng.integers(1024, 65535, n)
    order = rng.permutation(n)
    src_octet = rng.integers(2, 250, n)
    dst_octet = rng.integers(2, 250, n)
    df = pd.DataFrame({
        "Source IP": [f"10.0.{int(i%10)}.{int(i)}" for i in src_octet],
        "Destination IP": [f"192.168.{int(i%10)}.{int(i)}" for i in dst_octet],
        "Source Port": src_ports,
        "Destination Port": dst_ports,
        "Protocol": protocols,
        "Flow Duration": duration,
        "Total Fwd Packets": packets,
        "Total Length of Fwd Packets": byte_count,
        "Label": labels
    })
    return df.iloc[order].reset_index(drop=True)
