from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

ATTACK_MAP = {
    "normal": "Normal",
    # DoS
    "neptune": "DoS", "smurf": "DoS", "back": "DoS", "teardrop": "DoS",
    "pod": "DoS", "land": "DoS", "apache2": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "portsweep": "Probe", "nmap": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L
    "warezclient": "R2L", "guess_passwd": "R2L", "ftp_write": "R2L",
    "imap": "R2L", "phf": "R2L", "multihop": "R2L", "warezmaster": "R2L",
    "named": "R2L", "sendmail": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L",
    "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "rootkit": "U2R", "loadmodule": "U2R",
    "perl": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

def map_label(raw: str) -> str:
    key = str(raw).strip().lower().rstrip(".")
    return ATTACK_MAP.get(key, "Normal" if key == "normal" else "Other_Attack")

def load_nsl(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, names=COLUMNS)
    df["target"] = df["label"].apply(map_label)
    return df.drop(columns=["label", "difficulty"])

def main():
    train_df = load_nsl("KDDTrain+.txt")
    test_df = load_nsl("KDDTest-21.txt")

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    cat_cols = ["protocol_type", "service", "flag"]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])

    model = RandomForestClassifier(
        n_estimators=150,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
    )

    pipe = Pipeline([("prep", preprocessor), ("clf", model)])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds))

    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)
    joblib.dump(pipe, out_dir / "rf_ids_pipeline.joblib")

if __name__ == "__main__":
    main()