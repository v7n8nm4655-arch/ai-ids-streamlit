from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="AI-IDS Dashboard", layout="wide")
st.title("AI-Based Intrusion Detection System (NSL-KDD)")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "rf_ids_pipeline.joblib"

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
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]

FEATURE_COLUMNS = [c for c in COLUMNS if c not in ("label", "difficulty")]

ATTACK_MAP = {
    "normal": "Normal",
    "neptune": "DoS", "smurf": "DoS", "back": "DoS", "teardrop": "DoS",
    "pod": "DoS", "land": "DoS", "apache2": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "udpstorm": "DoS",
    "ipsweep": "Probe", "portsweep": "Probe", "nmap": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    "warezclient": "R2L", "guess_passwd": "R2L", "ftp_write": "R2L",
    "imap": "R2L", "phf": "R2L", "multihop": "R2L", "warezmaster": "R2L",
    "named": "R2L", "sendmail": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L",
    "httptunnel": "R2L",
    "buffer_overflow": "U2R", "rootkit": "U2R", "loadmodule": "U2R",
    "perl": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


def map_label(raw: str) -> str:
    key = str(raw).strip().lower().rstrip(".")
    return ATTACK_MAP.get(key, "Normal" if key == "normal" else "Other_Attack")


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error("النموذج غير موجود. شغّلي `python train_ids.py` أولاً.")
    st.stop()

model = load_model(MODEL_PATH)

st.sidebar.header("إعدادات التنبيه")
risk_threshold = st.sidebar.slider("حد التنبيه لنسبة الهجمات (%)", min_value=5, max_value=90, value=35, step=5)

tab_batch, tab_single, tab_eval = st.tabs([
    "تحليل ملف (Batch Analysis)",
    "اختبار يدوي لسجل واحد",
    "التقييم ومصفوفة الارتباك",
])

with tab_batch:
    uploaded = st.file_uploader("ارفعي ملف KDDTest-21.txt أو CSV بنفس الأعمدة", type=["txt", "csv"])

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded, names=COLUMNS, skipinitialspace=True)

        # حماية في حال كان الملف يحتوي على صف عناوين نصي
        if str(raw_df.iloc[0]["duration"]).strip().lower() == "duration":
            raw_df = raw_df.iloc[1:].reset_index(drop=True)

        has_true_label = "label" in raw_df.columns and raw_df["label"].notna().any()
        X = raw_df[FEATURE_COLUMNS].copy()

        for col in FEATURE_COLUMNS:
            if col not in ("protocol_type", "service", "flag"):
                X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

        preds = model.predict(X)
        result_df = X.copy()
        result_df["Prediction"] = preds
        result_df["Binary_Status"] = result_df["Prediction"].apply(
            lambda v: "Normal" if v == "Normal" else "Attack"
        )

        if has_true_label:
            result_df["True_Class"] = raw_df["label"].apply(map_label)

        total_rows = len(result_df)
        attack_rows = int((result_df["Binary_Status"] == "Attack").sum())
        normal_rows = total_rows - attack_rows
        risk_pct = (attack_rows / total_rows * 100) if total_rows else 0.0

        if risk_pct >= risk_threshold:
            st.error(f"تنبيه أمني مرتفع: نسبة الهجمات {risk_pct:.2f}% تجاوزت الحد المحدد ({risk_threshold}%).")
        else:
            st.success(f"الوضع ضمن الحدود: نسبة الهجمات {risk_pct:.2f}% أقل من الحد المحدد ({risk_threshold}%).")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("إجمالي السجلات", total_rows)
        m2.metric("Normal", normal_rows)
        m3.metric("Attack", attack_rows)
        m4.metric("نسبة الخطر", f"{risk_pct:.2f}%")

        st.session_state["last_result_df"] = result_df
        st.session_state["has_true_label"] = has_true_label

        col_chart1, col_chart2 = st.columns(2)

        binary_counts = result_df["Binary_Status"].value_counts().reset_index()
        binary_counts.columns = ["Status", "Count"]
        fig_bin = px.pie(binary_counts, names="Status", values="Count", title="مقارنة ثنائية: Normal vs Attack")
        col_chart1.plotly_chart(fig_bin, width="stretch")

        multi_counts = result_df["Prediction"].value_counts().reset_index()
        multi_counts.columns = ["Class", "Count"]
        fig_multi = px.bar(multi_counts, x="Class", y="Count", color="Class", title="توزيع التصنيفات التفصيلية")
        col_chart2.plotly_chart(fig_multi, width="stretch")

        selected_class = st.selectbox(
            "تصفية الجدول حسب التصنيف",
            options=["الكل"] + sorted(result_df["Prediction"].unique().tolist()),
        )
        filtered_df = result_df if selected_class == "الكل" else result_df[result_df["Prediction"] == selected_class]

        preview_cols = ["protocol_type", "service", "flag", "src_bytes", "dst_bytes", "Binary_Status", "Prediction"]
        if has_true_label:
            preview_cols.append("True_Class")

        st.dataframe(filtered_df[preview_cols].head(200), width="stretch")

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="تحميل النتائج بصيغة CSV",
            data=csv_bytes,
            file_name="ids_predictions.csv",
            mime="text/csv",
        )

with tab_single:
    st.subheader("إدخال بيانات اتصال واحدة للتنبؤ الفوري")
    with st.form("single_packet_form"):
        c1, c2, c3 = st.columns(3)
        protocol_type = c1.selectbox("protocol_type", ["tcp", "udp", "icmp"])
        service = c2.text_input("service", value="http")
        flag = c3.selectbox("flag", ["SF", "S0", "REJ", "RSTR", "SH", "S1", "OTH"])

        c4, c5, c6, c7 = st.columns(4)
        duration = c4.number_input("duration", min_value=0, value=0)
        src_bytes = c5.number_input("src_bytes", min_value=0, value=181)
        dst_bytes = c6.number_input("dst_bytes", min_value=0, value=5450)
        count = c7.number_input("count", min_value=0, value=8)

        c8, c9, c10 = st.columns(3)
        srv_count = c8.number_input("srv_count", min_value=0, value=8)
        serror_rate = c9.number_input("serror_rate", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
        logged_in = c10.selectbox("logged_in", [0, 1], index=1)

        submitted = st.form_submit_button("فحص السجل الآن")

    if submitted:
        row = {col: 0 for col in FEATURE_COLUMNS}
        row.update({
            "duration": duration,
            "protocol_type": protocol_type.strip().lower(),
            "service": service.strip().lower(),
            "flag": flag.strip(),
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "logged_in": logged_in,
            "count": count,
            "srv_count": srv_count,
            "serror_rate": serror_rate,
        })
        single_df = pd.DataFrame([row])[FEATURE_COLUMNS]
        pred = model.predict(single_df)[0]
        status = "Normal" if pred == "Normal" else "Attack"

        if status == "Attack":
            st.error(f"النتيجة: هجوم ({pred})")
        else:
            st.success(f"النتيجة: حركة طبيعية ({pred})")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(single_df)[0]
            prob_df = pd.DataFrame({"Class": model.classes_, "Probability": probs}).sort_values(
                "Probability", ascending=False
            )
            st.dataframe(prob_df, width="stretch")

with tab_eval:
    result_df = st.session_state.get("last_result_df")
    has_true_label = st.session_state.get("has_true_label", False)

    if result_df is None:
        st.info("ارفعي ملفاً يحتوي على عمود `label` في تبويب (تحليل ملف) أولاً لعرض التقييم.")
    elif not has_true_label:
        st.warning("الملف المرفوع لا يحتوي على عمود `label` الحقيقي لحساب الدقة أو مصفوفة الارتباك.")
    else:
        y_true = result_df["True_Class"]
        y_pred = result_df["Prediction"]

        acc = accuracy_score(y_true, y_pred)
        st.metric("Accuracy (على الملف المرفوع)", f"{acc:.4f}")

        labels = sorted(list(set(y_true) | set(y_pred)))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=[f"True: {l}" for l in labels], columns=[f"Pred: {l}" for l in labels])

        fig_cm = px.imshow(cm_df, text_auto=True, aspect="auto", title="Confusion Matrix")
        st.plotly_chart(fig_cm, width="stretch")

        report_dict = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report_dict).transpose()
        st.dataframe(report_df, width="stretch")