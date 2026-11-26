import streamlit as st
import joblib
from scipy.sparse import hstack, csr_matrix
from test import handle_msg
from detector import analyze

st.set_page_config(page_title="Email Scam Detector", layout="centered")

@st.cache_resource
def load_models():
    return joblib.load("model.joblib"), joblib.load("tf.joblib")

model, tfidf = load_models()
N_OLD = 5   # URL count, number count, char length, special chars, word count
if model.n_features_in_ != len(tfidf.vocabulary_) + N_OLD:
    st.error("model.joblib aur tf.joblib aapas mein match nahi karte.")
    st.stop()

def final_verdict(rule_verdict, spam_score):
    if rule_verdict == "Likely Scam":
        return "SCAM"
    if rule_verdict == "Suspicious - verify karo":
        # warning sign + model dono sehmat
        return "SCAM" if spam_score is not None and spam_score >= 0.80 else "SUSPICIOUS"
    # sirf model ke bharose par kabhi SCAM nahi
    return "REVIEW" if spam_score is not None and spam_score >= 0.80 else "SAFE"

st.title("📧 Email / Message Scam Detection")
st.write("Enter a message to check whether it is a scam")
user_input = st.text_area("Paste your email or message here", height=180)

if st.button("Analyze Message"):
    if user_input.strip() == "":
        st.warning("Please enter some text!")
        st.stop()

    result = analyze(user_input)
    vec = tfidf.transform([handle_msg(user_input)])
    # koi jaana-pehchana word na ho to model score nahi dikhate
    # 5 purane features hamesha 0, taaki link/length/numbers ka seedha asar na ho
    features = hstack([csr_matrix((1, N_OLD)), vec]).tocsr()
    score = float(model.predict_proba(features)[0, 1]) if vec.nnz else None
    verdict = final_verdict(result["verdict"], score)

    st.subheader("🔍 Prediction Result")
    if verdict == "SCAM":
        st.error("🚨 SCAM MESSAGE")
    elif verdict == "SUSPICIOUS":
        st.warning("⚠️ SUSPICIOUS - pehle verify karo")
    elif verdict == "REVIEW":
        st.info("🔎 Model ko wording spam jaisi lagi, par koi pakka warning sign nahi mila")
    else:
        st.success("✅ No strong scam signs")

    st.metric("ML model spam score", "N/A" if score is None else f"{score:.0%}")

    st.subheader("🧠 Reasons")
    for r in result["reasons"] or ["No strong scam indicators found by rule checks"]:
        st.write("•", r)
    if result["links"]:
        st.table(result["links"])

    st.markdown("---")
    st.caption("Logistic Regression + TF-IDF + rule-based evidence checks")
