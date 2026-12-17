
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="CardioGlyc | Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

if "page" not in st.session_state:
    st.session_state.page = "prediction"
if "last_patient" not in st.session_state:
    st.session_state.last_patient = None
if "last_probability" not in st.session_state:
    st.session_state.last_probability = None
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# =====================================================
# 2. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model_new.pkl")


try:
    saved = load_model()
except FileNotFoundError:
    st.error("model_new.pkl introuvable. Exécute train_new.py d'abord.")
    st.stop()
except Exception as e:
    st.error(f"Erreur de chargement du modèle : {e}")
    st.stop()


model = saved["model"]
model_name = saved["model_name"]
metrics = saved["metrics"]
results_df = pd.DataFrame(saved["results"])
features = saved["features"]
importance_df = pd.DataFrame(saved["feature_importance"])


# =====================================================
# 3. DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&family=DM+Sans:wght@400;500;600&display=swap');

:root {
    --ink: #08161C;
    --panel: #0E2630;
    --panel2: #12303C;
    --line: #1D3F4C;
    --aqua: #3DD6C6;
    --coral: #FF6B6B;
    --text: #E6F1F2;
    --muted: #8FA9B0;
}

html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}

.stApp {
    background:
        radial-gradient(900px 500px at 85% -10%,
        rgba(61,214,198,.12), transparent 60%),
        radial-gradient(700px 400px at -5% 40%,
        rgba(255,107,107,.06), transparent 60%),
        var(--ink);
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: var(--text);
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    border: 1px solid var(--line);
    border-radius: 22px;
    padding: 38px 40px 75px;
    background: linear-gradient(135deg, var(--panel), var(--ink));
    margin-bottom: 28px;
}

.hero h1 {
    font-family: 'Sora', sans-serif;
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0 0 8px;
}

.hero p {
    color: var(--muted);
    font-size: 1.05rem;
    max-width: 700px;
    margin: 0;
}

.badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: .85rem;
    color: var(--aqua);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 5px 14px;
    margin-bottom: 16px;
    background: rgba(61,214,198,.07);
}

.dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--aqua);
    animation: pulse 1.6s infinite;
}

@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(61,214,198,.6); }
    100% { box-shadow: 0 0 0 10px rgba(61,214,198,0); }
}

.ecg {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 8px;
    width: 100%;
    height: 60px;
}

.ecg path {
    fill: none;
    stroke: var(--aqua);
    stroke-width: 2.2;
    stroke-linecap: round;
    stroke-linejoin: round;
    stroke-dasharray: 1400;
    stroke-dashoffset: 1400;
    animation: draw 4s linear infinite;
    filter: drop-shadow(0 0 6px rgba(61,214,198,.7));
}

@keyframes draw {
    to { stroke-dashoffset: 0; }
}

/* SECTION TITLES */

.sec {
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    font-size: 1.15rem;
    margin: 6px 0 14px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.sec i {
    width: 4px;
    height: 20px;
    background: var(--aqua);
    border-radius: 2px;
    display: inline-block;
}

/* FORM */

[data-testid="stForm"] {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 26px 28px;
}

label, [data-testid="stWidgetLabel"] p {
    color: var(--muted) !important;
    font-weight: 500;
}

.stNumberInput input,
.stTextInput input {
    background: var(--panel2) !important;
    color: var(--text) !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
}

.stNumberInput button {
    background: var(--panel2) !important;
    color: var(--aqua) !important;
    border-color: var(--line) !important;
}

/* LARGE ANALYSE BUTTON */

[data-testid="stFormSubmitButton"] button {
    width: 100%;
    min-height: 58px;
    padding: 16px 24px;
    border: none;
    border-radius: 14px;
    font-weight: 700;
    font-family: 'Sora', sans-serif;
    font-size: 1.1rem;
    color: #04201C;
    background: linear-gradient(90deg, #3DD6C6, #7BF0E0);
    transition: transform .15s, box-shadow .15s;
}

[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(61,214,198,.35);
    color: #04201C;
}

/* RESULT */

.result {
    border-radius: 20px;
    padding: 26px;
    border: 1px solid var(--line);
    background: var(--panel);
    text-align: center;
}

.result.high {
    border-color: rgba(255,107,107,.5);
    background: linear-gradient(180deg, rgba(255,107,107,.10), var(--panel));
}

.result.low {
    border-color: rgba(61,214,198,.5);
    background: linear-gradient(180deg, rgba(61,214,198,.10), var(--panel));
}

.result h3 {
    font-family: 'Sora', sans-serif;
    margin: 14px 0 6px;
    font-size: 1.3rem;
}

.result p {
    color: var(--muted);
    margin: 0;
    font-size: .95rem;
}

.ring {
    width: 170px;
    height: 170px;
    margin: auto;
}

.ring text {
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    fill: var(--text);
}

.empty {
    border: 1px dashed var(--line);
    border-radius: 20px;
    padding: 50px 24px;
    text-align: center;
    color: var(--muted);
}

.empty b {
    color: var(--text);
    font-family: 'Sora', sans-serif;
    display: block;
    font-size: 1.1rem;
    margin-bottom: 6px;
}

.chips {
    display: flex;
    gap: 10px;
    justify-content: center;
    margin-top: 16px;
    flex-wrap: wrap;
}

.chip {
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 8px 14px;
    background: var(--panel2);
    font-size: .85rem;
    color: var(--muted);
}

.chip b {
    color: var(--text);
}

/* IMPORTANCE */

.imp {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 24px 28px;
    margin-top: 18px;
}

.imp p.sub {
    color: var(--muted);
    margin: 0 0 18px;
    font-size: .92rem;
}

.row-imp {
    display: grid;
    grid-template-columns: 210px 1fr 75px;
    align-items: center;
    gap: 14px;
    margin-bottom: 13px;
}

.row-imp span {
    color: var(--text);
    font-size: .92rem;
}

.row-imp b {
    font-family: 'Sora', sans-serif;
    font-size: .9rem;
    text-align: right;
    color: var(--aqua);
}

.track {
    height: 10px;
    background: var(--panel2);
    border-radius: 999px;
    overflow: hidden;
}

.fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2BA89B, #7BF0E0);
}

.row-imp.top .fill {
    background: linear-gradient(90deg, #3DD6C6, #B8FFF4);
    box-shadow: 0 0 12px rgba(61,214,198,.5);
}

/* BUTTONS AND METRICS */

.stButton button {
    border: 1px solid var(--aqua);
    border-radius: 12px;
    background: var(--panel);
    color: var(--aqua);
    font-weight: 600;
    padding: 10px 18px;
}

.stButton button:hover {
    background: var(--aqua);
    color: #04201C;
    border-color: var(--aqua);
}

[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 14px 16px;
}

[data-testid="stMetricValue"] {
    color: var(--aqua);
    font-family: 'Sora', sans-serif;
}

[data-testid="stSidebar"] {
    background: var(--panel);
    border-right: 1px solid var(--line);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
}

.note {
    color: var(--muted);
    font-size: .8rem;
    text-align: center;
    margin-top: 26px;
}

@media(max-width: 640px) {
    .row-imp {
        grid-template-columns: 110px 1fr 55px;
    }
    .hero h1 {
        font-size: 1.8rem;
    }
}

@media(prefers-reduced-motion: reduce) {
    .ecg path, .dot {
        animation: none;
        stroke-dashoffset: 0;
    }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. COMMON FUNCTIONS
# =====================================================

def show_hero(title, description):
    html = f"""
    <div class="hero">
        <div class="badge">
            <span class="dot"></span> Modèle IA actif
        </div>
        <h1>{title}</h1>
        <p>{description}</p>
        <svg class="ecg" viewBox="0 0 1000 60"
             preserveAspectRatio="none">
            <path d="M0 34 H180 L200 34 L215 10 L232 54
            L248 20 L262 34 H430 L450 34 L465 8 L482 56
            L498 20 L512 34 H690 L710 34 L725 10 L742 54
            L758 20 L772 34 H1000"/>
        </svg>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def show_ring(probability, color):
    radius = 70
    circumference = 2 * 3.14159 * radius
    offset = circumference * (1 - probability)

    return f"""
    <svg class="ring" viewBox="0 0 170 170">
        <circle cx="85" cy="85" r="70"
            fill="none" stroke="#1D3F4C" stroke-width="12"/>
        <circle cx="85" cy="85" r="70"
            fill="none" stroke="{color}" stroke-width="12"
            stroke-linecap="round"
            stroke-dasharray="{circumference:.1f}"
            stroke-dashoffset="{offset:.1f}"
            transform="rotate(-90 85 85)"/>
        <text x="85" y="95" text-anchor="middle"
            font-size="34">{probability:.0%}</text>
    </svg>
    """


def show_importance():
    labels = {
        "Glucose": "Glucose",
        "BMI": "IMC (BMI)",
        "Age": "Âge",
        "DiabetesPedigreeFunction": "Antécédents familiaux",
        "Insulin": "Insuline",
        "BloodPressure": "Pression artérielle",
        "Pregnancies": "Grossesses",
        "SkinThickness": "Pli cutané"
    }

    ordered = importance_df.sort_values(
        "Importance", ascending=False
    )

    maximum = max(ordered["Importance"].max(), 0.000001)
    rows = ""

    for i, item in enumerate(ordered.to_dict("records")):
        name = item["Feature"]
        value = item["Importance"]
        width = max(0, value) / maximum * 100
        percentage = value * 100
        top = " top" if i == 0 else ""

        rows += (
            f'<div class="row-imp{top}">'
            f'<span>{labels.get(name, name)}</span>'
            f'<div class="track"><div class="fill" '
            f'style="width:{width:.1f}%"></div></div>'
            f'<b>{percentage:.2f}%</b>'
            '</div>'
        )

    html = (
        '<div class="imp">'
        '<p class="sub">Importance des variables '
        '(Permutation Importance)</p>'
        f'{rows}'
        '</div>'
    )

    st.markdown(
        '<div class="sec"><i></i>Importance des variables</div>',
        unsafe_allow_html=True
    )
    st.markdown(html, unsafe_allow_html=True)



def show_patient_shap(patient):
    """Show a patient-level SHAP explanation and cautious health reference ranges."""
    st.markdown(
        '<div class="sec"><i></i>Explication individuelle de la prédiction (SHAP)</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Cette explication montre quelles variables ont influencé la prédiction "
        "du modèle pour ce patient. Les repères ci-dessous sont informatifs et "
        "ne constituent pas des objectifs de traitement."
    )

    try:
        import shap
        from sklearn.model_selection import train_test_split

        if not hasattr(model, "named_steps"):
            st.info("L'explication SHAP attend un modèle organisé en Pipeline.")
            return

        data_path = BASE_DIR / "diabetes.csv"
        if not data_path.exists():
            st.warning("Le fichier diabetes.csv est nécessaire pour calculer SHAP.")
            return

        data = pd.read_csv(data_path)
        zero_columns = [
            c for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
            if c in data.columns
        ]
        data[zero_columns] = data[zero_columns].replace(0, np.nan)
        X = data.drop(columns=["Outcome"])[features]
        y = data["Outcome"]

        X_train, _, _, _ = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        imputer = model.named_steps["imputer"]
        scaler = model.named_steps["scaler"]
        classifier = model.named_steps["clf"]

        background_raw = X_train.sample(n=min(100, len(X_train)), random_state=42)
        background = scaler.transform(imputer.transform(background_raw))
        patient_transformed = scaler.transform(imputer.transform(patient[features]))

        if classifier.__class__.__name__ != "LogisticRegression":
            st.info(
                "L'explication SHAP automatique est configurée ici pour "
                "la régression logistique sélectionnée."
            )
            return

        explainer = shap.LinearExplainer(classifier, background)
        shap_values = explainer.shap_values(patient_transformed)

        if isinstance(shap_values, list):
            values = np.asarray(shap_values[-1]).reshape(-1)
        else:
            values = np.asarray(shap_values)
            if values.ndim == 3:
                values = values[0, :, -1]
            elif values.ndim == 2:
                values = values[0]
            else:
                values = values.reshape(-1)

        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = np.asarray(base_value).reshape(-1)[-1]
        base_value = float(base_value)

        display_names = {
            "Pregnancies": "Grossesses",
            "Glucose": "Glucose (test OGTT)",
            "BloodPressure": "Pression diastolique",
            "SkinThickness": "Pli cutané",
            "Insulin": "Insuline",
            "BMI": "IMC",
            "DiabetesPedigreeFunction": "Antécédents familiaux",
            "Age": "Âge"
        }
        explanation_df = pd.DataFrame({
            "Feature": features,
            "Variable": [display_names.get(f, f) for f in features],
            "Contribution": values,
            "PatientValue": [float(patient.iloc[0][f]) for f in features]
        }).sort_values("Contribution", ascending=False)

        max_impact = max(float(np.abs(explanation_df["Contribution"]).max()), 1e-9)
        impact_rows = []
        for item in explanation_df.to_dict("records"):
            contribution = float(item["Contribution"])
            width = abs(contribution) / max_impact * 100
            positive = contribution >= 0
            color = "#FF7777" if positive else "#43D6C5"
            sign = "+" if positive else ""
            direction = "Augmente la prédiction" if positive else "Diminue la prédiction"
            impact_rows.append(
                '<div class="shap-row">'
                '<div class="shap-row-head">'
                f'<span class="shap-name">{item["Variable"]}</span>'
                f'<span class="shap-value" style="color:{color}">{sign}{contribution:.3f}</span>'
                '</div>'
                '<div class="shap-track">'
                f'<div class="shap-fill" style="width:{width:.1f}%;background:{color}"></div>'
                '</div>'
                f'<div class="shap-direction">{direction}</div>'
                '</div>'
            )

        st.markdown("""
        <style>
        .shap-panel {background:#10252D;border:1px solid #1D3F4C;border-radius:18px;padding:20px 22px;margin:8px 0 16px;}
        .shap-row {margin:0 0 17px;}
        .shap-row:last-child {margin-bottom:0;}
        .shap-row-head {display:flex;justify-content:space-between;gap:12px;align-items:center;margin-bottom:7px;}
        .shap-name {color:#E6F1F2;font-weight:600;font-size:.94rem;}
        .shap-value {font-weight:700;font-variant-numeric:tabular-nums;}
        .shap-track {height:9px;background:#29434A;border-radius:99px;overflow:hidden;}
        .shap-fill {height:9px;border-radius:99px;}
        .shap-direction {color:#8FA9B0;font-size:.76rem;margin-top:4px;}
        .ref-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:10px 0 8px;}
        .ref-card {background:#0E2630;border:1px solid #1D3F4C;border-radius:15px;padding:15px;}
        .ref-title {color:#E6F1F2;font-weight:700;margin-bottom:8px;}
        .ref-current {color:#8FA9B0;font-size:.82rem;}
        .ref-range {color:#43D6C5;font-size:1.12rem;font-weight:700;margin:4px 0;}
        .ref-note {color:#A9BEC3;font-size:.78rem;line-height:1.45;}
        </style>
        """, unsafe_allow_html=True)
        st.markdown(
            '<div class="shap-panel">' + ''.join(impact_rows) + '</div>',
            unsafe_allow_html=True
        )
        st.caption(
            "Rouge : contribution qui augmente la sortie du modèle pour la classe 1. "
            "Turquoise : contribution qui la diminue. Les contributions SHAP sont "
            "en log-odds, pas en pourcentage de risque."
        )
        st.caption(f"Valeur de référence SHAP (log-odds) : {base_value:.3f}")

        # Medical reference information: show only where a meaningful reference
        # can be stated for the dataset's measurement context.
        st.markdown(
            '<div class="sec"><i></i>Mes indicateurs et repères de santé</div>',
            unsafe_allow_html=True
        )
        current = patient.iloc[0]
        glucose = float(current["Glucose"])
        bp = float(current["BloodPressure"])
        bmi = float(current["BMI"])

        def status_glucose(v):
            if v < 140:
                return "Dans le repère usuel (< 140 mg/dL à 2 h)"
            if v < 200:
                return "Au-dessus du repère usuel (140–199 mg/dL)"
            return "Valeur élevée (≥ 200 mg/dL)"

        def status_bp(v):
            if v < 80:
                return "Sous le seuil diastolique de 80 mmHg"
            return "À faire vérifier (80 mmHg ou plus)"

        def status_bmi(v):
            if v < 18.5:
                return "En dessous de la plage adulte usuelle"
            if v < 25:
                return "Dans la plage adulte usuelle"
            if v < 30:
                return "Au-dessus de la plage adulte usuelle"
            return "IMC dans la catégorie obésité (repère adulte)"

        reference_cards = [
            ("Glucose (test à 2 heures)", f"{glucose:.0f} mg/dL", "Repère usuel : moins de 140 mg/dL", status_glucose(glucose),
             "Dans ce jeu de données, le glucose correspond à une mesure après test oral de tolérance au glucose, pas à une glycémie à jeun."),
            ("Pression diastolique", f"{bp:.0f} mmHg", "Repère : moins de 80 mmHg", status_bp(bp),
             "Le jeu de données contient une seule valeur diastolique. La pression artérielle doit être interprétée avec une mesure complète et répétée."),
            ("IMC (BMI)", f"{bmi:.1f} kg/m²", "Plage adulte usuelle : 18,5–24,9", status_bmi(bmi),
             "L’IMC est un indicateur général et ne suffit pas, à lui seul, à évaluer la santé d’une personne.")
        ]
        cards_html = '<div class="ref-grid">'
        for title, value, range_text, status, note in reference_cards:
            cards_html += (
                '<div class="ref-card">'
                f'<div class="ref-title">{title}</div>'
                f'<div class="ref-current">Valeur du patient</div>'
                f'<div class="ref-range">{value}</div>'
                f'<div class="ref-note"><b>{range_text}</b><br>{status}<br><br>{note}</div>'
                '</div>'
            )
        cards_html += '</div>'
        st.markdown(cards_html, unsafe_allow_html=True)

        st.info(
            "Les autres variables (âge, nombre de grossesses, antécédents familiaux, "
            "insuline et pli cutané) sont affichées dans l'explication SHAP, mais "
            "on ne leur attribue pas de valeur-cible à atteindre. Les antécédents "
            "et l'âge ne sont pas modifiables ; les autres mesures nécessitent "
            "une interprétation médicale individuelle."
        )
        st.caption(
            "Ces repères sont éducatifs et ne constituent ni un diagnostic ni une "
            "prescription. Une valeur isolée ne permet pas de conclure ; en cas de "
            "valeur préoccupante, demander conseil à un professionnel de santé."
        )

    except ImportError:
        st.info(
            "Pour activer l'explication individuelle, installe SHAP avec : "
            "`pip install shap`. La prédiction fonctionne même sans SHAP."
        )
    except Exception as e:
        st.warning(f"L'explication SHAP n'a pas pu être calculée : {e}")


def go_to_prediction():
    st.session_state.page = "prediction"
    st.rerun()


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("## 🩺 CardioGlyc")
    st.markdown("---")

    st.markdown("### Performance du modèle")
    st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.metric("Recall", f"{metrics['recall']:.1%}")
    st.metric("AUC", f"{metrics['auc']:.3f}")

    st.caption(f"Modèle sélectionné : {model_name}")
    st.caption("Dataset : Pima Indians Diabetes")


# =====================================================
# PAGE 1 - PREDICTION
# =====================================================

if st.session_state.page == "prediction":

    show_hero(
        "Évaluez le risque de diabète en quelques secondes",
        "Saisissez les données cliniques du patient. "
        "Le modèle analyse ses caractéristiques et estime "
        "la probabilité d'une atteinte."
    )

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.markdown(
            '<div class="sec"><i></i>Dossier du patient</div>',
            unsafe_allow_html=True
        )

        with st.form("patient_form"):
            patient_name = st.text_input(
                "Nom du patient",
                placeholder="Ex : Ahmed Ben Salah"
            )

            col1, col2 = st.columns(2)

            with col1:
                age = st.slider("Âge", 1, 100, 35)
                glucose = st.slider("Glucose (mg/dL)", 40, 300, 110)
                bp = st.slider(
                    "Pression artérielle (mm Hg)", 30, 200, 70
                )
                bmi = st.number_input(
                    "IMC (BMI)", 10.0, 70.0, 25.0, step=0.1
                )

            with col2:
                pregnancies = st.number_input(
                    "Nombre de grossesses", 0, 20, 0
                )
                insulin = st.slider(
                    "Insuline (µU/mL)", 10, 900, 80
                )
                skin = st.slider(
                    "Pli cutané (mm)", 5, 100, 20
                )
                dpf = st.number_input(
                    "Antécédents familiaux (pedigree)",
                    0.0, 2.5, 0.5, step=0.01
                )

            submit = st.form_submit_button("Lancer l'analyse")

    with right:
        st.markdown(
            '<div class="sec"><i></i>Résultat</div>',
            unsafe_allow_html=True
        )

        if submit:
            patient = pd.DataFrame(
                [[
                    pregnancies,
                    glucose,
                    bp,
                    skin,
                    insulin,
                    bmi,
                    dpf,
                    age
                ]],
                columns=[
                    "Pregnancies",
                    "Glucose",
                    "BloodPressure",
                    "SkinThickness",
                    "Insulin",
                    "BMI",
                    "DiabetesPedigreeFunction",
                    "Age"
                ]
            )

            patient = patient[features]

            probability = float(
                model.predict_proba(patient)[0][1]
            )
            prediction = model.predict(patient)[0]

            st.session_state.last_patient = patient.copy()
            st.session_state.last_probability = probability
            st.session_state.last_prediction = int(prediction)

            name = patient_name if patient_name else "Le patient"

            if prediction == 0:
                result_class = "low"
                color = "#3DD6C6"
                title = "Risque faible"
                message = (
                    f"{name} est classé dans la catégorie "
                    "non diabétique par le modèle."
                )
            else:
                result_class = "high"
                color = "#FF6B6B"
                title = "Risque élevé"
                message = (
                    f"{name} est classé dans la catégorie "
                    "diabétique par le modèle."
                )

            result_html = (
                f'<div class="result {result_class}">'
                f'{show_ring(probability, color)}'
                f'<h3>{title}</h3>'
                f'<p>{message}</p>'
                '<div class="chips">'
                f'<span class="chip">Glucose <b>{glucose}</b></span>'
                f'<span class="chip">IMC <b>{bmi:.1f}</b></span>'
                f'<span class="chip">Âge <b>{age}</b></span>'
                '</div></div>'
            )

            st.markdown(result_html, unsafe_allow_html=True)

            st.caption(
                "Probabilité estimée de la classe 1 : "
                f"{probability:.1%}"
            )


        else:
            st.markdown(
                '<div class="empty">'
                '<b>En attente de données</b>'
                "Remplissez le dossier puis lancez l'analyse "
                "pour voir la prédiction."
                '</div>',
                unsafe_allow_html=True
            )

    # Afficher SHAP et les repères de santé sous le formulaire, en pleine largeur.
    if submit:
        st.markdown("---")
        show_patient_shap(patient)

    # Importance des variables : PAGE 1 UNIQUEMENT
    show_importance()

    st.markdown(
        '<div class="note">Cet outil est destiné à un projet '
        'pédagogique et ne remplace pas un diagnostic médical.</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        '<div class="sec"><i></i>Analyse Machine Learning</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Découvrez la comparaison des cinq algorithmes, "
        "les performances et les résultats détaillés."
    )

    if st.button(
        "Voir l'analyse ML complète →",
        key="open_ml_analysis"
    ):
        st.session_state.page = "analysis"
        st.rerun()


# =====================================================
# PAGE 2 - MACHINE LEARNING ANALYSIS
# =====================================================

elif st.session_state.page == "analysis":

    show_hero(
        "Analyse et comparaison Machine Learning",
        "Découvrez les performances des cinq algorithmes "
        "et les résultats de l'évaluation du meilleur modèle."
    )

    if st.button(
        "← Retour à la prédiction",
        key="back_to_prediction_top"
    ):
        go_to_prediction()

    st.markdown("---")

    # GENERAL INFORMATION

    st.markdown(
        '<div class="sec"><i></i>Vue générale</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Algorithmes testés", len(results_df))

    with col2:
        st.metric("Meilleur modèle", model_name)

    with col3:
        st.metric(
            "Meilleur CV AUC",
            f"{results_df['CV AUC'].max():.3f}"
        )

    st.markdown("---")

    # ALGORITHM COMPARISON

    st.markdown(
        '<div class="sec"><i></i>Comparaison des algorithmes</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Comparaison des performances obtenues avec "
        "la validation croisée et le jeu de test."
    )

    st.dataframe(
        results_df.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "CV : moyenne des résultats de la validation croisée à 5 folds. "
        "Test : résultats obtenus sur le jeu de test."
    )

    st.markdown("---")

    # COMPARISON CHARTS

    st.markdown(
        '<div class="sec"><i></i>Graphiques comparatifs</div>',
        unsafe_allow_html=True
    )

    metric_choice = st.selectbox(
        "Choisir une métrique :",
        ["Accuracy", "Precision", "Recall", "F1", "AUC"],
        key="comparison_metric"
    )

    st.markdown("### Comparaison des performances : Cross-Validation vs Test")
    st.write(
        "Chaque algorithme possède deux barres côte à côte : "
        "la moyenne de validation croisée (5 folds) et le résultat sur le jeu de test. "
        "Des valeurs proches peuvent indiquer une performance relativement stable."
    )

    chart_cv_test = results_df.set_index("Model")[
        ["CV " + metric_choice, "Test " + metric_choice]
    ].rename(columns={
        "CV " + metric_choice: "Cross-validation",
        "Test " + metric_choice: "Test"
    })

    fig, ax = plt.subplots(figsize=(10, 4.8))
    chart_cv_test.plot(kind="bar", ax=ax, width=0.78)
    ax.set_ylabel(metric_choice)
    ax.set_xlabel("Algorithmes")
    ax.set_ylim(0, 1)
    ax.set_title(f"{metric_choice} : Cross-validation vs Test")
    ax.legend(title="Évaluation")
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Comparaison des métriques d'évaluation sur le jeu de Test")
    st.write(
        "Ce graphique compare Accuracy, Precision, Recall, F1-score et AUC "
        "pour chaque algorithme. Aucun algorithme ne domine nécessairement "
        "toutes les métriques."
    )

    test_data = results_df.set_index("Model")[
        [
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1",
            "Test AUC"
        ]
    ].rename(columns={
        "Test Accuracy": "Accuracy",
        "Test Precision": "Precision",
        "Test Recall": "Recall",
        "Test F1": "F1-score",
        "Test AUC": "AUC"
    })

    fig, ax = plt.subplots(figsize=(11, 5))
    test_data.plot(kind="bar", ax=ax, width=0.82)
    ax.set_ylabel("Score")
    ax.set_xlabel("Algorithmes")
    ax.set_ylim(0, 1)
    ax.set_title("Métriques sur le jeu de Test")
    ax.legend(title="Métriques", ncol=3)
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    # BEST MODEL EVALUATION

    st.markdown(
        '<div class="sec"><i></i>Évaluation du meilleur modèle</div>',
        unsafe_allow_html=True
    )

    st.success(f"Meilleur modèle sélectionné : {model_name}")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}")

    with c2:
        st.metric("Precision", f"{metrics['precision']:.1%}")

    with c3:
        st.metric("Recall", f"{metrics['recall']:.1%}")

    with c4:
        st.metric("F1-score", f"{metrics['f1']:.1%}")

    with c5:
        st.metric("AUC", f"{metrics['auc']:.3f}")

    st.markdown("""
    **Interprétation des métriques :**

    - Accuracy : proportion des prédictions correctes.
    - Precision : proportion des prédictions positives correctes.
    - Recall : proportion des cas positifs réellement détectés.
    - F1-score : équilibre entre Precision et Recall.
    - AUC : capacité du modèle à distinguer les deux classes.
    """)

    st.markdown("---")

    # CONFUSION MATRIX

    st.markdown(
        '<div class="sec"><i></i>Matrice de confusion</div>',
        unsafe_allow_html=True
    )

    cm = saved["confusion_matrix"]

    confusion_df = pd.DataFrame(
        cm,
        index=["Réel : 0", "Réel : 1"],
        columns=["Prédit : 0", "Prédit : 1"]
    )

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    image = ax.imshow(np.asarray(cm), cmap="Blues")
    ax.set_xticks([0, 1], labels=["Prédit : 0", "Prédit : 1"])
    ax.set_yticks([0, 1], labels=["Réel : 0", "Réel : 1"])
    ax.set_title("Matrice de confusion")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=14)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "TN = 75 : vrais négatifs | FP = 25 : faux positifs | "
        "FN = 16 : faux négatifs | TP = 38 : vrais positifs. "
        "La diagonale correspond aux prédictions correctes."
    )

    st.markdown("---")
    st.markdown(
        '<div class="sec"><i></i>Courbe ROC du meilleur modèle</div>',
        unsafe_allow_html=True
    )
    st.write(
        "La courbe ROC montre le compromis entre le taux de vrais positifs "
        "et le taux de faux positifs selon différents seuils de décision."
    )

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_curve, roc_auc_score

        data_path = BASE_DIR / "diabetes.csv"
        if not data_path.exists():
            st.warning("diabetes.csv est nécessaire pour reconstruire la courbe ROC.")
        else:
            roc_data = pd.read_csv(data_path)
            zero_columns = [
                c for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
                if c in roc_data.columns
            ]
            roc_data[zero_columns] = roc_data[zero_columns].replace(0, np.nan)
            X_roc = roc_data.drop(columns=["Outcome"])[features]
            y_roc = roc_data["Outcome"]

            _, X_test_roc, _, y_test_roc = train_test_split(
                X_roc, y_roc, test_size=0.20,
                random_state=42, stratify=y_roc
            )
            probabilities_roc = model.predict_proba(X_test_roc)[:, 1]
            fpr, tpr, _ = roc_curve(y_test_roc, probabilities_roc)
            auc_value = roc_auc_score(y_test_roc, probabilities_roc)

            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_value:.3f})")
            ax.plot([0, 1], [0, 1], linestyle="--", label="Classification aléatoire")
            ax.set_xlabel("Taux de faux positifs (FPR)")
            ax.set_ylabel("Taux de vrais positifs (TPR)")
            ax.set_title("Courbe ROC - jeu de Test")
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    except Exception as e:
        st.warning(f"La courbe ROC n'a pas pu être générée : {e}")

    # CONCLUSION
    st.markdown("---")
    st.markdown(
        '<div class="sec"><i></i>Conclusion de l’analyse</div>',
        unsafe_allow_html=True
    )
    st.write(
        f"Le modèle retenu est **{model_name}**, car il possède le meilleur "
        "AUC moyen en validation croisée (0,844). Le choix a donc été fait "
        "sur la validation croisée, et non en sélectionnant simplement le "
        "meilleur score du jeu de test."
    )
    st.write(
        "Sur le jeu de test, Gradient Boosting obtient la meilleure Accuracy "
        "(75,3 %), SVM le meilleur Recall (72,2 %) et Random Forest le meilleur "
        "F1-score (66,1 %). La régression logistique retenue présente un AUC "
        "de test de 0,813."
    )
    st.info(
        "Le dataset contient 768 observations. Ce projet est un prototype "
        "pédagogique de Machine Learning : il ne constitue pas un outil de "
        "diagnostic médical."
    )

    # PAS D'IMPORTANCE DES VARIABLES SUR CETTE PAGE

    st.markdown("---")

    if st.button(
        "← Retour à la prédiction",
        key="back_to_prediction_bottom"
    ):
        go_to_prediction()

    st.markdown(
        '<div class="note">CardioGlyc | Machine Learning Project | '
        'Educational purpose only</div>',
        unsafe_allow_html=True
    )
