import streamlit as st
import pandas as pd
import json
from openai import OpenAI

# --- Streamlit page config ---
st.set_page_config(
    page_title="AI Challenge: Student Performance (GPT-4o)",
    page_icon="🎓",
    layout="wide"
)

# --- File path ---
FILE_PATH = "./student-mat.csv"

# --- Load API key ---
try:
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
except Exception as e:
    st.error(f"API кілтін оқуда қате: {e}")
    st.stop()

# --- Load CSV once ---
@st.cache_data
def load_raw_data(path):
    try:
        return pd.read_csv(path, sep=";")
    except Exception as e:
        st.error(f"CSV оқуда қате: {e}")
        return None

raw_data = load_raw_data(FILE_PATH)

# --- UI START ---
st.title("🎓 AI Challenge: Student Performance (GPT-4o Edition)")
st.write("""
Бұл жоба **Португалия орта мектептерінің студент деректеріне** негізделген.
AI студенттің 30+ факторын талдап, **қорытынды баға G3 (0–20)** деңгейінде болжайды.
""")

# --- Sidebar input form ---
st.sidebar.header("🔮 Predict New Student Result")

st.sidebar.write("Барлық факторларды толтырыңыз:")

# Personal info
st.sidebar.subheader("Жеке ақпарат")
age = st.sidebar.slider("Жасы (15–22)", 15, 22, 16)
sex = st.sidebar.selectbox("Жынысы", ["F", "M"], help="F — қыз, M — ұл")
address = st.sidebar.selectbox("Мекенжайы", ["U", "R"], help="U — қала, R — ауыл")
health = st.sidebar.slider("Денсаулық (1–5)", 1, 5, 3)

# Family
st.sidebar.subheader("Отбасы")
famsize = st.sidebar.selectbox("Отбасы көлемі", ["LE3", "GT3"])
Pstatus = st.sidebar.selectbox("Ата-ана статусы", ["T", "A"], help="T — бірге, A — бөлек")
Medu = st.sidebar.slider("Анасының білімі (0–4)", 0, 4, 2)
Fedu = st.sidebar.slider("Әкесінің білімі (0–4)", 0, 4, 2)
Mjob = st.sidebar.selectbox("Анасының жұмысы", ["teacher", "health", "services", "at_home", "other"])
Fjob = st.sidebar.selectbox("Әкесінің жұмысы", ["teacher", "health", "services", "at_home", "other"])
guardian = st.sidebar.selectbox("Қамқоршысы", ["mother", "father", "other"])
famrel = st.sidebar.slider("Отбасылық қарым-қатынас (1–5)", 1, 5, 3)

# School
st.sidebar.subheader("Мектеп")
school = st.sidebar.selectbox("Мектеп", ["GP", "MS"],
                              help="GP — Gabriel Pereira, MS — Mousinho da Silveira")
traveltime = st.sidebar.slider("Жол уақыты (1–4)", 1, 4, 2)
studytime = st.sidebar.slider("Апталық оқу уақыты (1–4)", 1, 4, 2)
failures = st.sidebar.slider("Сәтсіз емтихандар саны", 0, 4, 0)
reason = st.sidebar.selectbox("Мектеп таңдау себебі", ["home", "reputation", "course", "other"])
schoolsup = st.sidebar.selectbox("Мектеп қолдауы", ["yes", "no"])
famsup = st.sidebar.selectbox("Отбасы қолдауы", ["yes", "no"])
paid = st.sidebar.selectbox("Ақылы сабақтар", ["yes", "no"])
activities = st.sidebar.selectbox("Үйірмелер", ["yes", "no"])
nursery = st.sidebar.selectbox("Балабақша", ["yes", "no"])
higher = st.sidebar.selectbox("Жоғары білім алғысы келеді ме", ["yes", "no"])
internet = st.sidebar.selectbox("Үйде интернет", ["yes", "no"])

# Lifestyle
st.sidebar.subheader("Әдеттер")
absences = st.sidebar.slider("Сабақтан қалу (0–93)", 0, 93, 3)
romantic = st.sidebar.selectbox("Романтикалық қарым-қатынас", ["yes", "no"])
freetime = st.sidebar.slider("Бос уақыт (1–5)", 1, 5, 3)
goout = st.sidebar.slider("Қыдыру (1–5)", 1, 5, 3)
Dalc = st.sidebar.slider("Ішімдік (жұмыс күні)", 1, 5, 1)
Walc = st.sidebar.slider("Ішімдік (демалыс)", 1, 5, 2)

# --- Predict Button ---
if st.sidebar.button("🚀 GPT-дан болжам алу", type="primary"):

    system_prompt = """
    Сен – білім аналитигі AI.
    Саған Португалия мектептерінен алынған 30+ факторлы студент профилі беріледі.
    
    МІНДЕТІҢ:
    - G3 қорытынды бағасын (0–20) болжау.
    - Өту балы — **10.0**
    - 3 нақты ұсыныс беру.

    Тек JSON форматында жауап бер:

    {
      "G3": float (0–20),
      "status": "Pass" немесе "Fail",
      "recommend": ["...", "...", "..."]
    }
    """

    # Combine user data
    student_profile = f"""
Мектеп: {school} (GP — Gabriel Pereira, MS — Mousinho da Silveira)
Жасы: {age}
Жынысы: {sex}
Мекенжайы: {address}
Отбасы мөлшері: {famsize}
Ата-ана статусы: {Pstatus}
Ана білімі: {Medu}
Әке білімі: {Fedu}
Ана жұмысы: {Mjob}
Әке жұмысы: {Fjob}
Қамқоршы: {guardian}
Сәтсіз емтихандар: {failures}
Жол уақыты: {traveltime}
Оқу уақыты: {studytime}
Мектепке кіру себебі: {reason}
Отбасы қарым-қатынасы: {famrel}
Мектеп қолдауы: {schoolsup}
Отбасы қолдауы: {famsup}
Ақылы сабақтар: {paid}
Үйірмелер: {activities}
Балабақша: {nursery}
Жоғары білім: {higher}
Интернет: {internet}
Романтика: {romantic}
Бос уақыт: {freetime}
Қыдыру: {goout}
Алкоголь (жұмыс күні): {Dalc}
Алкоголь (демалыс): {Walc}
Денсаулық: {health}
Сабақтан қалу: {absences}
"""

    st.header("🤖 GPT Result")

    with st.spinner("AI есептеуде..."):

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": student_profile}
            ]
        )

        result = json.loads(response.choices[0].message.content)

        G3 = result["G3"]
        status = result["status"]
        recs = result["recommend"]

        # Display result

        if status == "Pass":
            st.success(f"Статус: Pass ✅")
        else:
            st.error(f"Статус: Fail ❌")

        st.metric("Болжанған G3", f"{G3:.1f} / 20")

        st.subheader("Ұсыныстар:")
        for r in recs:
            st.write("• " + r)

# Show raw CSV
if raw_data is not None:
    st.divider()
    with st.expander("📚 Бастапқы деректер (student-mat.csv)"):
        st.dataframe(raw_data)
