import os
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from scipy.sparse import load_npz


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Recommerce | Smart Recommendations",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")


# =========================================================
# 2. DARK THEME COLORS
# =========================================================

COLORS = {
    "background": "#0D0D1A",
    "sidebar": "#12122A",
    "card": "#181833",
    "card2": "#22224A",
    "primary": "#9B8CFF",
    "on_primary": "#0D0D1A",
    "accent": "#FFC84A",
    "heading": "#F4F4FF",
    "text": "#C9CAE6",
    "muted": "#8B8DB5",
    "border": "#2A2A52",
    "hero_a": "#2B1F8F",
    "hero_b": "#5B3DF5",
    "shadow": "rgba(0, 0, 0, 0.35)"
}


# =========================================================
# 3. DYNAMIC CSS
# =========================================================

st.markdown(f"""
<style>
:root {{
    --bg: {COLORS["background"]};
    --sidebar: {COLORS["sidebar"]};
    --card: {COLORS["card"]};
    --card2: {COLORS["card2"]};
    --primary: {COLORS["primary"]};
    --on-primary: {COLORS["on_primary"]};
    --accent: {COLORS["accent"]};
    --heading: {COLORS["heading"]};
    --text: {COLORS["text"]};
    --muted: {COLORS["muted"]};
    --border: {COLORS["border"]};
    --hero-a: {COLORS["hero_a"]};
    --hero-b: {COLORS["hero_b"]};
    --shadow: {COLORS["shadow"]};
    --tile-s: 45%;
    --tile-l: 32%;
    --tile-ink: 78%;
}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Manrope:wght@400;500;600;700&display=swap');

.stApp {
    font-family: 'Manrope', sans-serif;
    background: var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

footer, #MainMenu {
    visibility: hidden;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

/* ---------- Typography ---------- */

h1, h2, h3, h4 {
    font-family: 'Bricolage Grotesque', 'Manrope', sans-serif !important;
    color: var(--heading) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}

h3 {
    font-size: 1.55rem !important;
}

p, label, li {
    color: var(--text);
}

hr {
    border-color: var(--border);
    margin: 1.8rem 0;
}

/* ---------- Sidebar ---------- */

[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-size: 0.95rem !important;
    color: var(--muted) !important;
    font-weight: 600 !important;
    letter-spacing: 0;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 4px;
}

[data-testid="stRadio"] label {
    padding: 9px 12px;
    border-radius: 12px;
    transition: background 0.15s ease;
}

[data-testid="stRadio"] label:hover {
    background: var(--card2);
}

[data-testid="stRadio"] label > div:first-child {
    display: none;
}

[data-testid="stRadio"] label:has(input:checked) {
    background: var(--primary);
}

[data-testid="stRadio"] label:has(input:checked) * {
    color: var(--on-primary) !important;
    font-weight: 700;
}

[data-testid="stRadio"] label p {
    color: var(--text);
    font-weight: 600;
    font-size: 0.93rem;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 0 22px 0;
}

.brand-mark {
    width: 42px;
    height: 42px;
    border-radius: 13px 13px 13px 4px;
    background: var(--primary);
    color: var(--on-primary);
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 800;
    font-size: 22px;
}

.brand-name {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--heading);
    line-height: 1.1;
}

.brand-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
}

/* ---------- Inputs ---------- */

[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div {
    background: var(--card);
    color: var(--text);
    border-color: var(--border);
    border-radius: 12px;
}

[data-testid="stSlider"] [role="slider"] {
    background: var(--primary);
}

.stButton > button {
    background: var(--primary);
    color: var(--on-primary);
    border: none;
    border-radius: 12px;
    font-weight: 700;
    padding: 0.55rem 1.2rem;
}

.stButton > button:hover {
    opacity: 0.88;
    color: var(--on-primary);
    border: none;
}

/* ---------- Metrics ---------- */

div[data-testid="stMetric"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: 0 6px 20px var(--shadow);
}

div[data-testid="stMetricLabel"] p {
    color: var(--muted);
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: var(--heading);
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 800;
    letter-spacing: -0.03em;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
}

/* ---------- Hero ---------- */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, var(--hero-a), var(--hero-b));
    border-radius: 26px;
    padding: 44px 48px;
    margin-bottom: 30px;
    min-height: 190px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: clamp(30px, 4.4vw, 52px);
    font-weight: 800 !important;
    line-height: 1.02;
    letter-spacing: -0.04em;
    margin: 0 0 14px 0;
    max-width: 640px;
}

.hero p {
    color: #E4E0FF !important;
    font-size: 16px;
    line-height: 1.55;
    max-width: 480px;
    margin: 0;
}

.hero-tiles {
    position: absolute;
    right: 40px;
    top: 50%;
    transform: translateY(-50%);
    display: flex;
    gap: 14px;
}

.hero-tile {
    width: 84px;
    height: 120px;
    border-radius: 18px;
    background: hsl(var(--h), 85%, 78%);
    opacity: 0.92;
}

.hero-tile:nth-child(odd) {
    transform: translateY(-16px);
}

.hero-tile:nth-child(even) {
    transform: translateY(16px);
}

@media (max-width: 900px) {
    .hero-tiles {
        display: none;
    }

    .hero {
        padding: 30px 26px;
    }
}

/* ---------- Product cards ---------- */

.pcard {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 12px 12px 18px 12px;
    margin-bottom: 18px;
    box-shadow: 0 6px 20px var(--shadow);
    transition: border-color 0.2s ease;
}

.pcard:hover {
    border-color: var(--primary);
}

.ptile {
    position: relative;
    height: 96px;
    border-radius: 14px;
    background: hsl(var(--h), var(--tile-s), var(--tile-l));
    margin-bottom: 14px;
    overflow: hidden;
}

.ptile::after {
    content: "";
    position: absolute;
    right: -18px;
    bottom: -26px;
    width: 92px;
    height: 92px;
    border-radius: 50%;
    background: hsl(calc(var(--h) + 24), var(--tile-s), calc(var(--tile-l) - 10%));
    opacity: 0.7;
}

.prank {
    position: absolute;
    left: 12px;
    top: 10px;
    z-index: 1;
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 800;
    font-size: 22px;
    color: hsl(var(--h), 50%, var(--tile-ink));
}

.pbody {
    padding: 0 8px;
}

.pid {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--heading);
    margin-bottom: 8px;
}

.prow {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 13px;
    color: var(--muted);
    padding: 3px 0;
}

.prow b {
    color: var(--text);
    font-weight: 600;
}

.pscore {
    display: inline-block;
    margin-top: 12px;
    padding: 5px 11px;
    border-radius: 99px;
    background: var(--card2);
    color: var(--primary);
    font-size: 12px;
    font-weight: 700;
}

/* ---------- Algorithm cards ---------- */

.acard {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 24px;
    min-height: 170px;
    box-shadow: 0 6px 20px var(--shadow);
}

.aicon {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: var(--card2);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    margin-bottom: 16px;
}

.atitle {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 19px;
    font-weight: 700;
    color: var(--heading);
    margin-bottom: 6px;
    letter-spacing: -0.02em;
}

.adesc {
    font-size: 14px;
    line-height: 1.5;
    color: var(--muted);
}

.section-caption {
    color: var(--muted);
    font-size: 15px;
    margin: -4px 0 22px 0;
}

.site-footer {
    text-align: center;
    padding: 14px;
    font-size: 13px;
    color: var(--muted);
}

.site-footer b {
    color: var(--primary);
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 15px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. CACHED RESOURCE LOADERS
# =========================================================

@st.cache_resource
def load_array(filename):

    return np.load(
        os.path.join(MODEL_DIR, filename),
        mmap_mode="r"
    )


@st.cache_resource
def load_matrix(filename):

    return load_npz(
        os.path.join(MODEL_DIR, filename)
    )


@st.cache_resource
def load_model(filename):

    return joblib.load(
        os.path.join(MODEL_DIR, filename)
    )


@st.cache_resource
def load_item_user_matrix():

    return load_matrix(
        "user_item_matrix.npz"
    ).T.tocsr()


@st.cache_data
def load_catalog():

    return pd.read_csv(
        os.path.join(DATA_DIR, "product_catalog.csv")
    )


@st.cache_data
def load_metrics():

    return pd.read_csv(
        os.path.join(MODEL_DIR, "recommendation_evaluation_metrics.csv")
    )


# =========================================================
# 5. LIGHTWEIGHT INITIAL DATA
# =========================================================

# Only customer IDs are loaded at startup.

active_user_ids = load_array("active_user_ids.npy")


@st.cache_resource
def load_product_ids():

    return load_array("product_ids.npy")


@st.cache_resource
def get_product_index():

    ids = load_product_ids()

    return {
        int(pid): index
        for index, pid in enumerate(ids)
    }


@st.cache_resource
def get_user_index_map():

    ids = load_array("user_ids.npy")

    return {
        int(uid): index
        for index, uid in enumerate(ids)
    }


def get_user_index(user_id):

    return get_user_index_map().get(int(user_id))


# =========================================================
# 6. PRODUCT DETAILS
# =========================================================

def add_product_details(data):

    if data.empty:
        return data.copy()

    catalog = load_catalog()

    data = data.copy()

    data["Product ID"] = data["Product ID"].astype(int)

    data = data.merge(
        catalog,
        left_on="Product ID",
        right_on="product_id",
        how="left"
    )

    data["Category ID"] = (
        data["category_id"].fillna("Unavailable")
    )

    data["Parent Category ID"] = (
        data["parent_category_id"].fillna("Unavailable")
    )

    return data.drop(
        columns=[
            "product_id",
            "category_id",
            "parent_category_id",
            "properties_available"
        ],
        errors="ignore"
    )


# =========================================================
# 7. PRODUCT CARD DISPLAY
# =========================================================

def display_products(data, columns=3):

    if data.empty:

        st.info("No products available for this selection.")

        return

    detailed_data = add_product_details(data)

    card_columns = st.columns(columns)

    for index, (_, product) in enumerate(
        detailed_data.iterrows()
    ):

        with card_columns[index % columns]:

            product_id = html.escape(
                str(product["Product ID"])
            )

            category = html.escape(
                str(product.get("Category ID", "Unavailable"))
            )

            parent = html.escape(
                str(product.get("Parent Category ID", "Unavailable"))
            )

            hue = (int(product["Product ID"]) * 47) % 360

            score = ""

            if "Score" in product.index:

                score = f"""
                <div class="pscore">
                    Recommendation Score: {product["Score"]:.4f}
                </div>
                """

            elif "Popularity Score" in product.index:

                score = f"""
                <div class="pscore">
                    Popularity: {product["Popularity Score"]:.2f}
                </div>
                """

            elif "Interaction Score" in product.index:

                score = f"""
                <div class="pscore">
                    Interaction Score: {product["Interaction Score"]}
                </div>
                """

            st.html(f"""
            <div class="pcard" style="--h:{hue};">

                <div class="ptile">
                    <div class="prank">{index + 1}</div>
                </div>

                <div class="pbody">

                    <div class="pid">
                        Product #{product_id}
                    </div>

                    <div class="prow">
                        <span>Category</span><b>{category}</b>
                    </div>

                    <div class="prow">
                        <span>Parent Category</span><b>{parent}</b>
                    </div>

                    {score}

                </div>

            </div>
            """)


# =========================================================
# 8. USER-BASED RECOMMENDATIONS
# =========================================================

@st.cache_data(show_spinner=False)
def user_recommend(user_id, n):

    matrix = load_matrix("user_knn_matrix.npz")

    model = load_model("user_knn_model.pkl")

    product_ids = load_product_ids()

    positions = np.where(
        active_user_ids == user_id
    )[0]

    if len(positions) == 0:

        return pd.DataFrame(
            columns=["Product ID", "Score"]
        )

    index = int(positions[0])

    distances, indices = model.kneighbors(
        matrix[index],
        n_neighbors=min(6, matrix.shape[0])
    )

    scores = {}

    for distance, neighbor in zip(
        distances[0][1:],
        indices[0][1:]
    ):

        similarity = 1 - distance

        products = matrix[neighbor].toarray().flatten()

        for product_idx in np.where(products > 0)[0]:

            product_id = int(product_ids[product_idx])

            scores[product_id] = (
                scores.get(product_id, 0)
                + similarity * products[product_idx]
            )

    seen = set(matrix[index].indices)

    product_index = get_product_index()

    recommendations = [
        (pid, score)
        for pid, score in scores.items()
        if pid in product_index
        and product_index[pid] not in seen
    ]

    recommendations.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return pd.DataFrame(
        recommendations[:n],
        columns=["Product ID", "Score"]
    )


# =========================================================
# 9. ITEM-BASED RECOMMENDATIONS
# =========================================================

@st.cache_data(show_spinner=False)
def item_recommend(user_id, n):

    matrix = load_matrix("user_item_matrix.npz")

    item_matrix = load_item_user_matrix()

    model = load_model("item_knn_model.pkl")

    product_ids = load_product_ids()

    index = get_user_index(user_id)

    if index is None:

        return pd.DataFrame(
            columns=["Product ID", "Score"]
        )

    user_row = matrix[index]

    seen_indices = user_row.indices

    seen_scores = user_row.data

    scores = {}

    strongest = np.argsort(seen_scores)[-5:]

    for position in strongest:

        seed_index = seen_indices[position]

        distances, indices = model.kneighbors(
            item_matrix[seed_index],
            n_neighbors=6
        )

        for distance, product_idx in zip(
            distances[0][1:],
            indices[0][1:]
        ):

            product_id = int(product_ids[product_idx])

            scores[product_id] = (
                scores.get(product_id, 0)
                + (1 - distance) * seen_scores[position]
            )

    seen = set(seen_indices)

    product_index = get_product_index()

    recommendations = [
        (pid, score)
        for pid, score in scores.items()
        if pid in product_index
        and product_index[pid] not in seen
    ]

    recommendations.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return pd.DataFrame(
        recommendations[:n],
        columns=["Product ID", "Score"]
    )


# =========================================================
# 10. HYBRID RECOMMENDATIONS
# =========================================================

@st.cache_data(show_spinner=False)
def hybrid_recommend(user_id, n):

    user_results = user_recommend(user_id, 10)

    item_results = item_recommend(user_id, 10)

    scores = {}

    for rank, pid in enumerate(
        user_results["Product ID"], 1
    ):

        scores[pid] = (
            scores.get(pid, 0) + 1 / (60 + rank)
        )

    for rank, pid in enumerate(
        item_results["Product ID"], 1
    ):

        scores[pid] = (
            scores.get(pid, 0) + 1 / (60 + rank)
        )

    results = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return pd.DataFrame(
        results[:n],
        columns=["Product ID", "Score"]
    )


# =========================================================
# 11. POPULAR PRODUCTS
# =========================================================

@st.cache_data(show_spinner=False)
def popular_products(n):

    matrix = load_matrix("user_item_matrix.npz")

    product_ids = load_product_ids()

    popularity = np.asarray(
        matrix.sum(axis=0)
    ).flatten()

    top_indices = np.argsort(
        popularity
    )[::-1][:n]

    return pd.DataFrame({
        "Product ID": product_ids[top_indices],
        "Popularity Score": popularity[top_indices]
    })


# =========================================================
# 12. CUSTOMER HISTORY
# =========================================================

@st.cache_data(show_spinner=False)
def customer_history(user_id):

    matrix = load_matrix("user_item_matrix.npz")

    product_ids = load_product_ids()

    index = get_user_index(user_id)

    if index is None:

        return pd.DataFrame(
            columns=["Product ID", "Interaction Score"]
        )

    row = matrix[index]

    history = pd.DataFrame({
        "Product ID": product_ids[row.indices],
        "Interaction Score": row.data
    })

    return history.sort_values(
        "Interaction Score",
        ascending=False
    )


# =========================================================
# 13. SIDEBAR BRANDING
# =========================================================

st.sidebar.html("""
<div class="brand">

    <div class="brand-mark">R</div>

    <div>
        <div class="brand-name">Recommerce</div>
        <div class="brand-sub">Smart shopping engine</div>
    </div>

</div>
""")


# =========================================================
# 14. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Dashboard Overview",
        "Personalized Recommendations",
        "Item-Based Recommendations",
        "Hybrid Recommendations",
        "Popular Products",
        "Customer History",
        "Model Performance"
    ],
    label_visibility="collapsed"
)

needs_customer = page in [
    "Personalized Recommendations",
    "Item-Based Recommendations",
    "Hybrid Recommendations",
    "Customer History"
]

if needs_customer:

    st.sidebar.divider()

    st.sidebar.markdown("### Customer Profile")

    user_id = st.sidebar.selectbox(
        "Select Customer",
        sorted(active_user_ids.tolist())
    )

    n = st.sidebar.slider(
        "Number of Products",
        min_value=5,
        max_value=20,
        value=10
    )

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Collaborative Filtering"
)

st.sidebar.caption(
    "Retailrocket Dataset"
)


# =========================================================
# 15. HERO SECTION
# =========================================================

st.html("""
<div class="hero">

    <h1>Discover what you love.</h1>

    <p>
        Personalized product discovery powered by
        intelligent recommendation algorithms.
    </p>

    <div class="hero-tiles">
        <div class="hero-tile" style="--h:48;"></div>
        <div class="hero-tile" style="--h:330;"></div>
        <div class="hero-tile" style="--h:170;"></div>
        <div class="hero-tile" style="--h:262;"></div>
    </div>

</div>
""")


# =========================================================
# 16. DASHBOARD OVERVIEW
# =========================================================

if page == "Dashboard Overview":

    st.subheader("Dashboard Overview")

    st.html("""
    <div class="section-caption">
        Your recommendation engine at a glance.
    </div>
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        "1,407,580"
    )

    col2.metric(
        "Total Products",
        "235,061"
    )

    col3.metric(
        "Recommendation Models",
        "3"
    )

    st.divider()

    st.subheader("Recommendation Algorithms")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.html("""
        <div class="acard">
            <div class="aicon">👥</div>
            <div class="atitle">User-Based CF</div>
            <div class="adesc">
                Finds customers with similar interaction patterns.
            </div>
        </div>
        """)

    with col2:

        st.html("""
        <div class="acard">
            <div class="aicon">📦</div>
            <div class="atitle">Item-Based CF</div>
            <div class="adesc">
                Finds products similar to previously interacted items.
            </div>
        </div>
        """)

    with col3:

        st.html("""
        <div class="acard">
            <div class="aicon">🔀</div>
            <div class="atitle">Hybrid CF</div>
            <div class="adesc">
                Combines user-based and item-based recommendations.
            </div>
        </div>
        """)

    st.divider()

    st.subheader("Explore the Dashboard")

    st.write(
        "Explore personalized recommendations, popular products, "
        "customer history and recommendation model evaluation."
    )


# =========================================================
# 17. PERSONALIZED RECOMMENDATIONS
# =========================================================

elif page == "Personalized Recommendations":

    st.subheader("Personalized Recommendations")

    st.html("""
    <div class="section-caption">
        Products recommended based on similar customers.
    </div>
    """)

    st.metric(
        "Selected Customer",
        str(user_id)
    )

    with st.spinner("Finding personalized products..."):

        results = user_recommend(user_id, n)

    display_products(results)


# =========================================================
# 18. ITEM-BASED RECOMMENDATIONS
# =========================================================

elif page == "Item-Based Recommendations":

    st.subheader("Similar Product Recommendations")

    st.html("""
    <div class="section-caption">
        Discover products related to previous interactions.
    </div>
    """)

    with st.spinner("Finding similar products..."):

        results = item_recommend(user_id, n)

    display_products(results)


# =========================================================
# 19. HYBRID RECOMMENDATIONS
# =========================================================

elif page == "Hybrid Recommendations":

    st.subheader("Hybrid Recommendations")

    st.html("""
    <div class="section-caption">
        Combined recommendations using reciprocal rank fusion.
    </div>
    """)

    with st.spinner("Combining recommendation algorithms..."):

        results = hybrid_recommend(user_id, n)

    display_products(results)


# =========================================================
# 20. POPULAR PRODUCTS
# =========================================================

elif page == "Popular Products":

    st.subheader("Popular Products")

    st.html("""
    <div class="section-caption">
        Products ranked by accumulated interaction scores.
    </div>
    """)

    n = st.slider(
        "Number of Products",
        5,
        20,
        10
    )

    with st.spinner("Loading popular products..."):

        results = popular_products(n)

    display_products(results)


# =========================================================
# 21. CUSTOMER HISTORY
# =========================================================

elif page == "Customer History":

    st.subheader("Customer Interaction History")

    st.html("""
    <div class="section-caption">
        Previously viewed, added to cart or purchased products.
    </div>
    """)

    with st.spinner("Loading customer history..."):

        results = customer_history(user_id)

    if not results.empty:

        st.metric(
            "Total Interacted Products",
            len(results)
        )

        display_products(results)

    else:

        st.info("No customer history found.")


# =========================================================
# 22. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.subheader("Recommendation Model Performance")

    st.html("""
    <div class="section-caption">
        Evaluation metrics from the held-out test interactions.
    </div>
    """)

    metrics = load_metrics()

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    metric_columns = [
        col for col in [
            "Precision@10",
            "Recall@10",
            "F1@10",
            "MAP@10",
            "NDCG@10"
        ]
        if col in metrics.columns
    ]

    if metric_columns:

        chart_data = metrics.melt(
            id_vars=metrics.columns[0],
            value_vars=metric_columns,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_data,
            x="Metric",
            y="Score",
            color=metrics.columns[0],
            barmode="group",
            title="Recommendation Algorithm Comparison",
            template="plotly_dark",
            color_discrete_sequence=[
                COLORS["primary"],
                "#FF5C8A",
                COLORS["accent"],
                "#16B6A0"
            ]
        )

        fig.update_layout(
            paper_bgcolor=COLORS["card"],
            plot_bgcolor=COLORS["card"],
            font=dict(
                family="Manrope",
                color=COLORS["heading"]
            ),
            legend_title_text="Algorithm",
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            )
        )

        fig.update_xaxes(
            gridcolor=COLORS["border"]
        )

        fig.update_yaxes(
            gridcolor=COLORS["border"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =========================================================
# 23. FOOTER
# =========================================================

st.divider()

st.html("""
<div class="site-footer">

    <b>Recommerce</b>

    <br>

    Personalized e-commerce recommendation engine, built with
    Python, Streamlit and collaborative filtering.

</div>
""")