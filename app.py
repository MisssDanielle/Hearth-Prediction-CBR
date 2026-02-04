import streamlit as st
import pandas as pd
import numpy as np
import base64
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, 
    RocCurveDisplay, 
    PrecisionRecallDisplay,
    precision_score, 
    recall_score,
    f1_score,
    classification_report
)
import plotly.express as px


# Definition de l'apparence et le compertement de l'onglet de navigation avant le chargement du contenu 

st.set_page_config(
    page_title="CBR Heart Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Insetion de l'image en fond d'ecran

def apply_background():
    """Applique l'image de fond"""
    background_image_path = "image1.jpg"
    try:
        with open(background_image_path, "rb") as f:
            img_data = f.read()
        page_bg_img = f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(255,255,255,0.75), rgba(255,255,255,0.75)), 
                              url("data:image/png;base64,{base64.b64encode(img_data).decode()}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>"""
        st.markdown(page_bg_img, unsafe_allow_html=True)
    except Exception:
        pass

# Etape de Pre-traitement des données

def load_and_clean_data(uploaded_file):
    """Charge et nettoie les données"""
    try:
        data = pd.read_csv(uploaded_file, sep=None, engine='python')
        data.columns = data.columns.str.strip()
        
        if 'Heart_Disease' not in data.columns:
            return None, "❌ La colonne 'Heart_Disease' est manquante dans le fichier."
        
        # Nettoyage
        data.fillna(data.median(numeric_only=True), inplace=True)
        data.drop_duplicates(inplace=True)
        
        return data, None
    except Exception as e:
        return None, f"❌ Erreur lors du chargement : {str(e)}"

# Effectuer la separation des données en test et train et gardé le resultat de cette separation si la base de donné ne change pas
@st.cache_data
def split_data(dataframe):
    """Sépare les données en train/test"""
    y = dataframe['Heart_Disease']
    X = dataframe.drop('Heart_Disease', axis=1)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def train_model(classifier_name, params, X_train, X_test, y_train, y_test):
    """Entraîne le modèle sélectionné"""
    
    # Sélection du modèle
    if classifier_name == "k-NN (CBR)":
        model = KNeighborsClassifier(
            n_neighbors=params['n_neighbors'],
            metric=params['metric']   #mesure de similarité
            
        )
    elif classifier_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=params['n_estimators'],   #nombre de branches
            max_depth=params['max_depth'],   # la profondeur
            random_state=42
        )
    elif classifier_name == "SVM":
        model = SVC(
            C=params['C'],   #Le paramètre de régularisation, evite le sur-apprentissage
            kernel=params['kernel'],   #Le noyau permet de projeter ces données dans un espace en 3D (ou plus) pour qu'elles deviennent séparables par un plan.
            probability=True,   # Calcule le score de confiance
            random_state=42
        )
    elif classifier_name == "Logistic Regression":
        model = LogisticRegression(
            C=params['C'],   # Régularisation de l'importance des attributs
            max_iter=params['max_iter'],  #est le nombre maximum de tentatives que l'ordinateur s'autorise pour trouver la ligne de séparation parfaite.
            random_state=42
        )
    elif classifier_name == "Decision Tree":
        model = DecisionTreeClassifier(
            criterion=params['criterion'], #gini: Mesure l'impureté, entropy:Mesure le désordre
            max_depth=params['max_depth'],
            random_state=42
        )
    
    # Entraînement
    model.fit(X_train, y_train)
    
    # Prédictions
    y_pred = model.predict(X_test)
    
    # Calcul des métriques
    results = {
        'model': model,
        'accuracy': model.score(X_test, y_test),
        'precision': precision_score(y_test, y_pred, pos_label='Presence'),
        'recall': recall_score(y_test, y_pred, pos_label='Presence'),
        'f1_score': f1_score(y_test, y_pred, pos_label='Presence'),
        'classification_report': classification_report(y_test, y_pred)
    }
    
    return results

def plot_performance(model, X_test, y_test, graphs):
    """Affiche les graphiques de performance"""
    
    if "Confusion Matrix" in graphs:
        st.subheader("🎯 Matrice de Confusion")
        fig, ax = plt.subplots(figsize=(8, 6))
        ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test,
            display_labels=['Absence', 'Presence'],
            cmap='Blues', ax=ax
        )
        st.pyplot(fig)
    
    if "ROC Curve" in graphs:
        st.subheader("📈 Courbe ROC")
        fig, ax = plt.subplots(figsize=(8, 6))
        RocCurveDisplay.from_estimator(
            model, X_test, y_test,
            pos_label='Presence',
            ax=ax, color="#E74C3C"
        )
        ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
        st.pyplot(fig)
    
    if "Precision-Recall Curve" in graphs:
        st.subheader("🎯 Courbe Précision-Rappel")
        fig, ax = plt.subplots(figsize=(8, 6))
        PrecisionRecallDisplay.from_estimator(
            model, X_test, y_test,
            pos_label='Presence',
            ax=ax, color="#2E86C1"
        )
        st.pyplot(fig)

# PAGES DE L'APPLICATION

def page_accueil():
    """PAGE 1: Accueil avec informations"""
    
    st.markdown("""
        <h1 style='text-align: center; color: #E74C3C;'>
            ❤️ Système CBR : Santé Cardiaque
        </h1>
        <h3 style='text-align: center; color: #5D6D7E;'>
            Diagnostic Intelligent des Risques Cardiovasculaires
        </h3>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Message selon l'état
    if st.session_state.df is None:
        st.info("""
        ### 🩺 Bienvenue dans votre Assistant de Santé Cardiaque
        
         ### 🚀 **Guide de démarrage rapide**
         Suivez ces étapes pour obtenir votre diagnostic intelligent :
        **Pour commencer :**
        1. **Configuration** : 📂 Importez votre fichier CSV dans la barre latérale
        2. **Exploration** : 📊 Explorez vos données dans "Visualisation"
        3. **Intelligence** : 🤖 Lancez l'analyse dans "Analyse ML", choisisez le modèle de votre choix et réglez ces parametres
        4. **Diagnostic**: 🔮 Faite une prediction pour un nouveau patient dans "Prédiction"    
        """)
    else:
        st.success(f"✅ **{len(st.session_state.df)} cas** chargés et prêts pour l'analyse!")
        
        # Métriques rapides
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Lignes", len(st.session_state.df))
        with col2:
            st.metric("📋 Colonnes", len(st.session_state.df.columns))
        with col3:
            pos = (st.session_state.df['Heart_Disease'] == 'Presence').sum()
            st.metric("❤️ Cas Positifs", pos)
        with col4:
            neg = (st.session_state.df['Heart_Disease'] == 'Absence').sum()
            st.metric("💚 Cas Négatifs", neg)
    
    st.markdown("---")
    
    # Section informative
    st.markdown("""
        <div style="background-color: rgba(255, 255, 255, 0.6); padding: 25px; 
                    border-radius: 15px; border-left: 8px solid #E74C3C;">
            <h2 style="color: #C0392B;">❤️ Qu'est-ce qu'une Maladie Cardiaque ?</h2>
            <p style="font-size: 1.1rem; line-height: 1.8;">
                Une <b>maladie cardiaque</b> affecte le fonctionnement du cœur, 
                ce muscle vital qui pompe le sang 🩸 dans tout le corps.
            </p>
            <p style="font-size: 1.1rem;">
                💡 <b>Analogie :</b> Le cœur est une <b>pompe 🫀</b>, 
                les vaisseaux sont la <b>tuyauterie</b>. Si la pompe faiblit 
                ou les tuyaux se bouchent, tout le système est menacé.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Facteurs de risque
    st.markdown("## 🔍 Facteurs de Risque")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div style="background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%); 
                        padding: 20px; border-radius: 15px; min-height: 250px;">
                <h3 style="color: #b91d1d;">🥗 Mode de Vie</h3>
                <ul style="color: #7f1d1d; font-size: 1rem;">
                    <li>Alimentation déséquilibrée</li>
                    <li>Manque d'exercice</li>
                    <li>Tabagisme</li>
                    <li>Stress chronique</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div style="background: linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%); 
                        padding: 20px; border-radius: 15px; min-height: 250px;">
                <h3 style="color: #1e3a8a;">🧬 Facteurs Génétiques</h3>
                <ul style="color: #1e3a8a; font-size: 1rem;">
                    <li>Prédisposition héréditaire</li>
                    <li>Âge avancé</li>
                    <li>Antécédents familiaux</li>
                    <li>Diabète, hypertension</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    # Images explicatives
    st.markdown("---")
    col_img, col_txt = st.columns([1, 1])
    
    with col_img:
        if Path("image2.png").exists():
            st.image("image2.png", caption="Évolution de l'obstruction", use_container_width=True)
        st.write("")
        if Path("image3.png").exists():
            st.image("image3.png", caption="Schéma des symptômes", use_container_width=True)
    
    with col_txt:
        st.markdown("### 📖 Comprendre la Pathologie")
        st.markdown("""
        **🔬 Origine :**  
        Accumulation de graisses, hypertension, diabète, 
        aggravée par le tabac et la sédentarité.
        
        **⏱️ Évolution :**  
        S'installe progressivement et s'aggrave sans traitement.
        
        **⚠️ Symptômes :**
        - Fatigue persistante
        - Essoufflement
        - Douleurs thoraciques
        - Risque d'infarctus
        
        **💊 Prévention :**
        - Alimentation saine
        - Sport régulier
        - Suivi médical
        """)

def page_visualisation():
    """PAGE 2: Exploration des données"""
    
    st.markdown("<h1 style='text-align: center; color: #E74C3C;'>📊 Visualisation des Données</h1>",
                unsafe_allow_html=True)
    st.markdown("---")
    
    if st.session_state.df is None:
        st.warning("⚠️ Veuillez d'abord charger un fichier CSV dans la barre latérale.")
        return
    
    df = st.session_state.df
    
    # Onglets
    tab1, tab2, tab3 = st.tabs(["📋 Aperçu", "📈 Statistiques", "🎨 Graphiques"])
    
    with tab1:
        st.subheader("Vue d'ensemble")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Lignes", len(df))
        with col2:
            st.metric("Colonnes", len(df.columns))
        with col3:
            st.metric("Valeurs manquantes", df.isnull().sum().sum())
        
        st.markdown("### Premières lignes")
        st.dataframe(df.head(20), use_container_width=True, height=400)
        
        st.markdown("### Types de données")
        st.dataframe(df.dtypes.to_frame(name='Type'))
    
    with tab2:
        st.subheader("Statistiques Descriptives")
        st.dataframe(df.describe(), use_container_width=True)
        
        st.markdown("### Distribution de Heart_Disease")
        target_counts = df['Heart_Disease'].value_counts()
        
        col1, col2 = st.columns([2, 1])
        with col1:
            fig = px.pie(
                values=target_counts.values,
                names=target_counts.index,
                title="Répartition",
                color_discrete_sequence=['#2ecc71', '#e74c3c']
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            for label, count in target_counts.items():
                pct = (count / len(df)) * 100
                st.metric(label, f"{count} ({pct:.1f}%)")
    
    with tab3:
        st.subheader("Visualisations Interactives")
        
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        col1, col2 = st.columns(2)
        with col1:
            x_var = st.selectbox("Axe X", numeric_cols)
        with col2:
            y_var = st.selectbox("Axe Y", numeric_cols, index=min(1, len(numeric_cols)-1))
        
        fig = px.scatter(
            df, x=x_var, y=y_var,
            color='Heart_Disease',
            color_discrete_map={'Presence': '#e74c3c', 'Absence': '#2ecc71'}
        )
        st.plotly_chart(fig, use_container_width=True)

def page_analyse():
    """PAGE 3: Analyse ML"""
    
    st.markdown("<h1 style='text-align: center; color: #E74C3C;'>🤖 Analyse Machine Learning</h1>",
                unsafe_allow_html=True)
    st.markdown("---")
    
    if st.session_state.df is None:
        st.warning("⚠️ Chargez d'abord un dataset.")
        return
    
    df = st.session_state.df
    X_train, X_test, y_train, y_test = split_data(df)
    
    # Configuration dans la sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Configuration du Modèle")
    
    classifier = st.sidebar.selectbox(
        "Algorithme",
        ["k-NN (CBR)", "Random Forest", "SVM", "Logistic Regression", "Decision Tree"]
    )
    
    params = {}
    
    if classifier == "k-NN (CBR)":
        params['n_neighbors'] = st.sidebar.slider("K voisins", 1, 15, 5)
        params['metric'] = st.sidebar.selectbox("Distance", ["euclidean", "manhattan"])
    
    elif classifier == "Random Forest":
        params['n_estimators'] = st.sidebar.number_input("Arbres", 100, 1000, 300, 50)
        params['max_depth'] = st.sidebar.slider("Profondeur", 1, 30, 10)
    
    elif classifier == "SVM":
        params['C'] = st.sidebar.number_input("C", 0.01, 10.0, 1.0)
        params['kernel'] = st.sidebar.selectbox("Noyau", ["linear", "rbf", "poly"])
    
    elif classifier == "Logistic Regression":
        params['C'] = st.sidebar.number_input("C", 0.01, 10.0, 1.0)
        params['max_iter'] = st.sidebar.slider("Itérations", 100, 500, 200)
    
    elif classifier == "Decision Tree":
        params['criterion'] = st.sidebar.selectbox("Critère", ["gini", "entropy"])
        params['max_depth'] = st.sidebar.slider("Profondeur", 1, 30, 5)
    
    st.sidebar.markdown("---")
    graphs = st.sidebar.multiselect(
        "Graphiques",
        ["Confusion Matrix", "ROC Curve", "Precision-Recall Curve"],
        default=["Confusion Matrix"]
    )
    
    if st.sidebar.button("🚀 Lancer l'Analyse", type="primary", use_container_width=True):
        with st.spinner(f"Entraînement de {classifier}..."):
            results = train_model(classifier, params, X_train, X_test, y_train, y_test)
            st.session_state.results = results
            st.balloons()
            st.success("✅ Analyse terminée!")
    
            # Affichage des résultats
        if 'results' in st.session_state and st.session_state.results is not None:
            res = st.session_state.results
            
            st.markdown("## 📊 Résultats")
            
            col1, col2, col3, col4 = st.columns(4)
            # On ajoute une sécurité supplémentaire pour chaque clé
            with col1:
                st.metric("🎯 Accuracy", f"{res.get('accuracy', 0):.1%}")
            with col2:
                st.metric("✨ Precision", f"{res.get('precision', 0):.1%}")
            with col3:
                st.metric("🔍 Recall", f"{res.get('recall', 0):.1%}")
            with col4:
                st.metric("📈 F1-Score", f"{res.get('f1_score', 0):.1%}")
            
            st.markdown("---")
        else:
            # Optionnel : Message si l'analyse n'est pas encore faite
            st.info("💡 Les résultats d'analyse s'afficheront ici après avoir cliqué sur 'Lancer l'analyse'.")
        
        if graphs:
            plot_performance(res['model'], X_test, y_test, graphs)
        
        with st.expander("📋 Rapport Détaillé"):
            st.text(res['classification_report'])

##Fontion d'exportation des resultat

from datetime import datetime
import json
from io import BytesIO
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT


# FONCTIONS D'EXPORT

def generer_pdf_prediction(patient_data, prediction, proba=None, model_name="Modèle ML"):
    """Génère un PDF professionnel du rapport de prédiction"""
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, 
                           rightMargin=72, leftMargin=72,
                           topMargin=72, bottomMargin=18)
    
    # Conteneur pour les éléments
    elements = []
    
    # Styles
    styles = getSampleStyleSheet()
    
    # Style personnalisé pour le titre
    style_titre = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#E74C3C'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    style_sous_titre = ParagraphStyle(
        'CustomSubTitle',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#34495E'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    style_normal = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=11,
        spaceAfter=6,
        fontName='Helvetica'
    )
    
    #  EN-TÊTE 
    elements.append(Paragraph("❤️ RAPPORT DE PRÉDICTION CARDIAQUE", style_titre))
    elements.append(Paragraph("Système d'Aide au Diagnostic", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))
    
    # Date et heure
    date_rapport = datetime.now().strftime("%d/%m/%Y à %H:%M:%S")
    elements.append(Paragraph(f"<b>Date du rapport :</b> {date_rapport}", style_normal))
    elements.append(Paragraph(f"<b>Algorithme utilisé :</b> {model_name}", style_normal))
    elements.append(Spacer(1, 0.3*inch))
    
    # LIGNE DE SÉPARATION 
    elements.append(Paragraph("═" * 80, style_normal))
    elements.append(Spacer(1, 0.2*inch))
    
    #  INFORMATIONS DU PATIENT
    elements.append(Paragraph("📋 INFORMATIONS DU PATIENT", style_sous_titre))
    
    # Tableau des données patient
    data_patient = [
        ['Paramètre', 'Valeur', 'Paramètre', 'Valeur'],
        ['Âge', f"{patient_data['age']} ans", 'Sexe', patient_data['sexe']],
        ['Type de Douleur', patient_data['douleur_type'], 'Pression Artérielle', f"{patient_data['bp']} mmHg"],
        ['Cholestérol', f"{patient_data['cholesterol']} mg/dL", 'Glycémie >120', patient_data['fbs']],
        ['ECG', patient_data['ecg'], 'FC Max', f"{patient_data['max_hr']} bpm"],
        ['Angine à l\'effort', patient_data['angine'], 'Dépression ST', f"{patient_data['st_dep']} mm"],
        ['Pente ST', patient_data['slope'], 'Vaisseaux', patient_data['vaisseaux']],
        ['Test Thallium', patient_data['thallium'], '', '']
    ]
    
    table_patient = Table(data_patient, colWidths=[2.5*inch, 1.5*inch, 2.5*inch, 1.5*inch])
    table_patient.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498DB')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (2, 1), (2, -1), 'Helvetica-Bold'),
    ]))
    
    elements.append(table_patient)
    elements.append(Spacer(1, 0.3*inch))
    
    # RÉSULTAT DE LA PRÉDICTION 
    elements.append(Paragraph("═" * 80, style_normal))
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph("🔮 RÉSULTAT DE L'ANALYSE", style_sous_titre))
    
    # Diagnostic principal
    if prediction == 'Presence':
        color_diagnostic = colors.HexColor('#E74C3C')
        texte_diagnostic = "⚠️ PRÉSENCE DE MALADIE CARDIAQUE DÉTECTÉE"
        interpretation = """
        <b>Interprétation :</b> Le modèle d'intelligence artificielle a détecté des indicateurs 
        significatifs suggérant la présence d'une maladie cardiaque. Cette prédiction est basée 
        sur l'analyse statistique des paramètres médicaux fournis.
        """
    else:
        color_diagnostic = colors.HexColor('#27AE60')
        texte_diagnostic = "✅ ABSENCE DE MALADIE CARDIAQUE"
        interpretation = """
        <b>Interprétation :</b> Le modèle d'intelligence artificielle n'a pas détecté d'indicateurs 
        significatifs de maladie cardiaque. Les paramètres analysés se situent dans des plages 
        compatibles avec un profil cardiaque sain.
        """
    
    # Boîte de diagnostic
    data_diagnostic = [[texte_diagnostic]]
    table_diagnostic = Table(data_diagnostic, colWidths=[6.5*inch])
    table_diagnostic.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), color_diagnostic),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 16),
        ('TOPPADDING', (0, 0), (-1, -1), 20),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 20),
    ]))
    
    elements.append(table_diagnostic)
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph(interpretation, style_normal))
    elements.append(Spacer(1, 0.2*inch))
    
    # Probabilités (si disponibles)
    if proba is not None:
        elements.append(Paragraph("<b>Probabilités calculées :</b>", style_normal))
        data_proba = [
            ['Diagnostic', 'Probabilité', 'Pourcentage'],
            ['Absence de maladie', f"{proba[0]:.4f}", f"{proba[0]*100:.1f}%"],
            ['Présence de maladie', f"{proba[1]:.4f}", f"{proba[1]*100:.1f}%"]
        ]
        
        table_proba = Table(data_proba, colWidths=[2.5*inch, 2*inch, 2*inch])
        table_proba.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495E')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#D5F4E6')),
            ('BACKGROUND', (0, 2), (-1, 2), colors.HexColor('#FADBD8')),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        
        elements.append(table_proba)
        elements.append(Spacer(1, 0.3*inch))
    
    # RECOMMANDATIONS 
    elements.append(Paragraph("═" * 80, style_normal))
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph("💊 RECOMMANDATIONS MÉDICALES", style_sous_titre))
    
    if prediction == 'Presence':
        recommandations = """
        <b>⚠️ ACTIONS URGENTES RECOMMANDÉES :</b><br/>
        <br/>
        1. 🏥 <b>Consultation cardiologique immédiate</b><br/>
        &nbsp;&nbsp;&nbsp;Prenez rendez-vous avec un cardiologue dans les plus brefs délais.<br/>
        <br/>
        2. 📋 <b>Examens complémentaires à réaliser :</b><br/>
        &nbsp;&nbsp;&nbsp;• Électrocardiogramme (ECG) de repos et d'effort<br/>
        &nbsp;&nbsp;&nbsp;• Échographie cardiaque (échocardiographie)<br/>
        &nbsp;&nbsp;&nbsp;• Tests sanguins complets (troponines, BNP)<br/>
        &nbsp;&nbsp;&nbsp;• Coronarographie si nécessaire<br/>
        <br/>
        3. 💊 <b>Suivi médical rapproché</b><br/>
        &nbsp;&nbsp;&nbsp;Surveillance régulière de la pression artérielle et du rythme cardiaque.<br/>
        <br/>
        4. 🚭 <b>Modifications du mode de vie :</b><br/>
        &nbsp;&nbsp;&nbsp;• Arrêt immédiat du tabac<br/>
        &nbsp;&nbsp;&nbsp;• Régime alimentaire pauvre en sel et graisses saturées<br/>
        &nbsp;&nbsp;&nbsp;• Activité physique modérée et supervisée<br/>
        &nbsp;&nbsp;&nbsp;• Gestion du stress<br/>
        <br/>
        <b>⚠️ AVERTISSEMENT :</b> Cette prédiction est un outil d'aide à la décision. 
        Seul un professionnel de santé qualifié peut établir un diagnostic définitif.
        """
    else:
        recommandations = """
        <b>✅ RECOMMANDATIONS PRÉVENTIVES :</b><br/>
        <br/>
        1. ✅ <b>Maintenir les bonnes habitudes actuelles</b><br/>
        &nbsp;&nbsp;&nbsp;Continuez votre mode de vie sain.<br/>
        <br/>
        2. 🏃 <b>Activité physique régulière</b><br/>
        &nbsp;&nbsp;&nbsp;• Minimum 30 minutes par jour, 5 jours par semaine<br/>
        &nbsp;&nbsp;&nbsp;• Privilégiez la marche, le vélo, la natation<br/>
        <br/>
        3. 🥗 <b>Alimentation équilibrée</b><br/>
        &nbsp;&nbsp;&nbsp;• Fruits et légumes quotidiens<br/>
        &nbsp;&nbsp;&nbsp;• Poissons gras (oméga-3)<br/>
        &nbsp;&nbsp;&nbsp;• Limiter sel, sucre et graisses saturées<br/>
        <br/>
        4. 🩺 <b>Contrôles préventifs annuels</b><br/>
        &nbsp;&nbsp;&nbsp;Bilan de santé complet une fois par an.<br/>
        <br/>
        5. 😌 <b>Gestion du stress</b><br/>
        &nbsp;&nbsp;&nbsp;Relaxation, méditation, sommeil suffisant (7-8h).<br/>
        <br/>
        <b>💡 Note :</b> Bien que les résultats soient favorables, consultez un médecin 
        en cas de symptômes inhabituels.
        """
    
    elements.append(Paragraph(recommandations, style_normal))
    elements.append(Spacer(1, 0.3*inch))
    
    #  MENTIONS LÉGALES 
    elements.append(Paragraph("═" * 80, style_normal))
    elements.append(Spacer(1, 0.2*inch))
    
    mentions = """
    <b>⚖️ MENTIONS LÉGALES ET LIMITATIONS</b><br/>
    <br/>
    Ce rapport est généré par un système d'intelligence artificielle à des fins d'aide à la décision 
    médicale uniquement. Il ne remplace en aucun cas l'avis d'un professionnel de santé qualifié.<br/>
    <br/>
    <b>Limitations :</b><br/>
    • La prédiction repose sur un modèle statistique entraîné sur des données historiques<br/>
    • La précision dépend de la qualité et de l'exhaustivité des données fournies<br/>
    • Des facteurs individuels non pris en compte peuvent influencer le diagnostic réel<br/>
    <br/>
    <b>Responsabilité :</b> L'utilisateur et le professionnel de santé sont seuls responsables 
    des décisions cliniques prises sur la base de ce rapport.<br/>
    <br/>
    <i>Document généré automatiquement - Confidential Medical Report</i>
    """
    
    elements.append(Paragraph(mentions, ParagraphStyle(
        'Mentions',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.HexColor('#7F8C8D'),
        spaceAfter=6
    )))
    
    # ===== PIED DE PAGE =====
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph("─" * 80, style_normal))
    elements.append(Paragraph(
        "© 2026 - Heart Prediction System | NGOYONG KOGNI DANIELLE",
        ParagraphStyle('Footer', parent=styles['Normal'], fontSize=9, alignment=TA_CENTER)
    ))
    
    # Construire le PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer


def generer_csv_prediction(patient_data, prediction, proba=None):
    """Génère un CSV des résultats de prédiction"""
    
    # Créer le dictionnaire des données
    data = {
        'Date': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        'Age': [patient_data['age']],
        'Sexe': [patient_data['sexe']],
        'Type_Douleur': [patient_data['douleur_type']],
        'Pression_Arterielle': [patient_data['bp']],
        'Cholesterol': [patient_data['cholesterol']],
        'Glycemie_Jeun': [patient_data['fbs']],
        'ECG': [patient_data['ecg']],
        'FC_Max': [patient_data['max_hr']],
        'Angine_Effort': [patient_data['angine']],
        'Depression_ST': [patient_data['st_dep']],
        'Pente_ST': [patient_data['slope']],
        'Vaisseaux': [patient_data['vaisseaux']],
        'Thallium': [patient_data['thallium']],
        'Prediction': [prediction]
    }
    
    if proba is not None:
        data['Proba_Absence'] = [proba[0]]
        data['Proba_Presence'] = [proba[1]]
    
    df_export = pd.DataFrame(data)
    return df_export.to_csv(index=False).encode('utf-8')


def generer_json_prediction(patient_data, prediction, proba=None, model_name="Modèle ML"):
    """Génère un JSON des résultats de prédiction"""
    
    result = {
        "rapport": {
            "date": datetime.now().isoformat(),
            "modele": model_name,
            "version": "1.0"
        },
        "patient": patient_data,
        "resultats": {
            "prediction": prediction,
            "diagnostic": "Présence de maladie cardiaque" if prediction == 'Presence' else "Absence de maladie cardiaque"
        }
    }
    
    if proba is not None:
        result["resultats"]["probabilites"] = {
            "absence": float(proba[0]),
            "presence": float(proba[1]),
            "absence_pct": f"{proba[0]*100:.2f}%",
            "presence_pct": f"{proba[1]*100:.2f}%"
        }
    
    return json.dumps(result, indent=2, ensure_ascii=False).encode('utf-8')

def page_prediction():
    """PAGE 4: Prédiction pour un nouveau patient"""
    
    st.markdown("<h1 style='text-align: center; color: #E74C3C;'>🔮 Prédiction Individuelle</h1>",
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Vérifications préalables
    if st.session_state.df is None:
        st.warning("⚠️ Chargez d'abord un dataset dans la barre latérale.")
        return
    
    if 'results' not in st.session_state or st.session_state.results is None:
        st.warning("⚠️ Entraînez d'abord un modèle dans la page 'Analyse ML'.")
        st.info("💡 Allez dans **🤖 Analyse ML** → Configurez un algorithme → Cliquez sur 'Lancer l'Analyse'")
        return
    
    df = st.session_state.df
    model = st.session_state.results['model']
    
    st.success("✅ Modèle prêt pour la prédiction!")
    
    # ===== FORMULAIRE DE SAISIE =====
    st.markdown("## 👤 Informations du Patient")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Données Démographiques")
        
        age = st.number_input(
            "🎂 Âge (années)", 
            min_value=1, max_value=120, value=50, step=1,
            help="Âge du patient en années"
        )
        
        sexe = st.selectbox(
            "👤 Sexe", 
            options=[("Femme", 0), ("Homme", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        douleur_type = st.selectbox(
            "💔 Type de Douleur Thoracique",
            options=[
                ("Type 1 - Angine typique", 1),
                ("Type 2 - Angine atypique", 2),
                ("Type 3 - Douleur non angineuse", 3),
                ("Type 4 - Asymptomatique", 4)
            ],
            format_func=lambda x: x[0]
        )[1]
        
        bp = st.number_input(
            "🩺 Pression Artérielle (mmHg)", 
            min_value=50, max_value=250, value=120, step=1,
            help="Pression artérielle au repos"
        )
        
        cholesterol = st.number_input(
            "🧪 Cholestérol (mg/dL)", 
            min_value=100, max_value=600, value=200, step=1,
            help="Cholestérol sérique"
        )
        
        fbs = st.selectbox(
            "🍬 Glycémie à jeun > 120 mg/dL",
            options=[("Non", 0), ("Oui", 1)],
            format_func=lambda x: x[0]
        )[1]
    
    with col2:
        st.markdown("### 🏥 Examens Médicaux")
        
        ecg = st.selectbox(
            "📊 Résultat ECG au repos",
            options=[
                ("Normal", 0),
                ("Anomalie ST-T", 1),
                ("Hypertrophie ventriculaire", 2)
            ],
            format_func=lambda x: x[0]
        )[1]
        
        max_hr = st.number_input(
            "❤️ Fréquence Cardiaque Max (bpm)", 
            min_value=50, max_value=220, value=150, step=1,
            help="Fréquence cardiaque maximale atteinte"
        )
        
        angine = st.selectbox(
            "🏃 Angine induite par l'exercice",
            options=[("Non", 0), ("Oui", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        st_dep = st.number_input(
            "📉 Dépression ST (mm)", 
            min_value=0.0, max_value=10.0, value=0.0, step=0.1,
            help="Dépression ST induite par l'exercice"
        )
        
        slope = st.selectbox(
            "📈 Pente du Segment ST",
            options=[
                ("Pente ascendante", 1),
                ("Pente plate", 2),
                ("Pente descendante", 3)
            ],
            format_func=lambda x: x[0]
        )[1]
        
        vaisseaux = st.selectbox(
            "🫀 Nombre de Vaisseaux Colorés",
            options=[0, 1, 2, 3],
            help="Nombre de vaisseaux principaux colorés par fluoroscopie"
        )
        
        thallium = st.selectbox(
            "☢️ Test au Thallium",
            options=[
                ("Normal (3)", 3),
                ("Défaut fixe (6)", 6),
                ("Défaut réversible (7)", 7)
            ],
            format_func=lambda x: x[0]
        )[1]
    
    st.markdown("---")
    
    # ===== BOUTONS D'ACTION =====
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    
    with col_btn1:
        if st.button("🎲 Générer Valeurs Aléatoires", type="secondary", use_container_width=True):
            st.session_state.random_values = True
            st.rerun()
    
    with col_btn2:
        if st.button("🗑️ Réinitialiser", type="secondary", use_container_width=True):
            st.session_state.random_values = False
            st.rerun()
    
    with col_btn3:
        predict_btn = st.button("🚀 FAIRE LA PRÉDICTION", type="primary", use_container_width=True)
    
    # ===== GÉNÉRATION ALÉATOIRE =====
    if 'random_values' in st.session_state and st.session_state.random_values:
        st.info("🎲 Valeurs aléatoires générées ! Cliquez sur 'Faire la Prédiction'")
        st.session_state.random_values = False
    
    # ===== PRÉDICTION =====
    if predict_btn:
        with st.spinner("🔮 Analyse en cours..."):
            # Préparer les données
            patient_data = np.array([[
                age, sexe, douleur_type, bp, cholesterol, fbs,
                ecg, max_hr, angine, st_dep, slope, vaisseaux, thallium
            ]])
            
            # Créer un DataFrame avec les noms de colonnes appropriés
            feature_names = [col for col in df.columns if col != 'Heart_Disease']
            patient_df = pd.DataFrame(patient_data, columns=feature_names)
            
            # Prédiction
            prediction = model.predict(patient_df)[0]
            
            # Probabilités (si le modèle le supporte)
            try:
                proba = model.predict_proba(patient_df)[0]
                has_proba = True
            except:
                has_proba = False
                proba = None
            
            # ===== AFFICHAGE DES RÉSULTATS =====
            st.markdown("---")
            st.markdown("## 📋 Résultats de l'Analyse")
            
            # Diagnostic principal
            if prediction == 'Presence':
                st.markdown("""
                    <div style='background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
                                padding: 30px; border-radius: 15px; text-align: center;
                                box-shadow: 0 8px 16px rgba(238, 90, 111, 0.3);'>
                        <h1 style='color: white; margin: 0;'>⚠️ RISQUE DÉTECTÉ</h1>
                        <h3 style='color: #ffe0e0; margin-top: 10px;'>Présence de Maladie Cardiaque</h3>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                    <div style='background: linear-gradient(135deg, #51cf66 0%, #40c057 100%);
                                padding: 30px; border-radius: 15px; text-align: center;
                                box-shadow: 0 8px 16px rgba(64, 192, 87, 0.3);'>
                        <h1 style='color: white; margin: 0;'>✅ RÉSULTAT FAVORABLE</h1>
                        <h3 style='color: #e7f5e7; margin-top: 10px;'>Absence de Maladie Cardiaque</h3>
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown("")
            
            # Probabilités
            if has_proba:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        "💚 Probabilité : Absence",
                        f"{proba[0]*100:.1f}%",
                        delta=None
                    )
                
                with col2:
                    st.metric(
                        "❤️ Probabilité : Présence",
                        f"{proba[1]*100:.1f}%",
                        delta=None
                    )
                
                # Graphique de probabilités
                fig, ax = plt.subplots(figsize=(8, 4))
                labels = ['Absence', 'Présence']
                colors = ['#51cf66', '#ff6b6b']
                ax.barh(labels, proba, color=colors, alpha=0.7, edgecolor='black')
                ax.set_xlabel('Probabilité')
                ax.set_xlim(0, 1)
                ax.set_title('Distribution des Probabilités')
                for i, v in enumerate(proba):
                    ax.text(v + 0.02, i, f'{v*100:.1f}%', va='center', fontweight='bold')
                st.pyplot(fig)
                        # ===== BOUTONS D'EXPORT ET IMPRESSION =====
            st.markdown("---")
            st.markdown("## 💾 Exporter les Résultats")
            
            # Préparer les données pour l'export
            patient_export_data = {
                'age': age,
                'sexe': "Homme" if sexe == 1 else "Femme",
                'douleur_type': f"Type {douleur_type}",
                'bp': bp,
                'cholesterol': cholesterol,
                'fbs': "Oui" if fbs == 1 else "Non",
                'ecg': f"Type {ecg}",
                'max_hr': max_hr,
                'angine': "Oui" if angine == 1 else "Non",
                'st_dep': st_dep,
                'slope': f"Type {slope}",
                'vaisseaux': vaisseaux,
                'thallium': thallium
            }
            
            # Nom du modèle utilisé
            model_name = st.session_state.get('model_name', 'Modèle ML')
            
            col_export1, col_export2, col_export3, col_export4 = st.columns(4)
            
            # 1. Export PDF
            with col_export1:
                pdf_buffer = generer_pdf_prediction(
                    patient_export_data, 
                    prediction, 
                    proba if has_proba else None,
                    model_name
                )
                
                st.download_button(
                    label="📄 Télécharger PDF",
                    data=pdf_buffer,
                    file_name=f"rapport_cardiaque_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True
                )
            
            # 2. Export CSV
            with col_export2:
                csv_data = generer_csv_prediction(
                    patient_export_data, 
                    prediction, 
                    proba if has_proba else None
                )
                
                st.download_button(
                    label="📊 Télécharger CSV",
                    data=csv_data,
                    file_name=f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    type="secondary",
                    use_container_width=True
                )
            
            # 3. Export JSON
            with col_export3:
                json_data = generer_json_prediction(
                    patient_export_data, 
                    prediction, 
                    proba if has_proba else None,
                    model_name
                )
                
                st.download_button(
                    label="🔧 Télécharger JSON",
                    data=json_data,
                    file_name=f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    type="secondary",
                    use_container_width=True
                )
            
            # 4. Bouton Imprimer
            with col_export4:
                # Générer HTML pour impression
                html_content = f"""
                <style>
                    @media print {{
                        body {{ margin: 1cm; font-family: Arial, sans-serif; }}
                        .no-print {{ display: none; }}
                        h1 {{ color: #E74C3C; text-align: center; }}
                        .result-box {{ 
                            padding: 20px; 
                            border: 3px solid {'#E74C3C' if prediction == 'Presence' else '#27AE60'};
                            background: {'#FADBD8' if prediction == 'Presence' else '#D5F4E6'};
                            margin: 20px 0;
                            border-radius: 10px;
                        }}
                        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                        th {{ background-color: #3498DB; color: white; }}
                    }}
                </style>
                
                <div id="printable-content">
                    <h1>❤️ RAPPORT DE PRÉDICTION CARDIAQUE</h1>
                    <p><strong>Date:</strong> {datetime.now().strftime('%d/%m/%Y à %H:%M:%S')}</p>
                    <p><strong>Modèle:</strong> {model_name}</p>
                    
                    <hr>
                    
                    <h2>📋 Informations du Patient</h2>
                    <table>
                        <tr><th>Paramètre</th><th>Valeur</th></tr>
                        <tr><td>Âge</td><td>{age} ans</td></tr>
                        <tr><td>Sexe</td><td>{patient_export_data['sexe']}</td></tr>
                        <tr><td>Type de Douleur</td><td>{patient_export_data['douleur_type']}</td></tr>
                        <tr><td>Pression Artérielle</td><td>{bp} mmHg</td></tr>
                        <tr><td>Cholestérol</td><td>{cholesterol} mg/dL</td></tr>
                        <tr><td>Glycémie à jeun >120</td><td>{patient_export_data['fbs']}</td></tr>
                        <tr><td>ECG</td><td>{patient_export_data['ecg']}</td></tr>
                        <tr><td>Fréquence Cardiaque Max</td><td>{max_hr} bpm</td></tr>
                        <tr><td>Angine à l'effort</td><td>{patient_export_data['angine']}</td></tr>
                        <tr><td>Dépression ST</td><td>{st_dep} mm</td></tr>
                        <tr><td>Pente ST</td><td>{patient_export_data['slope']}</td></tr>
                        <tr><td>Vaisseaux</td><td>{vaisseaux}</td></tr>
                        <tr><td>Thallium</td><td>{thallium}</td></tr>
                    </table>
                    
                    <h2>🔮 Résultat de l'Analyse</h2>
                    <div class="result-box">
                        <h2 style="margin: 0;">{'⚠️ PRÉSENCE DE MALADIE CARDIAQUE' if prediction == 'Presence' else '✅ ABSENCE DE MALADIE CARDIAQUE'}</h2>
                    </div>
                    
                    {f'''
                    <h3>Probabilités</h3>
                    <table>
                        <tr><th>Diagnostic</th><th>Probabilité</th></tr>
                        <tr><td>Absence</td><td>{proba[0]*100:.1f}%</td></tr>
                        <tr><td>Présence</td><td>{proba[1]*100:.1f}%</td></tr>
                    </table>
                    ''' if has_proba else ''}
                    
                    <hr>
                    <p style="font-size: 10px; color: #7F8C8D; text-align: center;">
                        © 2026 - Heart Prediction System | Ce rapport est généré automatiquement
                    </p>
                </div>
                
                <script>
                    function printReport() {{
                        window.print();
                    }}
                </script>
                """
                
                # Afficher le bouton d'impression
                if st.button("🖨️ Imprimer", type="secondary", use_container_width=True, key="print_btn"):
                    st.components.v1.html(
                        f"""
                        <html>
                        <head>
                            <script>
                                window.onload = function() {{
                                    window.print();
                                }}
                            </script>
                        </head>
                        <body>
                            {html_content}
                        </body>
                        </html>
                        """,
                        height=0,
                        scrolling=False
                    )
            
            st.info("💡 **Astuce :** Le rapport PDF contient toutes les informations détaillées et recommandations médicales.")


            # RECOMMANDATIONS
            st.markdown("---")
            st.markdown("## 💊 Recommandations Médicales")
            
            if prediction == 'Presence':
                st.error("""
                **⚠️ ACTIONS URGENTES RECOMMANDÉES :**
                
                1. 🏥 **Consultation cardiologique immédiate**
                2. 📋 **Examens complémentaires** :
                   - Électrocardiogramme (ECG)
                   - Échographie cardiaque
                   - Tests sanguins complets
                3. 💊 **Suivi médical rapproché**
                4. 🚭 **Arrêt du tabac** (si fumeur)
                5. 🥗 **Régime alimentaire adapté**
                6. 🏃 **Activité physique modérée et supervisée**
                
                ⚠️ *Cette prédiction est indicative. Consultez un professionnel de santé.*
                """)
            else:
                st.success("""
                **✅ RECOMMANDATIONS PRÉVENTIVES :**
                
                1. ✅ **Maintenir les bonnes habitudes**
                2. 🏃 **Activité physique régulière** (30 min/jour)
                3. 🥗 **Alimentation équilibrée** (fruits, légumes, poisson)
                4. 🩺 **Contrôles annuels de prévention**
                5. 😌 **Gestion du stress**
                6. 🚭 **Éviter le tabac et l'alcool excessif**
                7. ⚖️ **Maintenir un poids santé**
                
                💡 *Continuez vos bonnes habitudes de vie !*
                """)
            
            #  RÉCAPITULATIF DES DONNÉES
            with st.expander("📊 Voir le Récapitulatif Complet"):
                st.markdown("### Données du Patient")
                
                recap_data = {
                    "Paramètre": [
                        "Âge", "Sexe", "Type de Douleur", "Pression Artérielle",
                        "Cholestérol", "Glycémie à jeun >120", "ECG",
                        "Fréquence Cardiaque Max", "Angine à l'effort",
                        "Dépression ST", "Pente ST", "Vaisseaux", "Thallium"
                    ],
                    "Valeur": [
                        f"{age} ans",
                        "Homme" if sexe == 1 else "Femme",
                        f"Type {douleur_type}",
                        f"{bp} mmHg",
                        f"{cholesterol} mg/dL",
                        "Oui" if fbs == 1 else "Non",
                        f"Type {ecg}",
                        f"{max_hr} bpm",
                        "Oui" if angine == 1 else "Non",
                        f"{st_dep} mm",
                        f"Type {slope}",
                        str(vaisseaux),
                        str(thallium)
                    ]
                }
                
                st.dataframe(pd.DataFrame(recap_data), use_container_width=True, hide_index=True)


def page_apropos():
    """PAGE 5: À propos"""
    
    st.markdown("<h1 style='text-align: center; color: #E74C3C;'>ℹ️ À Propos</h1>",
                unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("""
    ### 🎯 Objectif du Projet
    
    Cette application utilise **l'Intelligence Artificielle** pour prédire 
    les risques de maladies cardiaques à partir de données médicales.
    
    ### 🛠️ Technologies Utilisées
    
    - **Python** : Langage de programmation
    - **Streamlit** : Framework web interactif
    - **Scikit-learn** : Machine Learning
    - **Plotly** : Visualisations interactives
    - **Pandas** : Manipulation de données
    
    ### 📚 Modèles Disponibles
    
    1. **k-NN (Case-Based Reasoning)** : Apprentissage par similarité
    2. **Random Forest** : Ensemble d'arbres de décision
    3. **SVM** : Machine à vecteurs de support
    4. **Logistic Regression** : Régression logistique
    5. **Decision Tree** : Arbre de décision simple
    
    ### 👨‍💻 Développeur
    
    **NGOYONG KOGNI DANIELLE**  
    Projet académique - 2026
    
    ### 📧 Contact
    
    Pour toute question ou suggestion, contactez-moi via l'établissement.
    
    ---
    
    *Fait avec ❤️ et Python*
    """)


# 4. NAVIGATION ET LOGIQUE PRINCIPALE


def main():
    # Initialisation du session state
    if 'page' not in st.session_state:
        st.session_state.page = "Accueil"
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'results' not in st.session_state:
        st.session_state.results = None
    
    # Application du style
    apply_background()
    
    # ===== SIDEBAR: NAVIGATION =====
    st.sidebar.title("🧭 Navigation")
    
    pages = {
        "🏠 Accueil": "Accueil",
        "📊 Visualisation": "Visualisation",
        "🤖 Analyse ML": "Analyse",
        "🔮 Prédiction": "Prédiction",
        "ℹ️ À propos": "À propos"
    }
    
    selected = st.sidebar.radio(
        "Choisissez une page :",
        list(pages.keys()),
        index=list(pages.values()).index(st.session_state.page)
    )
    
    st.session_state.page = pages[selected]
    
    st.sidebar.markdown("---")
    
    #  SIDEBAR: UPLOAD 
    st.sidebar.subheader("📂 Importer des Données")
    uploaded_file = st.sidebar.file_uploader("Fichier CSV", type=['csv'])
    
    if uploaded_file and st.session_state.df is None:
        df, error = load_and_clean_data(uploaded_file)
        if error:
            st.sidebar.error(error)
        else:
            st.session_state.df = df
            st.sidebar.success("✅ Données chargées!")
            st.rerun()
    
    if st.session_state.df is not None:
        st.sidebar.info(f"""
        **Dataset actif:**
        - 📈 {len(st.session_state.df)} lignes
        - 📋 {len(st.session_state.df.columns)} colonnes
        """)
    
    st.sidebar.markdown("---")
    
    # ===== ROUTING DES PAGES =====
    if st.session_state.page == "Accueil":
        page_accueil()
    elif st.session_state.page == "Visualisation":
        page_visualisation()
    elif st.session_state.page == "Analyse":
        page_analyse()
    elif st.session_state.page == "Prédiction":          
        page_prediction()
    elif st.session_state.page == "À propos":
        page_apropos()
    
    # FOOTER 

    st.markdown("""
            <style>
            .footer {
                position: fixed;
                bottom: 0;
                left: 0;
                width: 100%;
                background-color: rgba(248, 249, 250, 0.7);               
                backdrop-filter: blur(10px);
                -webkit-backdrop-filter: blur(10px); 
                text-align: center;
                padding: 5px 0px; 
                border-top: 1px solid rgba(0, 0, 0, 0.05);
                z-index: 999;
            }
            
            .footer p {
                margin: 0;
                color: #7F8C8D; 
                font-size: 11px; 
                letter-spacing: 0.8px;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            
            .footer b {
                color: #E77C3C; 
                font-weight: 500;
            }
            </style>
            
            <div class="footer">
                <p>© 2026 | <b>NGOYONG KOGNI DANIELLE</b> | Heart Prediction Pro ❤️</p>
            </div>
        """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()
