# Assistant RH RAG – Handbooks Kaggle

Ce projet implémente un **assistant RH** basé sur l'architecture **RAG (Retrieval-Augmented Generation)**.

Le système répond à des questions en s'appuyant sur un dataset de *employee handbooks* (manuels d'employés) téléchargé depuis Kaggle :
- Dataset : `handbooks-dataset` (Nancy Burgos)
- Format : ~30 fichiers PDF de handbooks

## 🗂 Structure du projet

```text
hr-rag-assistant/
├── app.py            # Application Streamlit (RAG complet)
├── requirements.txt  # Dépendances Python
├── .env.example      # Exemple de configuration OpenAI
├── .env              # (créé par vous) avec votre clé OpenAI
└── dataset(RAG)/     # Contient les PDF du dataset Kaggle
    ├── 1A-Employee-Handbooks-2.pdf
    ├── employee-handbook-v6-8.pdf
    ├── ...

