# Ocendata_analysis

# 🌊 ARGO Float Data Dashboard with AI (Gemini + FAISS + Streamlit)

An **AI-powered ocean analytics dashboard** built using Streamlit that allows users to explore ARGO float oceanographic data interactively.
This project integrates **FAISS vector search**, **interactive visualizations**, and a **Gemini AI chatbot** to analyze ocean temperature and salinity profiles.

---

## 🚀 Project Overview

The ARGO Float Data Dashboard enables:

* 📍 Visualization of ARGO float locations on an interactive map
* 🌡️ Temperature profile exploration
* 🧂 Salinity analysis
* 🔎 Location-based similarity search using FAISS
* 🤖 Natural language querying using Gemini AI

This system demonstrates a **Retrieval-Augmented Generation (RAG)** workflow where ocean data is used as context for AI responses.

---

## 🧠 Technologies Used

### Frontend & Visualization

* Streamlit
* Plotly Express
* Plotly Graph Objects

### Data Processing

* Pandas
* NumPy
* Xarray (NetCDF ocean data handling)

### AI & Search

* Google Gemini API
* FAISS (Vector Similarity Search)

### Environment Management

* Python Dotenv

---

## 📂 Project Structure

```
argo-float-dashboard/
│
├── app.py                  # Main Streamlit dashboard
├── requirements.txt        # Dependencies
├── README.md               # Project documentation
├── .gitignore              # Ignore secrets
├── .env                    # API key (DO NOT PUSH)
└── 7902287_prof.nc         # ARGO NetCDF data file
```

---

## ⚙️ Installation Guide

### 1️⃣ Clone Repository

```
git clone https://github.com/YOUR_USERNAME/argo-float-dashboard.git
cd argo-float-dashboard
```

---

### 2️⃣ Install Dependencies

```
pip install -r requirements.txt
```

---

### 3️⃣ Setup API Key

Create a `.env` file:

```
GOOGLE_API_KEY=YOUR_GEMINI_API_KEY
```

⚠️ Never upload `.env` to GitHub.

---

### 4️⃣ Run the Dashboard

```
streamlit run app.py
```

App will open at:

```
http://localhost:8501
```

---

## 🗺️ Features

### 🔹 Interactive Map

* Displays ARGO float positions
* Hover to view metadata

### 🔹 FAISS Location Search

* Finds nearest ocean profiles
* Enables fast spatial querying

### 🔹 Temperature & Salinity Profiles

* Dual-axis visualization
* Depth represented by inverted pressure axis

### 🔹 AI Chatbot (Gemini)

Ask questions like:

* "What is the temperature trend?"
* "Show salinity profile"
* "Summarize this data"

---

## 🧩 Architecture

```
User Query
     ↓
FAISS Retrieval
     ↓
RAG Prompt Creation
     ↓
Gemini AI Model
     ↓
Streamlit UI Response
```

---

## 🧪 Example Use Cases

* Oceanographic research dashboards
* Climate data exploration
* Marine analytics prototypes
* AI + Scientific Data projects

---

## 🔒 Security Notes

* API keys are loaded using `.env`
* `.gitignore` prevents secrets from uploading
* No sensitive data stored in repo

---

## 📈 Future Improvements

* Live ARGO API integration
* Streaming AI responses
* Advanced vector embeddings
* Multi-file dataset support
* GPU FAISS acceleration

---

## 👩‍💻 Author

Built by **Pradeepa**
AI Developer | Data Science Enthusiast

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and share with others!

---

## 📜 License

This project is for educational and research purposes.
