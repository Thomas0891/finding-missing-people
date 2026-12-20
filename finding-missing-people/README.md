<div align="center">

# 🔍 Finding Missing People Detection System

### Face-embedding matching engine for identity search — enrol, search, evaluate

![Python 3](https://img.shields.io/badge/Python%203-informational?style=flat-square)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-informational?style=flat-square)
![Face Embeddings](https://img.shields.io/badge/Face%20Embeddings-informational?style=flat-square)
![Cosine Similarity](https://img.shields.io/badge/Cosine%20Similarity-informational?style=flat-square)
![No Dependencies](https://img.shields.io/badge/No%20Dependencies-informational?style=flat-square)

**Built by S Thomas · Final-year B.Tech CSE '27 · AI/ML Engineer**

</div>

---

## 📖 Overview

When a person goes missing, searching photos manually is slow and error-prone. This project is the **matching engine** behind a missing-people detection system: identities are enrolled as face-embedding vectors, a probe embedding is compared against the registry with **cosine similarity**, and ranked matches are returned with a tunable threshold. A built-in evaluation module measures precision/recall trade-offs so the threshold is chosen from data, not guesswork.

🏆 *Best 3rd Year Project — Centurion University of Technology and Management.*

## ✨ Features

- **Identity registry** — enrol people with embedding, last-seen location and notes
- **Cosine-similarity search** — ranked top-k matches with scores
- **Threshold tuning** — slider to balance false matches vs missed matches
- **Evaluation module** — precision, recall, accuracy and confusion counts on a synthetic benchmark
- **Animated dashboard** — dark glass UI with live search and evaluation views
- **Zero dependencies** — pure Python standard library, runs anywhere

## 🏗️ Architecture

```text
Photo ──► Face model (ArcFace/FaceNet, production) ──► Embedding vector
                                                            │
Probe embedding ──► Cosine similarity vs Registry ──► Ranked matches
                                                            │
                                    Threshold check ──► Match / No match
                                                            │
                                    Human verification (always, before action)
```

## 🖼️ Dashboard / Screenshots

Run the project locally (steps below) and open the animated dark-glass dashboard at
**http://localhost:8000** — or simply open `dashboard.html` directly in your browser
for demo mode. To add screenshots to this README on GitHub, save images under
`docs/` and reference them like `![Dashboard](docs/dashboard.png)`.

## 🚀 Installation

> **Good news:** no external dependencies. Python 3.10+ standard library only.

```bash
# 1. Clone the repository
git clone https://github.com/Thomas0891/finding-missing-people.git

# 2. Enter the project folder
cd finding-missing-people

# 3. (Optional) verify Python
python3 --version
```

## ▶️ Run

```bash
# Start the dashboard + API server
python3 server.py
```

Then open **http://localhost:8000** in your browser.

```bash
# Or run the core engine demo in the terminal
python3 core.py
```

## 🧭 Usage — Step by Step

1. Start the server: `python3 server.py` and open http://localhost:8000
2. Explore the enrolled synthetic identities in the registry view
3. Run a search with a probe embedding and inspect ranked matches + scores
4. Move the threshold slider and watch match/no-match decisions change
5. Open the evaluation view to see precision/recall at different thresholds
6. Run `python3 core.py` to print the threshold evaluation table in the terminal

## 🧪 Testing

```bash
python3 -m unittest discover -s tests -v
```

All unit tests should pass before you change any code — run them again after edits.

## 📁 Project Structure

```text
finding-missing-people/
├── core.py          # Tested core engine (pure Python)
├── server.py        # Local API + dashboard server (stdlib only)
├── dashboard.html   # Animated dashboard UI
├── static/          # Dashboard assets served by server.py
├── tests/           # Unit tests (unittest)
├── requirements.txt # No external dependencies
└── README.md        # You are here
```

## 🛠️ Tech Stack

`Python` · `TensorFlow-ready design` · `Computer Vision` · `Face Embeddings` · `Cosine Similarity`

## 🔮 Future Improvements

- Plug in a real face model (ArcFace / FaceNet via TensorFlow) to embed photos
- Camera / CCTV frame ingestion with face detection + alignment
- Consented enrolment workflow with privacy review and audit logs
- Vector database (FAISS / pgvector) for large-scale search
- Alert workflow for verified matches with human-in-the-loop approval

## ⚠️ Honest Limitations

Demo uses **synthetic embedding vectors only** — no real-world accuracy is claimed here. Production use needs a trained face-recognition model, consented photos, privacy safeguards, bias testing across demographics, and **human verification before any action**. Face recognition must never be the sole basis for identifying a person.

---

## 👨‍💻 Author

**S Thomas** — Final-year B.Tech CSE '27 · AI/ML Engineer  
Machine Learning · Computer Vision · Generative AI

[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-0ea5e9?style=for-the-badge)](https://portfolio-gamma-sable-67.vercel.app)
[![GitHub](https://img.shields.io/badge/GitHub-Thomas0891-181717?style=for-the-badge&logo=github)](https://github.com/Thomas0891)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0a66c2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/thomas-joseph28)

> Open to full-time AI/ML Engineer, Data Scientist and Data Analyst roles across India and remote from **Q2 2027**.

