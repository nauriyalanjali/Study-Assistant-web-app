# ⚡ StudyHub AI — Final Year Project

> **An AI-powered study platform** built with Python, Flask, SQLite, NLP & ML.  
> No paid APIs required — runs 100% offline.

---

## 📁 Project Structure

```
StudyHub_AI/
├── app.py                  ← Flask backend (AI engine + all routes)
├── requirements.txt        ← Python dependencies
├── instance/
│   └── studyhub.db         ← SQLite database (auto-created)
├── static/
│   ├── css/style.css       ← Complete UI stylesheet
│   └── js/main.js          ← Frontend utilities
└── templates/
    ├── base.html           ← Layout with sidebar navigation
    ├── index.html          ← Landing page
    ├── auth.html           ← Login / Signup
    ├── dashboard.html      ← Progress dashboard + charts
    ├── chatbot.html        ← AI study chatbot
    ├── quiz.html           ← Quiz arena
    ├── planner.html        ← ML study planner
    ├── notes.html          ← Notes summariser
    └── leaderboard.html    ← XP leaderboard
```

---

## 🚀 How to Run in VS Code

### Step 1 — Open Project
```bash
# Open VS Code, then open the StudyHub_AI folder
# File → Open Folder → Select StudyHub_AI
```

### Step 2 — Create Virtual Environment
```bash
# In VS Code terminal (Ctrl + `)
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the App
```bash
python app.py
```

### Step 5 — Open in Browser
```
http://localhost:5000
```

### 🔑 Demo Login
| Username | Password |
|----------|----------|
| demo     | demo123  |

---

## ✨ Features

| Feature | Description | Technology |
|---------|-------------|------------|
| 🤖 AI Chatbot | Answers CS study questions | TF-IDF NLP |
| 📅 Study Planner | Generates personalized schedules | Weighted ML algorithm |
| 🎯 Quiz Generator | Topic-based MCQs with feedback | Rule-based AI |
| 📝 Notes Summariser | Extracts key sentences from notes | Extractive NLP |
| 📊 Dashboard | Charts for progress tracking | Chart.js |
| 🏆 Leaderboard | XP-based ranking system | SQLite |
| 👤 Auth System | Secure login/signup | Werkzeug hashing |
| ⏱ Study Timer | Pomodoro timer with XP rewards | JavaScript |

---

## 🧠 AI / ML Techniques Used

### 1. TF-IDF Sentence Scoring (Chatbot + Summariser)
**Term Frequency–Inverse Document Frequency** is a classic NLP technique:
- **Tokenisation**: Splits text into words, removes stop words
- **TF**: How often a term appears in a sentence
- **IDF**: Penalises common words, rewards rare but meaningful ones
- **Ranking**: Sentences are scored and top-k are returned

```python
# From app.py
def tf_idf_score(query_tokens, doc):
    doc_tokens = tokenise(doc)
    doc_counter = Counter(doc_tokens)
    score = sum(doc_counter.get(t, 0) for t in query_tokens)
    return score / (len(doc_tokens) + 1)   # normalised TF-IDF
```

### 2. Extractive Summarisation
Uses word frequency + sentence scoring (TextRank-inspired):
- Builds word frequency table from entire document
- Scores each sentence based on how many important words it contains
- Selects top 33% of sentences in original order

### 3. Weighted Study Plan Scheduling (ML Planner)
Inspired by **scheduling algorithms** and **spaced repetition**:
- Assigns study time proportional to subject count and difficulty weight
- Applies **Spaced Repetition**: review on days 1, 3, 7 (proven memory curve)
- Uses **Pomodoro Technique**: 25-min focus blocks
- Inserts **Active Recall** quizzes every 3rd day

### 4. Collaborative Filtering–Inspired Recommendations
Analyses user's study session history:
- Counts sessions per subject
- Recommends topics studied fewer than 3 times (low exposure)
- Falls back to unstudied topics from knowledge base

### 5. XP Gamification System
- Level = sqrt(XP / 100) — quadratic progression rewards consistency
- XP awarded per action: quiz answers, sessions, summaries, chats

---

## 🗄️ Database Schema

```
User           → id, username, email, password, xp, level, avatar
StudySession   → id, user_id, subject, duration, date
QuizResult     → id, user_id, topic, score, total, date
Note           → id, user_id, title, content, summary, date
StudyPlan      → id, user_id, plan_json, created
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/chat` | AI chatbot response |
| POST | `/api/quiz/generate` | Generate quiz questions |
| POST | `/api/quiz/submit` | Submit quiz, get XP |
| POST | `/api/summarise` | Summarise notes |
| POST | `/api/planner/generate` | Generate study plan |
| POST | `/api/session/log` | Log study session |
| DELETE | `/api/notes/<id>` | Delete a note |
| GET | `/api/stats` | Get user statistics |

---

## 🎓 VIVA QUESTIONS & ANSWERS

### Q1. What is the main purpose of StudyHub AI?
**A:** StudyHub AI is an intelligent study companion platform that uses AI and ML to help students study more effectively. It provides an NLP-based chatbot, a personalized study planner using scheduling algorithms, a quiz generator, an AI notes summarizer, and a gamified progress tracking system — all running offline without external APIs.

---

### Q2. What AI technique powers the chatbot?
**A:** The chatbot uses **TF-IDF (Term Frequency-Inverse Document Frequency)** — a classical NLP technique. When a user types a question:
1. The text is **tokenized** (split into words) and stop words are removed
2. The system identifies the best matching **topic** from the knowledge base
3. Within that topic, each sentence is **scored** using TF-IDF
4. The **top-3 highest-scoring sentences** are returned as the answer

This is the same technique used in search engines and document retrieval systems.

---

### Q3. How does the Study Planner use Machine Learning?
**A:** The planner uses a **weighted scheduling algorithm** inspired by ML scheduling techniques:
- **Difficulty weights**: Easy=0.8×, Medium=1.0×, Hard=1.3× — scales total hours
- **Spaced Repetition**: Reviews are scheduled on days 2, 4, 7 following the Ebbinghaus forgetting curve
- **Pomodoro integration**: Hours are converted to 25-minute Pomodoro sessions
- **Active Recall**: Quizzes are inserted every 3rd day for retrieval practice
- **Round-robin subject allocation**: Ensures no subject is neglected

---

### Q4. How does the Notes Summariser work?
**A:** It uses **Extractive Summarization** (not abstractive/generative):
1. Text is split into sentences using regex
2. All words are tokenized and frequency-counted
3. Each sentence gets a **relevance score** = sum of word frequencies / sentence length
4. Top 33% of sentences (by score) are selected
5. Selected sentences are returned **in original order** to preserve flow
6. Key terms (top 8 frequent non-stop words) are also extracted

This is the same approach used by early versions of tools like SummarizeBot.

---

### Q5. What is the difference between Supervised and Unsupervised Learning?
**A:**
- **Supervised Learning**: Model trained on **labelled data** (input + correct output). Examples: Linear Regression (predict house price), Logistic Regression (classify email as spam), Decision Trees. Used when we know what the output should look like.
- **Unsupervised Learning**: Model finds **hidden patterns** in **unlabelled data**. Examples: K-Means Clustering (group customers), PCA (reduce dimensions). Used when we don't have labelled data.

---

### Q6. What is overfitting and how do you prevent it?
**A:** Overfitting occurs when a model **memorizes the training data** (including noise) and performs poorly on new, unseen data — high training accuracy, low test accuracy.

Prevention methods:
1. **More training data** — reduces noise impact
2. **Regularization** (L1/L2) — penalizes large weights
3. **Dropout** — randomly deactivates neurons during training (in neural networks)
4. **Cross-validation** — use k-fold CV to detect overfitting
5. **Early stopping** — stop training when validation loss starts rising
6. **Simpler model** — reduce complexity/features

---

### Q7. What is TF-IDF and why is it used here?
**A:** TF-IDF stands for **Term Frequency–Inverse Document Frequency**:
- **TF** = (count of word in sentence) / (total words in sentence) — how important a word is locally
- **IDF** = log(total docs / docs containing word) — penalizes words common across all docs
- **TF-IDF** = TF × IDF — words that are frequent in a specific sentence but rare overall score highest

In StudyHub AI, we use a simplified TF score for sentence ranking within a topic. It helps identify the most relevant sentences from the knowledge base to answer a user's query — similar to how Google ranks search results.

---

### Q8. Explain the database design of StudyHub AI.
**A:** The project uses **SQLite** (a lightweight relational database) with **SQLAlchemy ORM**:
- **User table**: Stores credentials (hashed passwords), XP, level, avatar
- **StudySession**: Records every study session with subject, duration, date (for charts)
- **QuizResult**: Stores quiz performance per topic (for analytics)
- **Note**: Stores original + AI-summarized notes per user
- **StudyPlan**: Stores generated plans as JSON

Relationships are via **Foreign Keys** (user_id links all tables to User). Passwords are hashed using **Werkzeug's pbkdf2:sha256** algorithm — never stored in plain text.

---

### Q9. What is spaced repetition and how is it implemented?
**A:** Spaced Repetition is a learning technique based on the **Ebbinghaus Forgetting Curve** — we forget most of what we learn within days unless we review it at increasing intervals.

In StudyHub AI's planner:
- Review sessions are automatically scheduled on **days 2, 4, and 7** after initial study
- Each review takes 30 minutes and focuses on the previous day's topic
- Combined with active recall (quizzes every 3rd day), this reinforces long-term memory

Apps like Anki and Duolingo use the same principle with more sophisticated algorithms (SM-2 algorithm).

---

### Q10. How is security implemented in StudyHub AI?
**A:**
1. **Password Hashing**: Uses Werkzeug's `generate_password_hash()` with PBKDF2+SHA256 — passwords are never stored as plain text
2. **Session Management**: Flask's secure server-side sessions with a secret key
3. **Authentication Decorator**: `@login_required` decorator protects all routes
4. **Input Validation**: All API inputs are validated before processing
5. **CSRF Protection**: Form submissions use JSON POST with Content-Type headers
6. **SQLAlchemy ORM**: Prevents SQL injection by using parameterized queries

---

### Q11. What is REST API and how is it used in this project?
**A:** REST (Representational State Transfer) is an architectural style for web APIs:
- **Stateless**: Each request contains all needed info
- **HTTP Methods**: GET (fetch data), POST (create/send), DELETE (remove)
- **JSON**: Data is exchanged in JSON format

StudyHub AI has 8 REST endpoints:
- `POST /api/chat` — sends message, gets AI response
- `POST /api/quiz/generate` — sends topic, gets questions
- `POST /api/summarise` — sends text, gets summary
- `DELETE /api/notes/<id>` — removes a saved note

The frontend uses JavaScript `fetch()` to call these APIs without page reloads (AJAX).

---

### Q12. What is the XP/Level system and what algorithm does it use?
**A:** The XP system uses a **quadratic progression formula**:

```
XP needed for next level = 100 × (current_level)²
```

- Level 1→2: 100 XP
- Level 2→3: 400 XP  
- Level 3→4: 900 XP

This means leveling up becomes progressively harder — common in games (RPG progression). XP is awarded for:
- Chat questions: +2 XP
- Quiz correct answers: +10 XP each
- Summarizing notes: +5 XP
- Generating a plan: +10 XP
- Study sessions: +1 XP per 5 minutes

---

### Q13. What improvements could be made with more time/resources?
**A:**
1. **OpenAI/Gemini API integration** for more accurate, generative answers
2. **Neural network-based quiz generation** using fine-tuned language models
3. **Spaced Repetition SM-2 algorithm** for more scientifically accurate scheduling
4. **Speech-to-text** for voice questions to the chatbot
5. **PDF upload** — extract and summarize PDF textbooks
6. **Real-time multiplayer quiz** using WebSockets
7. **Mobile app** using React Native or Flutter
8. **Recommendation system** using collaborative filtering across all users
9. **Analytics dashboard** with subject mastery heatmaps
10. **Email notifications** for study reminders

---

## 🛠️ Tech Stack Summary

| Layer | Technology | Purpose |
|-------|------------|---------|
| Backend | Python 3.x | Core language |
| Framework | Flask 3.0 | Web server + routing |
| Database | SQLite + SQLAlchemy | Data storage + ORM |
| Auth | Werkzeug | Password hashing |
| NLP | Custom TF-IDF | Chatbot + summarizer |
| ML | Weighted scheduling | Study planner |
| Charts | Chart.js | Data visualization |
| Fonts | Space Grotesk + JetBrains Mono | Typography |
| Icons | Emoji-based | Lightweight icons |

---

*StudyHub AI — Built as a Final Year Computer Science Project*
*Python · Flask · SQLite · NLP · Machine Learning · No External APIs*
