from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta
from functools import wraps
import json, re, random, os, requests
from dotenv import load_dotenv
import google.generativeai as genai
from collections import Counter

# ── scikit-learn / numpy (ML analytics + topic tagging) ──────────────────────
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── GEMINI CONFIGURATION ───────────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')

def _validate_api_key():
    """Validate the Gemini API key on startup."""
    if not GEMINI_API_KEY or GEMINI_API_KEY == 'your_gemini_api_key_here':
        print("[!] No valid GEMINI_API_KEY found in .env — running in offline mode (scikit-learn NLP).")
        print("    Get one at https://aistudio.google.com/app/apikey")
        return
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-flash-latest')
        response = model.generate_content("hi", generation_config={"max_output_tokens": 10})
        if response.text:
            print("[OK] Gemini API key validated — StudyHub AI running with real AI!")
    except Exception as e:
        print(f"[!] Could not reach Gemini API ({e}) — offline mode active.")

app = Flask(__name__)
app.config['SECRET_KEY'] = 'studyhub_secret_key_2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///studyhub.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# ═══════════════════════════════════════════════════════════════
#  MODELS
# ═══════════════════════════════════════════════════════════════
class User(db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80),  unique=True, nullable=False)
    email    = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    xp       = db.Column(db.Integer, default=0)
    level    = db.Column(db.Integer, default=1)
    joined   = db.Column(db.DateTime, default=datetime.utcnow)
    avatar   = db.Column(db.String(10), default='🎓')

class StudySession(db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    subject  = db.Column(db.String(100))
    duration = db.Column(db.Integer, default=0)
    date     = db.Column(db.DateTime, default=datetime.utcnow)

class QuizResult(db.Model):
    id      = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    topic   = db.Column(db.String(100))
    score   = db.Column(db.Float)
    total   = db.Column(db.Integer)
    date    = db.Column(db.DateTime, default=datetime.utcnow)

class Note(db.Model):
    id      = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title   = db.Column(db.String(200))
    content = db.Column(db.Text)
    summary = db.Column(db.Text)
    tags    = db.Column(db.String(300), default='')          # NEW: auto-tags
    date    = db.Column(db.DateTime, default=datetime.utcnow)

class StudyPlan(db.Model):
    id        = db.Column(db.Integer, primary_key=True)
    user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    plan_json = db.Column(db.Text)
    created   = db.Column(db.DateTime, default=datetime.utcnow)

# NEW: stores per-user conversation history for the chatbot
class ChatMessage(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    user_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    role       = db.Column(db.String(10))   # 'user' | 'assistant'
    content    = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# ═══════════════════════════════════════════════════════════════
#  STATIC KNOWLEDGE BASE  (offline fallback)
# ═══════════════════════════════════════════════════════════════
STOP_WORDS = {
    'a','an','the','is','it','in','on','at','to','for','of','and','or',
    'but','be','was','are','were','been','have','has','had','do','does',
    'did','will','would','could','should','may','might','i','you','we',
    'they','he','she','this','that','these','those','what','how','why',
    'when','where','which','who','with','from','by','as','so','if','then',
    'than','not','no','can','need','tell','me','about','explain','please',
    'hello','hi','hey','ok','okay','give','define','describe'
}

KNOWLEDGE_BASE = {
    'python': [
        "Python is a high-level, interpreted, general-purpose programming language created by Guido van Rossum in 1991.",
        "Python uses indentation to define code blocks instead of curly braces.",
        "Key Python data types: int, float, str, list, tuple, dict, set, bool.",
        "Functions are defined with the 'def' keyword; lambda creates anonymous functions.",
        "OOP in Python includes classes, objects, inheritance, polymorphism, and encapsulation.",
        "Popular libraries: NumPy (arrays), Pandas (data), Flask/Django (web), TensorFlow/PyTorch (ML).",
        "List comprehension syntax: [x**2 for x in range(10) if x % 2 == 0].",
        "Python's GIL (Global Interpreter Lock) limits true multi-threading in CPython.",
        "Decorators (@) wrap functions to add behaviour without modifying source code.",
        "Exception handling uses try/except/finally blocks to manage runtime errors.",
    ],
    'machine learning': [
        "Machine Learning (ML) is a branch of AI where systems learn patterns from data automatically.",
        "Three main types: Supervised Learning (labelled data), Unsupervised Learning (unlabelled), Reinforcement Learning.",
        "Supervised learning algorithms: Linear Regression, Logistic Regression, Decision Trees, SVM, KNN.",
        "Unsupervised algorithms: K-Means clustering, PCA (dimensionality reduction), DBSCAN.",
        "Overfitting: model memorises training data and fails on new data. Fix: regularisation, dropout, more data.",
        "Underfitting: model too simple, poor performance on training data. Fix: more complex model, more features.",
        "Train/Validation/Test split is typically 70/15/15 or 80/10/10 for model evaluation.",
        "Evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, MSE, RMSE.",
        "Feature engineering: selecting and transforming raw data to improve model performance.",
        "Gradient Descent: iterative optimisation algorithm that minimises a loss function by updating weights.",
    ],
    'data structures': [
        "Data structures organise and store data for efficient access and modification.",
        "Array: contiguous memory, O(1) random access, O(n) insertion/deletion in middle.",
        "Linked List: nodes with pointers; O(1) insert at head, O(n) search.",
        "Stack: LIFO (Last In First Out) — push and pop operations; used in undo, function calls.",
        "Queue: FIFO (First In First Out) — enqueue and dequeue; used in BFS, scheduling.",
        "Binary Tree: each node has at most two children (left and right subtrees).",
        "Binary Search Tree (BST): left child < parent < right child for efficient search.",
        "Hash Table: key-value pairs with O(1) average lookup using a hash function.",
        "Graph: vertices (nodes) connected by edges; can be directed or undirected.",
        "Heap: complete binary tree; Max-Heap (parent >= children) used in priority queues.",
    ],
    'algorithms': [
        "An algorithm is a finite, step-by-step procedure for solving a computational problem.",
        "Time Complexity uses Big-O notation: O(1) constant, O(log n) logarithmic, O(n) linear, O(n²) quadratic.",
        "Sorting — Bubble/Selection/Insertion: O(n²); Merge Sort/Heap Sort: O(n log n); Quick Sort: O(n log n) avg.",
        "Searching — Linear Search: O(n); Binary Search: O(log n) on sorted arrays.",
        "Dynamic Programming: store solutions to overlapping subproblems (memoisation) to avoid recomputation.",
        "Greedy Algorithm: makes the locally optimal choice at each step (e.g., Huffman coding, Dijkstra).",
        "Divide and Conquer: split problem, solve recursively, combine results (e.g., Merge Sort, FFT).",
        "Graph algorithms: BFS uses a queue, DFS uses a stack/recursion, Dijkstra finds shortest paths.",
        "Recursion requires a base case to terminate; each call adds a frame to the call stack.",
        "Space Complexity: extra memory an algorithm needs relative to input size.",
    ],
    'networking': [
        "Computer networking enables devices to communicate and share resources over wired or wireless media.",
        "OSI Model has 7 layers: Physical, Data Link, Network, Transport, Session, Presentation, Application.",
        "TCP/IP is the foundational protocol suite of the Internet (4 layers: Link, Internet, Transport, Application).",
        "TCP: reliable, connection-oriented with 3-way handshake (SYN, SYN-ACK, ACK); UDP: fast, connectionless.",
        "IP address uniquely identifies a device; IPv4 is 32-bit (e.g., 192.168.1.1), IPv6 is 128-bit.",
        "DNS (Domain Name System) translates human-readable domain names to IP addresses.",
        "HTTP (port 80) is for web; HTTPS (port 443) adds TLS/SSL encryption for security.",
        "Router: routes packets between networks; Switch: connects devices within a LAN using MAC addresses.",
        "Firewall: monitors and filters network traffic based on predefined security rules.",
        "Subnetting divides a network into smaller sub-networks using subnet masks (e.g., /24 = 255.255.255.0).",
    ],
    'database': [
        "A database is an organised collection of structured data managed by a DBMS.",
        "RDBMS (Relational): data in tables with rows and columns (MySQL, PostgreSQL, SQLite, Oracle).",
        "NoSQL databases: flexible schema for unstructured data (MongoDB, Redis, Cassandra, DynamoDB).",
        "SQL basics: SELECT, INSERT, UPDATE, DELETE, CREATE TABLE, DROP TABLE, ALTER TABLE.",
        "Primary Key: uniquely identifies each row; Foreign Key: links rows between tables.",
        "Normalisation reduces data redundancy: 1NF (atomic values), 2NF (no partial dependency), 3NF (no transitive dependency).",
        "Indexing: creates a lookup structure on columns to speed up queries significantly.",
        "ACID properties: Atomicity (all or nothing), Consistency, Isolation, Durability.",
        "JOIN types: INNER JOIN (matching rows), LEFT/RIGHT JOIN (include one side), FULL OUTER JOIN (all rows).",
        "Transactions ensure data integrity; COMMIT saves changes, ROLLBACK undoes them.",
    ],
    'operating systems': [
        "An Operating System manages hardware resources and provides services to applications.",
        "Kernel: core of the OS that manages CPU, memory, and I/O; runs in privileged mode.",
        "Process: a running program with its own memory space; Thread: lightweight unit of execution within a process.",
        "CPU Scheduling algorithms: FCFS, SJF, Round Robin, Priority Scheduling, MLFQ.",
        "Deadlock: two or more processes blocked indefinitely waiting for resources held by each other.",
        "Virtual Memory: uses disk space as an extension of RAM; enables programs larger than physical RAM.",
        "Paging: divides memory into fixed-size frames; Segmentation: divides by logical segments.",
        "File System: organises files on storage media (FAT32, NTFS on Windows; ext4 on Linux).",
        "Semaphores and Mutexes: synchronisation primitives to prevent race conditions in concurrent programs.",
        "System calls provide the interface between user programs and the OS kernel (e.g., read(), write(), fork()).",
    ],
    'mathematics': [
        "Calculus covers derivatives (instantaneous rate of change) and integrals (area under curve).",
        "Linear Algebra: vectors, matrices, dot products, eigenvalues/eigenvectors — essential for ML.",
        "Probability: measure of likelihood of an event; P(A) ranges from 0 (impossible) to 1 (certain).",
        "Bayes Theorem: P(A|B) = P(B|A) * P(A) / P(B) — used in Naive Bayes classifier.",
        "Statistics: mean (average), median (middle value), mode (most frequent), variance, standard deviation.",
        "Normal Distribution (Bell Curve): symmetric around mean; 68-95-99.7 rule for standard deviations.",
        "Matrix multiplication: (m x n) times (n x p) = (m x p); matrix multiplication is not commutative.",
        "Gradient: vector of partial derivatives showing the direction of steepest ascent of a function.",
        "Discrete Mathematics: sets, logic, graph theory, combinatorics, and number theory.",
        "Big-O relates to mathematical limit analysis — describes upper-bound growth of algorithm complexity.",
    ],
    'web development': [
        "Web development covers front-end (UI), back-end (server/database), and full-stack (both).",
        "HTML structures content, CSS styles it, and JavaScript adds interactivity to web pages.",
        "REST API: stateless HTTP architecture using verbs GET (read), POST (create), PUT (update), DELETE (remove).",
        "JSON (JavaScript Object Notation): lightweight text-based data interchange format used in APIs.",
        "Responsive Design: UI adapts to screen sizes using CSS media queries, Flexbox, and CSS Grid.",
        "Front-end frameworks: React (component-based), Vue.js, Angular; Back-end: Flask, Django, Node.js/Express.",
        "HTTP status codes: 200 OK, 201 Created, 400 Bad Request, 401 Unauthorized, 404 Not Found, 500 Server Error.",
        "Authentication methods: JWT (JSON Web Tokens), OAuth 2.0, session-based with cookies.",
        "HTTPS uses TLS/SSL certificates to encrypt data in transit between client and server.",
        "CI/CD (Continuous Integration/Deployment): automates testing and deployment for faster, reliable releases.",
    ],
}

QUIZ_BANK = {
    'python': [
        {"q": "Which keyword defines a function in Python?",
         "options": ["func", "def", "function", "define"], "answer": 1,
         "explanation": "'def' is the keyword used to define functions in Python."},
        {"q": "What does type([]) return in Python 3?",
         "options": ["<class 'list'>", "<class 'array'>", "list", "None"], "answer": 0,
         "explanation": "type([]) returns <class 'list'> showing the type of an empty list."},
        {"q": "What does 'self' refer to inside a Python class method?",
         "options": ["The class itself", "The current instance/object", "The parent class", "A global variable"], "answer": 1,
         "explanation": "'self' is a reference to the current object/instance of the class."},
        {"q": "What is a lambda function?",
         "options": ["A named function", "A recursive function", "An anonymous inline function", "A built-in function"], "answer": 2,
         "explanation": "Lambda creates small anonymous (unnamed) functions with a single expression."},
        {"q": "Which is NOT a valid Python data type?",
         "options": ["int", "float", "char", "bool"], "answer": 2,
         "explanation": "'char' exists in C/Java. Python uses 'str' for strings and single characters."},
        {"q": "What does 'pip' stand for?",
         "options": ["Python Install Package", "Pip Installs Packages", "Package Install Python", "Package Index Protocol"], "answer": 1,
         "explanation": "PIP stands for 'Pip Installs Packages' — a recursive acronym."},
        {"q": "Which operator is used for floor division in Python?",
         "options": ["/", "//", "%", "**"], "answer": 1,
         "explanation": "// performs floor (integer) division e.g., 7 // 2 = 3."},
        {"q": "How do you create a virtual environment in Python?",
         "options": ["python -m env", "python -m venv myenv", "virtualenv create", "pip env new"], "answer": 1,
         "explanation": "'python -m venv myenv' creates a virtual environment named 'myenv'."},
    ],
    'machine learning': [
        {"q": "Which algorithm is best suited for binary classification?",
         "options": ["Linear Regression", "Logistic Regression", "K-Means", "PCA"], "answer": 1,
         "explanation": "Logistic Regression outputs probabilities between 0 and 1, ideal for binary classification."},
        {"q": "What is overfitting in machine learning?",
         "options": ["Model is too simple", "Model memorises training data and fails on new data", "Missing data problem", "Low training accuracy"], "answer": 1,
         "explanation": "Overfitting is when a model learns noise in training data and cannot generalise."},
        {"q": "K-Means is a type of?",
         "options": ["Supervised Learning", "Reinforcement Learning", "Unsupervised Learning", "Semi-supervised Learning"], "answer": 2,
         "explanation": "K-Means groups unlabelled data into K clusters — an unsupervised algorithm."},
        {"q": "What does 'epoch' mean in deep learning?",
         "options": ["One layer of neurons", "One neuron activation", "One complete pass over the training dataset", "One prediction cycle"], "answer": 2,
         "explanation": "An epoch is one complete forward and backward pass through the entire training data."},
        {"q": "Which technique helps prevent overfitting?",
         "options": ["More training data", "Dropout", "L2 Regularisation", "All of the above"], "answer": 3,
         "explanation": "More data, dropout layers, and regularisation all help reduce overfitting."},
        {"q": "PCA (Principal Component Analysis) is primarily used for?",
         "options": ["Classification", "Dimensionality Reduction", "Regression", "Clustering"], "answer": 1,
         "explanation": "PCA reduces the number of features while preserving variance in the data."},
    ],
    'data structures': [
        {"q": "Time complexity of Binary Search is?",
         "options": ["O(n)", "O(n²)", "O(log n)", "O(1)"], "answer": 2,
         "explanation": "Binary Search halves the search space each step giving O(log n) time."},
        {"q": "Stack operates on which principle?",
         "options": ["FIFO", "LIFO", "FILO", "Random Access"], "answer": 1,
         "explanation": "Stack uses Last In First Out (LIFO) — the last element added is removed first."},
        {"q": "In a BST, where is the minimum element located?",
         "options": ["Root node", "Rightmost node", "Leftmost node", "Random position"], "answer": 2,
         "explanation": "In a BST, going left at every node leads to the smallest value (leftmost leaf)."},
        {"q": "Which data structure is used in BFS traversal?",
         "options": ["Stack", "Queue", "Array", "Heap"], "answer": 1,
         "explanation": "BFS uses a Queue (FIFO) to visit nodes level by level."},
        {"q": "Average time complexity for Hash Table lookup?",
         "options": ["O(n)", "O(log n)", "O(1)", "O(n log n)"], "answer": 2,
         "explanation": "Hash tables provide O(1) average lookup using a hash function to map keys to buckets."},
    ],
    'algorithms': [
        {"q": "What is the time complexity of Merge Sort?",
         "options": ["O(n²)", "O(n log n)", "O(log n)", "O(n)"], "answer": 1,
         "explanation": "Merge Sort consistently runs in O(n log n) for best, average, and worst case."},
        {"q": "Which sorting algorithm is NOT comparison-based?",
         "options": ["Merge Sort", "Quick Sort", "Radix Sort", "Bubble Sort"], "answer": 2,
         "explanation": "Radix Sort distributes elements by digit without comparing them directly."},
        {"q": "Dynamic Programming is best applied when a problem has?",
         "options": ["Only one solution", "Overlapping subproblems and optimal substructure", "No recursion", "Random inputs"], "answer": 1,
         "explanation": "DP stores solutions to overlapping subproblems to avoid redundant recomputation."},
        {"q": "Dijkstra's algorithm is used to find?",
         "options": ["Maximum spanning tree", "Shortest path from source", "Topological order", "All graph cycles"], "answer": 1,
         "explanation": "Dijkstra finds the shortest path from a single source to all other vertices in a weighted graph."},
    ],
    'networking': [
        {"q": "How many layers does the OSI model have?",
         "options": ["4", "5", "6", "7"], "answer": 3,
         "explanation": "OSI has 7 layers: Physical, Data Link, Network, Transport, Session, Presentation, Application."},
        {"q": "Which protocol is connection-oriented with a 3-way handshake?",
         "options": ["UDP", "IP", "TCP", "ICMP"], "answer": 2,
         "explanation": "TCP uses SYN, SYN-ACK, ACK handshake to establish a reliable connection before data transfer."},
        {"q": "DNS is used to?",
         "options": ["Assign IP addresses", "Translate domain names to IP addresses", "Encrypt web traffic", "Route packets"], "answer": 1,
         "explanation": "DNS (Domain Name System) translates human-readable domain names to numerical IP addresses."},
        {"q": "What is the default port for HTTPS?",
         "options": ["80", "21", "443", "22"], "answer": 2,
         "explanation": "HTTPS uses port 443; HTTP uses port 80; FTP uses 21; SSH uses 22."},
    ],
    'database': [
        {"q": "What does ACID stand for in databases?",
         "options": ["Arrays, Classes, Instances, Data", "Atomicity, Consistency, Isolation, Durability", "Access, Control, Index, Delete", "None of these"], "answer": 1,
         "explanation": "ACID ensures reliable database transactions: Atomicity, Consistency, Isolation, Durability."},
        {"q": "Which JOIN returns only matching rows from both tables?",
         "options": ["LEFT JOIN", "RIGHT JOIN", "INNER JOIN", "FULL OUTER JOIN"], "answer": 2,
         "explanation": "INNER JOIN returns only rows where the join condition is met in both tables."},
        {"q": "What is the purpose of database normalisation?",
         "options": ["Speed up queries", "Reduce data redundancy", "Encrypt data", "Add indexes"], "answer": 1,
         "explanation": "Normalisation organises tables to reduce data redundancy and improve data integrity."},
    ],
}

# ═══════════════════════════════════════════════════════════════
#  MODULE 1 — TF-IDF UTILITIES  (shared by chatbot + topic tagger)
# ═══════════════════════════════════════════════════════════════
def tokenise(text):
    words = re.findall(r'\b[a-z]+\b', text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) > 2]

def tf_idf_score(query_tokens, doc):
    doc_tokens = tokenise(doc)
    doc_counter = Counter(doc_tokens)
    score = sum(doc_counter.get(t, 0) for t in query_tokens)
    return score / (len(doc_tokens) + 1)

# Build a corpus-level TF-IDF vectorizer over the knowledge base for topic tagging
_kb_corpus = []
_kb_labels = []
for _topic, _docs in KNOWLEDGE_BASE.items():
    for _d in _docs:
        _kb_corpus.append(_d)
        _kb_labels.append(_topic)

_tfidf_vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
_kb_matrix = _tfidf_vectorizer.fit_transform(_kb_corpus)


def classify_topic_ml(text: str) -> str:
    """Return the knowledge-base topic most similar to `text` using cosine similarity."""
    try:
        vec = _tfidf_vectorizer.transform([text])
        sims = cosine_similarity(vec, _kb_matrix)[0]
        best_idx = int(np.argmax(sims))
        return _kb_labels[best_idx]
    except Exception:
        return 'general'


def extract_tags_ml(text: str, top_n: int = 5) -> list[str]:
    """Extract the top-n meaningful keyword tags from free text using TF-IDF scores."""
    try:
        vec = _tfidf_vectorizer.transform([text])
        feature_names = _tfidf_vectorizer.get_feature_names_out()
        scores = vec.toarray()[0]
        ranked = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)
        tags = [w for w, s in ranked if s > 0 and len(w) > 3][:top_n]
        return tags
    except Exception:
        return []

# ═══════════════════════════════════════════════════════════════
#  MODULE 2 — OFFLINE CHATBOT  (TF-IDF retrieval with conversation context)
# ═══════════════════════════════════════════════════════════════
def find_best_answer(query: str, history: list[dict] | None = None) -> str:
    """
    Retrieve the best offline answer. `history` is a list of
    {'role': 'user'|'assistant', 'content': str} dicts (most recent last).
    When history is available the bot can resolve follow-up references like
    'give me an example' or 'tell me more'.
    """
    tokens = tokenise(query)
    greetings_kw = {'hello', 'hi', 'hey', 'hola', 'greetings', 'howdy', 'sup'}

    if not tokens or any(w in query.lower() for w in greetings_kw):
        return random.choice([
            "Hello! 👋 I'm StudyHub AI. Ask me about Python, ML, Data Structures, Algorithms, Networking, Databases, OS, Mathematics, or Web Development!",
            "Hi there! 🎓 Ready to study? Pick a topic and I'll explain it clearly.",
            "Hey! 🤖 I'm your AI study buddy. What shall we explore today?"
        ])

    # Follow-up resolution — if query is vague, borrow context from last assistant reply
    follow_up_signals = {'more', 'example', 'elaborate', 'detail', 'explain further',
                         'another', 'continue', 'go on', 'why', 'how so'}
    is_follow_up = any(sig in query.lower() for sig in follow_up_signals) and len(tokens) < 5

    if is_follow_up and history:
        # pull topic from the most recent assistant message
        last_assistant = next(
            (m['content'] for m in reversed(history) if m['role'] == 'assistant'), ''
        )
        tokens = tokenise(last_assistant)[:10] + tokens

    # Score every topic
    best_topic, best_score = None, -1
    for topic in KNOWLEDGE_BASE:
        topic_words = topic.split()
        overlap = sum(1 for t in topic_words if t in tokens)
        if any(t in query.lower() for t in topic_words):
            overlap += 3
        if overlap > best_score:
            best_score = overlap
            best_topic = topic

    if best_score <= 0 or best_topic is None:
        # fallback: classify with ML
        best_topic = classify_topic_ml(query)

    docs  = KNOWLEDGE_BASE[best_topic]
    scored = [(tf_idf_score(tokens, d), d) for d in docs]
    scored.sort(reverse=True)
    top = [d for _, d in scored[:3] if _ > 0] or docs[:3]

    response  = f"📚 **{best_topic.title()}**\n\n"
    for i, fact in enumerate(top, 1):
        response += f"{i}. {fact}\n\n"
    response += f"💡 *Test your knowledge — try the {best_topic} quiz!*"
    return response

# ═══════════════════════════════════════════════════════════════
#  MODULE 3 — SMART SUMMARISER  (offline extractive + key Q generation)
# ═══════════════════════════════════════════════════════════════
def summarise_text(text: str) -> dict:
    """
    Summarise text using Gemini (if available) or fallback to extractive scikit-learn.
    """
    if GEMINI_API_KEY:
        try:
            model = genai.GenerativeModel('gemini-flash-latest')
            prompt = (
                f"Summarize the following study material. Provide a clear summary, "
                f"a list of key points, and 3-4 likely exam questions based on the content.\n"
                f"Format your response as a JSON object with keys: 'summary', 'key_points' (list), 'exam_questions' (list).\n\n"
                f"Content:\n{text}"
            )
            response = model.generate_content(prompt)
            
            # Extract JSON from response (handling potential markdown blocks)
            raw_text = response.text
            json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            if json_match:
                ai_data = json.loads(json_match.group())
                
                # Detected topic and difficulty still use the ML modules for consistency
                detected_topic = classify_topic_ml(text)
                avg_sent_len = np.mean([len(s.split()) for s in re.split(r'(?<=[.!?])\s+', text)]) if text else 10
                difficulty = 'Easy' if avg_sent_len < 12 else ('Medium' if avg_sent_len < 20 else 'Hard')
                
                return {
                    'summary':         ai_data.get('summary', ''),
                    'key_points':      ai_data.get('key_points', []),
                    'detected_topic':  detected_topic,
                    'exam_questions':  ai_data.get('exam_questions', []),
                    'difficulty':      difficulty,
                    'original_length': len(text.split()),
                    'summary_length':  len(ai_data.get('summary', '').split()),
                    'compression':     round((1 - len(ai_data.get('summary', '').split()) / (len(text.split()) + 1)) * 100, 1),
                    'source':          'gemini'
                }
        except Exception as e:
            print(f"Gemini Summarise Error: {e}")

    # Fallback to offline mode
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    all_words  = tokenise(text)
    word_freq  = Counter(all_words)
    max_freq   = max(word_freq.values()) if word_freq else 1

    def score_sent(s):
        words = tokenise(s)
        return sum(word_freq.get(w, 0) / max_freq for w in words) / (len(words) + 1)

    if len(sentences) <= 3:
        summary   = text
        top_sents = sentences
    else:
        scored = [(score_sent(s), i, s) for i, s in enumerate(sentences)]
        scored.sort(reverse=True)
        top_n = max(3, len(sentences) // 3)
        top_sents_raw = sorted(scored[:top_n], key=lambda x: x[1])
        top_sents = [s for _, _, s in top_sents_raw]
        summary   = ' '.join(top_sents)

    key_points = extract_tags_ml(text, top_n=8)
    detected_topic = classify_topic_ml(text)
    exam_questions = _generate_exam_questions(top_sents[:3], detected_topic)

    avg_sent_len = np.mean([len(s.split()) for s in sentences]) if sentences else 10
    difficulty = 'Easy' if avg_sent_len < 12 else ('Medium' if avg_sent_len < 20 else 'Hard')

    return {
        'summary':         summary,
        'key_points':      key_points,
        'detected_topic':  detected_topic,
        'exam_questions':  exam_questions,
        'difficulty':      difficulty,
        'original_length': len(text.split()),
        'summary_length':  len(summary.split()),
        'compression':     round((1 - len(summary.split()) / (len(text.split()) + 1)) * 100, 1),
        'source':          'offline'
    }


def _generate_exam_questions(sentences: list[str], topic: str) -> list[str]:
    """Heuristically generate likely exam questions from key sentences."""
    questions = []
    patterns = [
        (r'\bis\b', 'What is'),
        (r'\bare\b', 'What are'),
        (r'\bdefines?\b', 'Define'),
        (r'\bused (to|for)\b', 'What is it used for?'),
        (r'\bcomplexity\b', 'What is the time complexity?'),
        (r'\bdifference\b', 'What is the difference?'),
    ]
    for sent in sentences:
        for pat, stem in patterns:
            if re.search(pat, sent, re.I):
                # extract first noun phrase after the verb as question subject
                nouns = [w for w in sent.split() if w[0].isupper() or len(w) > 5][:3]
                if nouns:
                    q = f"{stem} {' '.join(nouns[:2]).strip('.,;:')}?"
                    questions.append(q)
                    break
    # fallback
    if not questions and topic != 'general':
        questions = [
            f"Explain the key concepts of {topic.title()}.",
            f"What are the main advantages of {topic.title()}?",
        ]
    return questions[:4]

# ═══════════════════════════════════════════════════════════════
#  MODULE 4 — ML PERFORMANCE ANALYTICS
# ═══════════════════════════════════════════════════════════════
def compute_performance_analytics(user_id: int) -> dict:
    """
    Uses quiz history to:
      • compute per-topic scores and trends
      • predict the weakest topic using a simple heuristic + weighted scoring
      • suggest a personalised focus area
    Returns a dict safe to serialise as JSON.
    """
    quizzes = QuizResult.query.filter_by(user_id=user_id).all()

    if not quizzes:
        return {
            'weak_topics': [],
            'strong_topics': [],
            'topic_scores': {},
            'trend': 'neutral',
            'recommendation': 'Start taking quizzes to unlock personalised analytics!',
            'predicted_weak': None,
            'streak_days': 0,
        }

    # ── per-topic aggregation ─────────────────────────────────
    topic_scores: dict[str, list[float]] = {}
    for q in quizzes:
        pct = (q.score / q.total * 100) if q.total else 0
        topic_scores.setdefault(q.topic, []).append(pct)

    avg_by_topic = {t: round(np.mean(scores), 1) for t, scores in topic_scores.items()}

    # ── simple ML: weighted recency scoring ───────────────────
    # More recent quiz attempts count more (exponential decay)
    now = datetime.utcnow()
    topic_weighted: dict[str, list[float]] = {}
    for q in quizzes:
        days_ago = max((now - q.date).days, 0)
        weight   = np.exp(-0.1 * days_ago)          # decay factor
        pct      = (q.score / q.total * 100) if q.total else 0
        topic_weighted.setdefault(q.topic, []).append(pct * weight)

    weighted_avg = {t: round(np.mean(v), 1) for t, v in topic_weighted.items()}

    # ── classify weak / strong ────────────────────────────────
    sorted_topics = sorted(weighted_avg.items(), key=lambda x: x[1])
    weak_topics   = [t for t, s in sorted_topics if s < 60][:3]
    strong_topics = [t for t, s in sorted_topics if s >= 80][:3]
    predicted_weak = sorted_topics[0][0] if sorted_topics else None

    # ── overall trend (last 5 vs previous 5 quizzes) ─────────
    pcts = [(q.score / q.total * 100) for q in sorted(quizzes, key=lambda x: x.date)]
    if len(pcts) >= 6:
        old_avg = np.mean(pcts[:-5])
        new_avg = np.mean(pcts[-5:])
        trend = 'improving' if new_avg > old_avg + 3 else ('declining' if new_avg < old_avg - 3 else 'stable')
    else:
        trend = 'neutral'

    # ── study streak ─────────────────────────────────────────
    study_sessions = StudySession.query.filter_by(user_id=user_id).order_by(StudySession.date.desc()).all()
    streak = _compute_streak(study_sessions)

    # ── recommendation ────────────────────────────────────────
    if weak_topics:
        rec = f"Focus on **{weak_topics[0].title()}** — your weighted score is {weighted_avg.get(weak_topics[0], 0):.0f}%. Try a quiz and review the notes."
    elif trend == 'improving':
        rec = "🔥 You're on a roll! Keep the momentum — try a harder topic or push for a perfect score."
    else:
        rec = "📈 Consistent practice is key. Set a daily quiz goal to maintain your performance."

    return {
        'weak_topics':    weak_topics,
        'strong_topics':  strong_topics,
        'topic_scores':   avg_by_topic,
        'weighted_scores': weighted_avg,
        'trend':          trend,
        'recommendation': rec,
        'predicted_weak': predicted_weak,
        'streak_days':    streak,
    }


def _compute_streak(sessions: list) -> int:
    if not sessions:
        return 0
    dates = sorted({s.date.date() for s in sessions}, reverse=True)
    streak, today = 1, datetime.utcnow().date()
    if dates[0] < today - timedelta(days=1):
        return 0
    for i in range(1, len(dates)):
        if dates[i - 1] - dates[i] == timedelta(days=1):
            streak += 1
        else:
            break
    return streak

# ═══════════════════════════════════════════════════════════════
#  MODULE 5 — AI QUIZ GENERATOR  (dynamic question generation offline)
# ═══════════════════════════════════════════════════════════════
_QUESTION_TEMPLATES = [
    ("What is the primary purpose of {concept}?",
     ["To store data", "To {purpose}", "To manage memory", "To handle exceptions"], 1),
    ("Which of the following best describes {concept}?",
     ["{wrong1}", "{definition}", "{wrong2}", "None of the above"], 1),
    ("What is the time/space complexity associated with {concept}?",
     ["O(1)", "O(n)", "O(log n)", "O(n²)"], 1),
    ("Which statement about {concept} is TRUE?",
     ["{wrong1}", "{wrong2}", "{definition}", "All of the above"], 2),
]

def generate_dynamic_quiz(topic: str, num: int = 5) -> dict:
    """
    Generate a quiz using Gemini (if available) or fallback to static/dynamic heuristic.
    """
    topic_lower = topic.lower().strip()

    if GEMINI_API_KEY:
        try:
            model = genai.GenerativeModel('gemini-flash-latest')
            prompt = (
                f"Create a multiple choice quiz about '{topic}' with {num} questions. "
                f"For each question, provide 4 options and identify the correct one (0-indexed). "
                f"Include a short explanation for the answer.\n"
                f"Format your response as a JSON object with a 'questions' key containing a list of objects. "
                f"Each object should have keys: 'q', 'options' (list of 4 strings), 'answer' (integer 0-3), 'explanation'.\n"
                f"Topic: {topic}"
            )
            response = model.generate_content(prompt)
            
            json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
            if json_match:
                ai_data = json.loads(json_match.group())
                return {
                    'topic':     topic,
                    'questions': ai_data.get('questions', []),
                    'source':    'gemini'
                }
        except Exception as e:
            print(f"Gemini Quiz Error: {e}")

    # 1. Try static bank
    match = next((k for k in QUIZ_BANK if k in topic_lower or topic_lower in k), None)
    if match:
        pool = QUIZ_BANK[match]
        questions = random.sample(pool, min(num, len(pool)))
        return {'topic': match, 'questions': questions, 'source': 'bank'}

    # 2. Dynamic generation from knowledge base
    kb_match = next((k for k in KNOWLEDGE_BASE if k in topic_lower or topic_lower in k), None)
    if not kb_match:
        kb_match = classify_topic_ml(topic_lower)

    facts = KNOWLEDGE_BASE.get(kb_match, [])
    questions = []
    for fact in random.sample(facts, min(num, len(facts))):
        q = _fact_to_question(fact, kb_match)
        if q:
            questions.append(q)

    if not questions:
        return {'topic': topic, 'questions': [], 'source': 'empty',
                'error': f"No quiz data found for '{topic}'. Try: python, ml, algorithms, networking."}

    return {'topic': kb_match, 'questions': questions, 'source': 'dynamic'}


def _fact_to_question(fact: str, topic: str) -> dict | None:
    """Convert a knowledge-base fact sentence into an MCQ."""
    fact = fact.strip()
    words = fact.split()
    if len(words) < 6:
        return None

    # Extract a key noun phrase (first capitalised run or words 3-6)
    caps = [w.strip('.,;:()') for w in words if w[0].isupper() and len(w) > 3]
    concept = caps[0] if caps else ' '.join(words[1:4])

    # Build distractors from other facts in the same topic
    other_facts = [f for f in KNOWLEDGE_BASE.get(topic, []) if f != fact]
    distractor_pool = []
    for of in other_facts[:6]:
        caps2 = [w.strip('.,;:()') for w in of.split() if w[0].isupper() and len(w) > 3]
        if caps2:
            distractor_pool.append(caps2[0])

    random.shuffle(distractor_pool)
    distractors = distractor_pool[:3]
    while len(distractors) < 3:
        distractors.append(random.choice(['None of the above', 'All of the above', 'Not defined']))

    answer_idx = random.randint(0, 3)
    options    = distractors[:]
    options.insert(answer_idx, concept)

    question_stems = [
        f"Which of the following is associated with {topic.title()}?",
        f"What does '{concept}' refer to in {topic.title()}?",
        f"Identify the correct statement about {topic.title()}:",
        f"In the context of {topic.title()}, what is '{concept}'?",
    ]

    return {
        'q':           random.choice(question_stems),
        'options':     options[:4],
        'answer':      answer_idx,
        'explanation': fact,
    }

# ═══════════════════════════════════════════════════════════════
#  MODULE 6 — AI-POWERED STUDY PLANNER  (personalised, analytics-aware)
# ═══════════════════════════════════════════════════════════════
def generate_study_plan(
    subjects: list[str],
    hours_per_day: float,
    exam_days: int,
    difficulty: str,
    user_id: int | None = None,
) -> dict:
    difficulty_mult = {'Easy': 0.8, 'Medium': 1.0, 'Hard': 1.3}
    mult  = difficulty_mult.get(difficulty, 1.0)
    today = datetime.now()

    # Pull real performance data if available
    analytics = compute_performance_analytics(user_id) if user_id else {}
    weak_topics = analytics.get('weak_topics', [])
    topic_scores = analytics.get('topic_scores', {})

    # Sort subjects: weak topics first
    def subject_priority(s):
        s_low = s.lower()
        for i, wt in enumerate(weak_topics):
            if wt in s_low or s_low in wt:
                return i
        return len(weak_topics) + 1

    subjects_sorted = sorted(subjects, key=subject_priority)

    plan, review_days = [], {2, 4, 7}
    for day in range(1, exam_days + 1):
        date_str = (today + timedelta(days=day - 1)).strftime('%a, %b %d')
        sub      = subjects_sorted[(day - 1) % len(subjects_sorted)]

        # Adjust time for weak topics
        sub_score   = topic_scores.get(sub.lower(), 75)
        focus_extra = 0.5 if sub_score < 60 else 0.0
        day_hours   = round(hours_per_day + focus_extra, 1)

        tasks = [{
            'type':      'study',
            'subject':   sub,
            'duration':  f"{day_hours}h",
            'pomodoros': int(day_hours * 60 / 25),
            'technique': 'Pomodoro (25 min + 5 min break)',
            'priority':  'HIGH ⚠️' if sub.lower() in weak_topics else 'Normal',
        }]

        if day in review_days and day > 1:
            prev = subjects_sorted[(day - 2) % len(subjects_sorted)]
            tasks.append({
                'type':      'review',
                'subject':   f"Review: {prev}",
                'duration':  '30 min',
                'pomodoros': 1,
                'technique': 'Spaced Repetition',
            })

        if day % 3 == 0:
            tasks.append({
                'type':      'quiz',
                'subject':   f"Quiz: {sub}",
                'duration':  '20 min',
                'pomodoros': 0,
                'technique': 'Active Recall Testing',
            })

        plan.append({'day': day, 'date': date_str, 'tasks': tasks})

    # Personalised tips
    tips = [
        "🧠 Pomodoro Technique: 25 min focus, 5 min break — proven to boost productivity.",
        "📝 After each session, write a short summary in your own words.",
        f"🔄 For {difficulty} topics, review after 1 day, 3 days, and 7 days (Spaced Repetition).",
        "💤 Sleep 7-8 hours — memory consolidation happens during deep sleep.",
        "🎯 Set specific goals: 'Complete chapter 3 exercises' beats 'study more'.",
        "🃏 Make flashcards for definitions and formulas — active recall beats re-reading.",
    ]
    if weak_topics:
        tips.insert(0, f"⚠️ Your analytics show weak areas in **{', '.join(t.title() for t in weak_topics[:2])}** — these are prioritised in your plan.")

    return {
        'plan':        plan,
        'tips':        tips,
        'total_hours': round(hours_per_day * exam_days * mult, 1),
        'analytics':   analytics,
    }

# ═══════════════════════════════════════════════════════════════
#  MODULE 7 — DASHBOARD INSIGHTS  (proactive nudges)
# ═══════════════════════════════════════════════════════════════
def generate_insights(user_id: int) -> list[dict]:
    """Return up to 3 proactive study insights for the dashboard."""
    insights = []
    now      = datetime.utcnow()

    # 1. Neglected topics
    sessions = StudySession.query.filter_by(user_id=user_id).all()
    studied  = {s.subject.lower(): s.date for s in sessions}
    all_topics = list(KNOWLEDGE_BASE.keys())
    for topic in all_topics:
        last = studied.get(topic)
        if last is None:
            insights.append({
                'type':    'unseen',
                'icon':    '🆕',
                'title':   f"New topic: {topic.title()}",
                'message': f"You haven't studied {topic.title()} yet. Start with the chatbot or take a quick quiz!",
                'action':  f"Start Quiz",
                'topic':   topic,
            })
            if len(insights) >= 1:
                break
        elif (now - last).days >= 5:
            insights.append({
                'type':    'stale',
                'icon':    '🔄',
                'title':   f"Revisit {topic.title()}",
                'message': f"It's been {(now - last).days} days since you studied {topic.title()}. Spaced repetition recommends reviewing now.",
                'action':  'Take Quiz',
                'topic':   topic,
            })
            if len(insights) >= 1:
                break

    # 2. Performance dip
    analytics = compute_performance_analytics(user_id)
    if analytics.get('trend') == 'declining':
        insights.append({
            'type':    'trend',
            'icon':    '📉',
            'title':   'Performance dip detected',
            'message': analytics['recommendation'],
            'action':  'View Analytics',
            'topic':   analytics.get('predicted_weak', ''),
        })

    # 3. Streak encouragement
    streak = analytics.get('streak_days', 0)
    if streak >= 3:
        insights.append({
            'type':    'streak',
            'icon':    '🔥',
            'title':   f"{streak}-day study streak!",
            'message': "You're building a great habit. Keep it going — consistency is the #1 predictor of exam success.",
            'action':  'Keep Going',
            'topic':   '',
        })
    elif streak == 0:
        insights.append({
            'type':    'streak',
            'icon':    '💪',
            'title':   'Start your streak today',
            'message': "Log a study session or take a quiz to begin your streak. Even 25 minutes counts!",
            'action':  'Log Session',
            'topic':   '',
        })

    return insights[:3]

# ═══════════════════════════════════════════════════════════════
#  CLAUDE API  (with full conversation history + rich system prompt)
# ═══════════════════════════════════════════════════════════════
def ask_gemini(message: str, user: 'User', history: list[dict]) -> tuple[str, bool]:
    """
    Call Gemini with rolling conversation history.
    Returns (response_text, used_real_ai).
    Falls back to offline NLP if no API key.
    """
    if not GEMINI_API_KEY:
        return find_best_answer(message, history), False

    # Build personalised system prompt
    analytics = compute_performance_analytics(user.id)
    weak_str  = ', '.join(analytics.get('weak_topics', [])) or 'none identified yet'
    system_instruction = (
        f"You are StudyHub AI, an expert study assistant. "
        f"You are talking to {user.username} (Level {user.level}, {user.xp} XP). "
        f"Their weak areas are: {weak_str}. "
        "Answer study questions clearly and concisely. "
        "Focus on Python, Machine Learning, Data Structures, Algorithms, "
        "Networking, Databases, Operating Systems, Mathematics, and Web Development. "
        "Use bullet points and examples. Keep answers under 300 words. "
        "If the student asks a follow-up, use the conversation history to maintain context."
    )

    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        
        # Format history for Gemini
        # Gemini expects roles as 'user' and 'model'
        chat_history = []
        for h in history[-10:]:
            role = 'user' if h['role'] == 'user' else 'model'
            chat_history.append({'role': role, 'parts': [h['content']]})
        
        # Prepend system instruction as a user message or set it in the model config if supported
        # For gemini-pro, we can include it in the prompt or use System Instruction if using a newer model.
        # Here we'll use a chat session.
        chat = model.start_chat(history=chat_history)
        
        full_prompt = f"{system_instruction}\n\nUser Question: {message}"
        response = chat.send_message(full_prompt)
        
        if response.text:
            return response.text, True
        return find_best_answer(message, history), False
    except Exception as e:
        print(f"Gemini Error: {e}")
        return find_best_answer(message, history), False

# ═══════════════════════════════════════════════════════════════
#  QUIZ HELPERS
# ═══════════════════════════════════════════════════════════════
def recommend_topics(sessions: list[dict]) -> list[str]:
    if not sessions:
        return ['Python', 'Machine Learning', 'Data Structures']
    counts    = Counter(s['subject'] for s in sessions)
    all_topics = list(KNOWLEDGE_BASE.keys())
    unstudied  = [t for t in all_topics if t not in counts]
    return (unstudied + list(counts.keys()))[:3]

# ═══════════════════════════════════════════════════════════════
#  AUTH HELPERS
# ═══════════════════════════════════════════════════════════════
def login_required(f):
    @wraps(f)
    def dec(*a, **kw):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*a, **kw)
    return dec

def xp_for_level(lvl: int) -> int:
    return 100 * (lvl ** 2)

def add_xp(user: 'User', pts: int):
    user.xp += pts
    while user.xp >= xp_for_level(user.level):
        user.xp -= xp_for_level(user.level)
        user.level += 1
    db.session.commit()

# ═══════════════════════════════════════════════════════════════
#  AUTH ROUTES
# ═══════════════════════════════════════════════════════════════
@app.route('/')
def index():
    return redirect(url_for('dashboard')) if 'user_id' in session else render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        d = request.get_json()
        u, e, p = d.get('username', '').strip(), d.get('email', '').strip(), d.get('password', '')
        if User.query.filter_by(username=u).first():
            return jsonify({'error': 'Username already taken'}), 400
        if User.query.filter_by(email=e).first():
            return jsonify({'error': 'Email already registered'}), 400
        user = User(username=u, email=e, password=generate_password_hash(p),
                    avatar=random.choice(['🎓', '🚀', '🧠', '⚡', '🌟', '🦊', '🐉', '🎯']))
        db.session.add(user)
        db.session.commit()
        session['user_id'] = user.id
        return jsonify({'success': True})
    return render_template('auth.html', mode='signup')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        d = request.get_json()
        user = User.query.filter_by(username=d.get('username', '').strip()).first()
        if not user or not check_password_hash(user.password, d.get('password', '')):
            return jsonify({'error': 'Invalid username or password'}), 401
        session['user_id'] = user.id
        return jsonify({'success': True})
    return render_template('auth.html', mode='login')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# ═══════════════════════════════════════════════════════════════
#  PAGE ROUTES
# ═══════════════════════════════════════════════════════════════
@app.route('/dashboard')
@login_required
def dashboard():
    user     = User.query.get(session['user_id'])
    sessions = StudySession.query.filter_by(user_id=user.id).order_by(StudySession.date.desc()).limit(7).all()
    quizzes  = QuizResult.query.filter_by(user_id=user.id).order_by(QuizResult.date.desc()).limit(5).all()
    all_quiz = QuizResult.query.filter_by(user_id=user.id).all()
    total_study = sum(s.duration for s in StudySession.query.filter_by(user_id=user.id).all())
    avg_score   = round(sum(q.score / q.total * 100 for q in all_quiz) / len(all_quiz), 1) if all_quiz else 0
    recs        = recommend_topics([{'subject': s.subject} for s in sessions])
    insights    = generate_insights(user.id)                 # ← Module 7
    analytics   = compute_performance_analytics(user.id)    # ← Module 4
    return render_template('dashboard.html', user=user,
        sessions=[{'subject': s.subject, 'duration': s.duration, 'date': s.date.strftime('%b %d')} for s in sessions],
        quizzes=[{'topic': q.topic, 'score': q.score, 'total': q.total, 'date': q.date.strftime('%b %d')} for q in quizzes],
        total_study=total_study, total_quiz=len(all_quiz), avg_score=avg_score,
        recommendations=recs, next_level_xp=xp_for_level(user.level),
        insights=insights, analytics=analytics)

@app.route('/chatbot')
@login_required
def chatbot():
    user    = User.query.get(session['user_id'])
    # Load last 20 messages for display
    history = (ChatMessage.query
               .filter_by(user_id=user.id)
               .order_by(ChatMessage.created_at.asc())
               .limit(20).all())
    return render_template('chatbot.html', user=user,
        history=[{'role': m.role, 'content': m.content} for m in history])

@app.route('/quiz')
@login_required
def quiz():
    return render_template('quiz.html', user=User.query.get(session['user_id']))

@app.route('/planner')
@login_required
def planner():
    return render_template('planner.html', user=User.query.get(session['user_id']))

@app.route('/notes')
@login_required
def notes():
    user       = User.query.get(session['user_id'])
    notes_list = Note.query.filter_by(user_id=user.id).order_by(Note.date.desc()).all()
    return render_template('notes.html', user=user, notes=notes_list)

@app.route('/leaderboard')
@login_required
def leaderboard():
    users = User.query.order_by(User.level.desc(), User.xp.desc()).limit(20).all()
    return render_template('leaderboard.html', users=users, current_user=User.query.get(session['user_id']))

@app.route('/analytics')
@login_required
def analytics_page():
    user = User.query.get(session['user_id'])
    return render_template('analytics.html', user=user)

# ═══════════════════════════════════════════════════════════════
#  API ENDPOINTS
# ═══════════════════════════════════════════════════════════════

# ── Chat (with memory) ────────────────────────────────────────
@app.route('/api/chat', methods=['POST'])
@login_required
def api_chat():
    d   = request.get_json()
    msg = d.get('message', '').strip()
    if not msg:
        return jsonify({'error': 'Empty message'}), 400

    user = User.query.get(session['user_id'])

    # Fetch rolling history from DB (last 10 exchanges = 20 rows)
    db_history = (ChatMessage.query
                  .filter_by(user_id=user.id)
                  .order_by(ChatMessage.created_at.asc())
                  .limit(20).all())
    history = [{'role': m.role, 'content': m.content} for m in db_history]

    # Get response
    resp, real_ai = ask_gemini(msg, user, history)

    # Persist both turns
    db.session.add(ChatMessage(user_id=user.id, role='user',      content=msg))
    db.session.add(ChatMessage(user_id=user.id, role='assistant', content=resp))
    add_xp(user, 2)

    return jsonify({'response': resp, 'real_ai': real_ai})


# ── Clear conversation history ────────────────────────────────
@app.route('/api/chat/clear', methods=['POST'])
@login_required
def api_chat_clear():
    ChatMessage.query.filter_by(user_id=session['user_id']).delete()
    db.session.commit()
    return jsonify({'success': True})


# ── Quiz — static bank ────────────────────────────────────────
@app.route('/api/quiz/generate', methods=['POST'])
@login_required
def api_quiz_gen():
    d = request.get_json()
    return jsonify(generate_dynamic_quiz(d.get('topic', 'python'), int(d.get('num_questions', 5))))


# ── Quiz — AI/dynamic generation ─────────────────────────────
@app.route('/api/quiz/ai-generate', methods=['POST'])
@login_required
def api_quiz_ai_gen():
    """Generate questions for any free-text topic using dynamic generation."""
    d     = request.get_json()
    topic = d.get('topic', '').strip()
    num   = int(d.get('num_questions', 5))
    if not topic:
        return jsonify({'error': 'Topic is required'}), 400
    result = generate_dynamic_quiz(topic, num)
    return jsonify(result)


# ── Quiz submit ───────────────────────────────────────────────
@app.route('/api/quiz/submit', methods=['POST'])
@login_required
def api_quiz_submit():
    d = request.get_json()
    topic, score, total = d.get('topic', 'general'), int(d.get('score', 0)), int(d.get('total', 5))
    user = User.query.get(session['user_id'])
    db.session.add(QuizResult(user_id=user.id, topic=topic, score=score, total=total))
    db.session.add(StudySession(user_id=user.id, subject=topic, duration=15))
    add_xp(user, score * 10)
    return jsonify({'xp_earned': score * 10, 'level': user.level, 'xp': user.xp})


# ── Smart summariser ─────────────────────────────────────────
@app.route('/api/summarise', methods=['POST'])
@login_required
def api_summarise():
    d = request.get_json()
    text  = d.get('text', '').strip()
    title = d.get('title', 'Untitled Note')
    if len(text) < 50:
        return jsonify({'error': 'Text too short (min 50 chars)'}), 400

    result = summarise_text(text)

    # Auto-tag with ML topic classifier
    auto_tags = extract_tags_ml(text, top_n=5)
    detected  = result.get('detected_topic', 'general')

    user = User.query.get(session['user_id'])
    note = Note(
        user_id=user.id,
        title=title,
        content=text,
        summary=result['summary'],
        tags=', '.join(auto_tags),
    )
    db.session.add(note)
    add_xp(user, 5)
    result['auto_tags']      = auto_tags
    result['detected_topic'] = detected
    return jsonify(result)


# ── Study planner (personalised) ─────────────────────────────
@app.route('/api/planner/generate', methods=['POST'])
@login_required
def api_planner():
    d        = request.get_json()
    subjects = d.get('subjects', [])
    if not subjects:
        return jsonify({'error': 'Add at least one subject'}), 400
    user   = User.query.get(session['user_id'])
    result = generate_study_plan(
        subjects,
        float(d.get('hours_per_day', 3)),
        int(d.get('exam_days', 7)),
        d.get('difficulty', 'Medium'),
        user_id=user.id,
    )
    db.session.add(StudyPlan(user_id=user.id, plan_json=json.dumps(result)))
    add_xp(user, 10)
    return jsonify(result)


# ── Log study session ─────────────────────────────────────────
@app.route('/api/session/log', methods=['POST'])
@login_required
def api_log_session():
    d    = request.get_json()
    user = User.query.get(session['user_id'])
    db.session.add(StudySession(user_id=user.id,
                                subject=d.get('subject', 'General'),
                                duration=int(d.get('duration', 25))))
    add_xp(user, int(d.get('duration', 25)) // 5)
    return jsonify({'success': True, 'xp': user.xp, 'level': user.level})


# ── Delete note ───────────────────────────────────────────────
@app.route('/api/notes/<int:note_id>', methods=['DELETE'])
@login_required
def api_del_note(note_id):
    note = Note.query.filter_by(id=note_id, user_id=session['user_id']).first()
    if note:
        db.session.delete(note)
        db.session.commit()
    return jsonify({'success': True})


# ── Stats ─────────────────────────────────────────────────────
@app.route('/api/stats')
@login_required
def api_stats():
    uid      = session['user_id']
    sessions = StudySession.query.filter_by(user_id=uid).all()
    quizzes  = QuizResult.query.filter_by(user_id=uid).all()
    sub_time, weekly = {}, {}
    for s in sessions:
        sub_time[s.subject] = sub_time.get(s.subject, 0) + s.duration
        day = s.date.strftime('%a')
        weekly[day] = weekly.get(day, 0) + s.duration
    return jsonify({
        'subject_time': sub_time,
        'weekly':       weekly,
        'quiz_scores':  [{'topic': q.topic, 'pct': round(q.score / q.total * 100, 1)} for q in quizzes[-10:]],
    })


# ── ML Performance analytics ─────────────────────────────────
@app.route('/api/analytics')
@login_required
def api_analytics():
    data = compute_performance_analytics(session['user_id'])
    return jsonify(data)


# ── Dashboard insights ────────────────────────────────────────
@app.route('/api/insights')
@login_required
def api_insights():
    return jsonify(generate_insights(session['user_id']))


# ── Topic classifier ─────────────────────────────────────────
@app.route('/api/classify', methods=['POST'])
@login_required
def api_classify():
    d    = request.get_json()
    text = d.get('text', '')
    return jsonify({
        'topic': classify_topic_ml(text),
        'tags':  extract_tags_ml(text, top_n=8),
    })


# ── AI status ────────────────────────────────────────────────
@app.route('/api/ai-status')
def api_ai_status():
    mode = 'gemini-api' if GEMINI_API_KEY and GEMINI_API_KEY != 'your_gemini_api_key_here' else 'offline-sklearn'
    return jsonify({
        'real_ai':     mode == 'gemini-api',
        'mode':        mode,
        'model':       'gemini-flash-latest' if mode == 'gemini-api' else 'TF-IDF + cosine similarity',
        'ml_modules':  [
            'TF-IDF topic classifier (scikit-learn)',
            'Cosine similarity retrieval',
            'Weighted recency performance analytics',
            'Extractive summariser + exam Q generator',
            'Dynamic quiz generator',
            'Proactive dashboard insights engine',
        ],
        'chat_memory': True,
        'key_hint':    ('...' + GEMINI_API_KEY[-4:]) if mode == 'gemini-api' else None,
    })

# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    _validate_api_key()
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username='demo').first():
            db.session.add(User(
                username='demo', email='demo@studyhub.ai',
                password=generate_password_hash('demo123'),
                xp=250, level=3, avatar='🚀',
            ))
            db.session.commit()
    app.run(debug=True, port=5000)
