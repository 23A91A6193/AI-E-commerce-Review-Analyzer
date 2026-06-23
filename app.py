from flask import Flask, render_template, request, send_file
import string
import sqlite3
import csv
import io
import time
import requests
import os

app = Flask(__name__)
DB_PATH = 'reviews_persistence.db'

# --- Schema Updates with Latency Tracking Columns ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS review_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_review TEXT NOT NULL,
            normalized_score REAL NOT NULL,
            sentiment_label TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Safely migrate database schema to include AI responses and latency metrics
    try:
        cursor.execute("ALTER TABLE review_logs ADD COLUMN ai_sentiment TEXT DEFAULT 'Pending'")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE review_logs ADD COLUMN ai_explanation TEXT DEFAULT 'N/A'")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE review_logs ADD COLUMN local_latency REAL DEFAULT 0.0")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE review_logs ADD COLUMN ai_latency REAL DEFAULT 0.0")
    except sqlite3.OperationalError:
        pass
        
    conn.commit()
    conn.close()

init_db()

# --- Gemini API Client Call with Exponential Backoff ---
def call_gemini_semantic_ai(review_text):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "AI Offline (Key Missing)", "Please configure GEMINI_API_KEY in your system environment."
        
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    
    system_instruction = (
        "You are an expert sentiment analyzer. Analyze the sentiment of the provided product review. "
        "Respond with a single JSON object containing exactly two keys: "
        "'sentiment' (must be either 'Positive', 'Negative', or 'Neutral') and "
        "'explanation' (a brief, single-sentence reason under 15 words explaining why)."
        "Do not include any markdown format, block quotes, or backticks in your output. Output raw JSON only."
    )
    
    payload = {
        "contents": [{ "parts": [{ "text": review_text }] }],
        "systemInstruction": { "parts": [{ "text": system_instruction }] },
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }
    
    retry_delays = [1, 2, 4, 8, 16]
    for attempt, delay in enumerate(retry_delays):
        try:
            response = requests.post(url, json=payload, timeout=8)
            if response.status_code == 200:
                data = response.json()
                raw_text = data.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '{}')
                
                import json
                parsed_json = json.loads(raw_text.strip())
                return parsed_json.get("sentiment", "Neutral"), parsed_json.get("explanation", "Parsed successfully.")
        except Exception as err:
            print(f"⚠️ [GEMINI API RETRY] Attempt {attempt+1} failed. Retrying in {delay}s... Error: {err}")
            
        if attempt < len(retry_delays) - 1:
            time.sleep(delay)
            
    return "AI Limit Reached", "Model transaction timed out. Using rule-based index instead."

def advanced_text_preprocessing_pipeline(text_data):
    lowercase_stream = text_data.lower()
    clean_token = "".join(char for char in lowercase_stream if char not in string.punctuation)
    return clean_token.strip()

def apply_custom_stemming_rules(token_list):
    stemmed_tokens = []
    for token in token_list:
        if token.endswith('est') and len(token) > 5:
            token = token[:-3]
        elif token.endswith('er') and len(token) > 4:
            token = token[:-2]
        elif token.endswith('ing') and len(token) > 4:
            token = token[:-3]
        stemmed_tokens.append(token)
    return stemmed_tokens

def evaluate_negation_sentiment_engine(cleaned_text):
    pos_lexicon = [
        'good', 'great', 'awesome', 'excellent', 'love', 'best', 
        'satisfied', 'perfect', 'fast', 'amaz', 'worth', 'superb', 
        'happi', 'highly', 'nice', 'fantastic', 'brilliant', 'genuine',
        'outstanding', 'incredible', 'premium', 'flawless', 'smooth', 
        'durable', 'reliable', 'sturdy', 'exceptional', 'topnotch',
        'loveit', 'recommend', 'delight', 'fabulous'
    ]
    neg_lexicon = [
        'bad', 'worst', 'waste', 'broken', 'disappointed', 'slow', 
        'hate', 'defective', 'return', 'cheap', 'useless', 'horrible', 
        'damag', 'faulty', 'poor', 'fake', 'scam', 'disgusting',
        'terrible', 'awful', 'overpriced', 'cracked', 'scratch', 
        'lagging', 'freeze', 'disaster', 'subpar', 'refund', 'regret'
    ]
    
    stop_words_list = ['is', 'the', 'this', 'a', 'an', 'and', 'or', 'but', 'for', 'of', 'in', 'on', 'with', 'to', 'it', 'my']
    negation_terms = ['not', 'no', 'never', 'dont', 'cant']
    
    raw_tokens = cleaned_text.split()
    filtered_tokens = [token for token in raw_tokens if (token not in stop_words_list) or (token in negation_terms)]
    stemmed_tokens = apply_custom_stemming_rules(filtered_tokens)
    
    total_tokens_count = len(stemmed_tokens)
    if total_tokens_count < 1:
        return 0.0, "Specification Violation: Cleaned review contains zero tokens! ❌"
        
    pos_score = 0
    neg_score = 0
    negation_active = False
    
    for token in stemmed_tokens:
        if token in negation_terms:
            negation_active = True
            continue
            
        if token in pos_lexicon:
            if negation_active:
                neg_score += 1
                negation_active = False  
            else:
                pos_score += 1
        elif token in neg_lexicon:
            if negation_active:
                pos_score += 1
                negation_active = False
            else:
                neg_score += 1
        else:
            negation_active = False

    raw_delta_score = pos_score - neg_score
    normalized_score_index = round((raw_delta_score / total_tokens_count), 4)
    
    if normalized_score_index > 0.0:
        return normalized_score_index, f"Positive Vector 😊 (Normalized Index: {normalized_score_index})"
    elif normalized_score_index < 0.0:
        return normalized_score_index, f"Negative Vector 😡 (Normalized Index: {normalized_score_index})"
    else:
        return 0.0, f"Neutral Vector 😐 (Normalized Index: 0.0)"

# --- Fetch Log Records with Profiler Metrics ---
def fetch_all_persisted_logs(filter_type='all'):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        if filter_type == 'mismatches':
            cursor.execute("SELECT raw_review, normalized_score, sentiment_label, ai_sentiment, ai_explanation, timestamp, local_latency, ai_latency FROM review_logs ORDER BY id DESC")
            all_rows = cursor.fetchall()
            conn.close()
            
            mismatches = []
            for row in all_rows:
                local_lbl = "Neutral"
                if "Positive" in row[2]: local_lbl = "Positive"
                elif "Negative" in row[2]: local_lbl = "Negative"
                
                ai_lbl = "Neutral"
                if row[3] and "Positive" in row[3]: ai_lbl = "Positive"
                elif row[3] and "Negative" in row[3]: ai_lbl = "Negative"
                
                if local_lbl != ai_lbl:
                    mismatches.append(row)
            return mismatches[:10]
            
        else:
            cursor.execute("SELECT raw_review, normalized_score, sentiment_label, ai_sentiment, ai_explanation, timestamp, local_latency, ai_latency FROM review_logs ORDER BY id DESC LIMIT 5")
            rows = cursor.fetchall()
            conn.close()
            return rows
    except Exception as e:
        print(f"❌ Read execution error tracking log: {e}")
        return []

# --- Upgraded Metrics Aggregator with Performance Telemetry ---
def calculate_live_sentiment_ratios():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT sentiment_label, ai_sentiment, local_latency, ai_latency FROM review_logs")
        rows = cursor.fetchall()
        conn.close()
        
        total = len(rows)
        if total < 1:
            return {
                "total": 0, 
                "pos_percent": 0.0, "neg_percent": 0.0, "neu_percent": 0.0,
                "ai_pos_percent": 0.0, "ai_neg_percent": 0.0, "ai_neu_percent": 0.0,
                "alignment_rate": 100.0,
                "avg_local_latency": 0.0,
                "avg_ai_latency": 0.0
            }
            
        pos_count = sum(1 for row in rows if "Positive" in row[0])
        neg_count = sum(1 for row in rows if "Negative" in row[0])
        neu_count = total - (pos_count + neg_count)
        
        ai_pos_count = sum(1 for row in rows if row[1] and "Positive" in row[1])
        ai_neg_count = sum(1 for row in rows if row[1] and "Negative" in row[1])
        ai_neu_count = sum(1 for row in rows if row[1] and "Neutral" in row[1])
        
        agreement_count = 0
        total_local_lat = 0.0
        total_ai_lat = 0.0
        valid_ai_lat_count = 0
        
        for row in rows:
            local_lbl = "Neutral"
            if "Positive" in row[0]: local_lbl = "Positive"
            elif "Negative" in row[0]: local_lbl = "Negative"
            
            ai_lbl = "Neutral"
            if row[1] and "Positive" in row[1]: ai_lbl = "Positive"
            elif row[1] and "Negative" in row[1]: ai_lbl = "Negative"
            
            if local_lbl == ai_lbl:
                agreement_count += 1
                
            total_local_lat += row[2] if row[2] else 0.0
            if row[3] and row[3] > 0:
                total_ai_lat += row[3]
                valid_ai_lat_count += 1
                
        alignment_rate = round((agreement_count / total) * 100, 1)
        avg_local = round(total_local_lat / total, 3)
        avg_ai = round(total_ai_lat / valid_ai_lat_count, 1) if valid_ai_lat_count > 0 else 0.0
        
        return {
            "total": total, 
            "pos_percent": round((pos_count / total) * 100, 1), 
            "neg_percent": round((neg_count / total) * 100, 1), 
            "neu_percent": round((neu_count / total) * 100, 1),
            "ai_pos_percent": round((ai_pos_count / total) * 100, 1), 
            "ai_neg_percent": round((ai_neg_count / total) * 100, 1), 
            "ai_neu_percent": round((ai_neu_count / total) * 100, 1),
            "alignment_rate": alignment_rate,
            "avg_local_latency": avg_local,
            "avg_ai_latency": avg_ai
        }
    except Exception as e:
        print(f"❌ Aggregator math evaluation exception: {e}")
        return {
            "total": 0, 
            "pos_percent": 0.0, "neg_percent": 0.0, "neu_percent": 0.0,
            "ai_pos_percent": 0.0, "ai_neg_percent": 0.0, "ai_neu_percent": 0.0,
            "alignment_rate": 100.0,
            "avg_local_latency": 0.0,
            "avg_ai_latency": 0.0
        }

@app.route('/')
def home():
    filter_type = request.args.get('filter', 'all')
    historical_records = fetch_all_persisted_logs(filter_type)
    stats_data = calculate_live_sentiment_ratios()
    return render_template('index.html', history=historical_records, stats=stats_data, filter=filter_type)

@app.route('/analyze', methods=['POST'])
def analyze():
    raw_payload = request.form.get('review', '')
    filter_type = request.args.get('filter', 'all')
    
    if not raw_payload.strip():
        historical_records = fetch_all_persisted_logs(filter_type)
        stats_data = calculate_live_sentiment_ratios()
        return render_template('index.html', review_text="Empty Payload Logs Detected", sentiment="Null Input Error Exception ❌", history=historical_records, stats=stats_data, filter=filter_type)
        
    # Profile Local Lexicon Engine Execution Speed
    t0_local = time.perf_counter()
    cleaned_payload = advanced_text_preprocessing_pipeline(raw_payload)
    score_idx, local_sentiment_result = evaluate_negation_sentiment_engine(cleaned_payload)
    t1_local = time.perf_counter()
    local_latency_ms = round((t1_local - t0_local) * 1000, 4) # Measure in high-precision ms
    
    # Profile Gemini Cloud LLM Network Transaction Speed
    t0_ai = time.perf_counter()
    ai_label, ai_explanation = call_gemini_semantic_ai(raw_payload)
    t1_ai = time.perf_counter()
    ai_latency_ms = round((t1_ai - t0_ai) * 1000, 2) # Measure in high-precision ms
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO review_logs (raw_review, normalized_score, sentiment_label, ai_sentiment, ai_explanation, local_latency, ai_latency) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (raw_payload, score_idx, local_sentiment_result, ai_label, ai_explanation, local_latency_ms, ai_latency_ms)
        )
        conn.commit()
        conn.close()
        
        print("\n" + "="*75)
        print("🔬 [NLP HYBRID ENGINE LOG - WEEK 6 DAY 4 - PERFORMANCE PROFILER]")
        print(f"📥 Input Text: \"{raw_payload[:40]}...\"")
        print(f"⚙️ Local Engine (Speed: {local_latency_ms:.4f} ms) -> Result: {local_sentiment_result}")
        print(f"☁️ Cloud LLM    (Speed: {ai_latency_ms:.2f} ms) -> Result: {ai_label}")
        print(f"📊 Speed Ratio (AI/Local): ~{round(ai_latency_ms / (local_latency_ms if local_latency_ms > 0 else 0.001)):,}x Speedup Factor")
        print("="*75 + "\n")
    except Exception as db_err:
        print(f"❌ Dual-Engine DB Commit Exception: {db_err}")
        
    historical_records = fetch_all_persisted_logs(filter_type)
    stats_data = calculate_live_sentiment_ratios()
    
    return render_template(
        'index.html', 
        review_text=raw_payload, 
        sentiment=local_sentiment_result, 
        ai_sentiment=ai_label, 
        ai_explanation=ai_explanation, 
        history=historical_records, 
        stats=stats_data,
        filter=filter_type,
        current_local_latency=local_latency_ms,
        current_ai_latency=ai_latency_ms
    )

@app.route('/export')
def export_csv_file():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, raw_review, normalized_score, sentiment_label, ai_sentiment, ai_explanation, local_latency, ai_latency, timestamp FROM review_logs ORDER BY id DESC")
        rows = cursor.fetchall()
        conn.close()
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['ID', 'Raw Review', 'Local Normalized Score', 'Local Sentiment Label', 'AI Cloud Sentiment', 'AI Explanation', 'Local Latency (ms)', 'AI Latency (ms)', 'Timestamp'])
        writer.writerows(rows)
        
        output.seek(0)
        return send_file(
            io.BytesIO(output.getvalue().encode('utf-8')),
            mimetype='text/csv',
            as_attachment=True,
            download_name='hybrid_review_latency_logs.csv'
        )
    except Exception as err:
        print(f"❌ CSV Export Failure: {err}")
        return "System Export Violation Exception ❌", 500

@app.route('/clear', methods=['POST'])
def clear_logs():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM review_logs")
        conn.commit()
        conn.close()
    except Exception as err:
        print(f"❌ DB Purge Error: {err}")
    return home()

if __name__ == '__main__':
    app.run(debug=True)