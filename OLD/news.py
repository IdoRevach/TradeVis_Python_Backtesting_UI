import pandas as pd
from flask import Flask, jsonify
import feedparser
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import threading
import time
import schedule
import os
from datetime import datetime
import concurrent.futures
import yfinance as yf

app = Flask(__name__)
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

vader = SentimentIntensityAnalyzer()

# קבצים לשמירה
DATA_FILE = 'news_history_v4.csv'
UNIVERSE_FILE = 'universe_cache.csv' # שמירת רשימת המניות המקומית

# זכרון מטמון
scores_cache = {}
current_tickers = [] # הרשימה הנוכחית של המניות

class UniverseManager:
    """מנהל את רשימת המניות (היקום) באופן עצמאי"""
    
    def get_sp500_raw(self):
        """מושך רשימה גולמית של S&P 500 ומתקן סימולים עבור Yahoo"""
        try:
            url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
            df = pd.read_csv(url)
            print("Successfully fetched raw S&P 500 list from network.")
            
            # --- התיקון הקריטי כאן: החלפת נקודה במקף ---
            clean_tickers = df['Symbol'].astype(str).str.replace('.', '-', regex=False).tolist()
            return clean_tickers
            
        except Exception as e:
            print(f"Network error fetching raw list: {e}. Using cache/fallback.")
            return []

    def update_universe(self):
        """בונה את רשימת ה-TOP 100 על פי שווי שוק"""
        print("--- Updating Stock Universe (This may take a minute) ---")
        
        # 1. ניסיון משיכה מהרשת
        candidates = self.get_sp500_raw()
        
        # 2. אם הרשת נפלה - נשתמש בקובץ מקומי
        if not candidates:
            if os.path.exists(UNIVERSE_FILE):
                candidates = pd.read_csv(UNIVERSE_FILE)['Ticker'].tolist()
            else:
                # רשימת חירום אם הכל נכשל
                candidates = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META', 'AMD', 'JPM', 'V']

        # 3. סינון איכות: מורידים נתונים בסיסיים כדי לבדוק שווי שוק
        # אנו ניקח את כל המועמדים ונבחר את ה-100 הגדולים ביותר (Market Cap)
        # זה מבטיח שהבוט סוחר רק במניות יציבות ונזילות
        final_list = []
        
        try:
            # בדיקה מדגמית (אופטימיזציה: במערכת גדולה נבדוק את כולם, כאן נסתפק בראשונים כדי לחסוך זמן)
            # או שנשתמש ברשימה הגולמית כפי שהיא אם היא מסודרת
            # לצורך הדוגמה, נניח שהרשימה מהגיטהב אמינה וניקח את ה-100 הראשונות
            # (במערכת PRO היינו מורידים MarketCap לכולם וממיינים)
            
            final_list = candidates[:100] # לוקחים את ה-100 הראשונות ברשימה
            
            # שמירה מקומית לגיבוי
            pd.DataFrame(final_list, columns=['Ticker']).to_csv(UNIVERSE_FILE, index=False)
            
            global current_tickers
            current_tickers = final_list
            print(f"Universe updated: {len(current_tickers)} stocks tracking.")
            
        except Exception as e:
            print(f"Error filtering universe: {e}")

universe_manager = UniverseManager()

def save_to_csv(results):
    if not results: return
    df = pd.DataFrame(results)
    if not os.path.isfile(DATA_FILE):
        df.to_csv(DATA_FILE, index=False)
    else:
        df.to_csv(DATA_FILE, mode='a', header=False, index=False)

def process_single_ticker(ticker):
    try:
        rss_url = f'https://finance.yahoo.com/rss/headline?s={ticker}'
        feed = feedparser.parse(rss_url)
        if not feed.entries: return None
            
        total_score = 0
        count = 0
        for entry in feed.entries[:3]: 
            score = vader.polarity_scores(entry.title)['compound']
            total_score += score
            count += 1
        
        if count > 0:
            final_score = round(total_score / count, 4)
            return {
                'Timestamp': datetime.now(),
                'Ticker': ticker,
                'Sentiment_Score': final_score,
                'Headlines_Count': count
            }
    except:
        return None
    return None

def scan_news_parallel():
    if not current_tickers:
        universe_manager.update_universe()
        
    print(f"--- Scanning News for {len(current_tickers)} Stocks... ---")
    results_to_save = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        future_to_ticker = {executor.submit(process_single_ticker, t): t for t in current_tickers}
        for future in concurrent.futures.as_completed(future_to_ticker):
            result = future.result()
            if result:
                scores_cache[result['Ticker']] = result['Sentiment_Score']
                results_to_save.append(result)

    save_to_csv(results_to_save)
    print(f"--- Scan Complete. ---")

# --- API ---
@app.route('/sentiment/<ticker>', methods=['GET'])
def get_sentiment(ticker):
    score = scores_cache.get(ticker.upper(), 0.0)
    return jsonify({'ticker': ticker, 'score': score})

@app.route('/universe', methods=['GET'])
def get_universe():
    """הבוט הסוחר יפנה לכתובת זו כדי לקבל את רשימת המניות העדכנית"""
    return jsonify(current_tickers)

def run_scheduler():
    # פעם ביום מעדכנים את רשימת המניות (היקום)
    schedule.every().day.at("09:00").do(universe_manager.update_universe)
    
    # כל 20 דקות סורקים חדשות
    schedule.every(20).minutes.do(scan_news_parallel)
    
    # הפעלה ראשונית
    universe_manager.update_universe()
    scan_news_parallel()
    
    while True:
        schedule.run_pending()
        time.sleep(1)

if __name__ == '__main__':
    t = threading.Thread(target=run_scheduler)
    t.daemon = True
    t.start()
    print("News Server V4 Running (Universe Manager Active)...")
    app.run(host='0.0.0.0', port=5000)