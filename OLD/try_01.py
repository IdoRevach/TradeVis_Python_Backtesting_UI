import yfinance as yf
import pandas as pd
import requests
import time
from datetime import datetime
import os
from colorama import Fore, Style, init 
from ta.momentum import RSIIndicator
from ta.trend import SMAIndicator

init(autoreset=True)

# --- הגדרות ---
SERVER_URL = "http://127.0.0.1:5000"
LOG_TRADES_FILE = 'trades_log_v4.csv'

# פרמטרים
INITIAL_CAPITAL = 100000
MAX_POSITIONS = 5
POSITION_SIZE = 0.18
RSI_PERIOD = 14
SMA_PERIOD = 50
SENTIMENT_THRESHOLD = 0.1
MIN_TOTAL_SCORE = 0.55 # הורדנו מעט את הרף כדי לתפוס הזדמנויות

def get_universe_from_server():
    """מושך את רשימת המניות העדכנית מהשרת שלנו"""
    try:
        print("Fetching stock universe from server...")
        response = requests.get(f"{SERVER_URL}/universe", timeout=5)
        if response.status_code == 200:
            tickers = response.json()
            print(f"Success! Server provided {len(tickers)} stocks.")
            return tickers
        else:
            print("Server error. Using backup list.")
            return []
    except Exception as e:
        print(f"Connection error: {e}. Is the server running?")
        return []

# טעינה ראשונית
TICKERS = get_universe_from_server()
if not TICKERS:
    # רשימת חירום למקרה שהשרת למטה בהפעלה
    TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']

class PaperAccount:
    def __init__(self):
        self.balance = INITIAL_CAPITAL
        self.positions = {} 
        
        if not os.path.exists(LOG_TRADES_FILE):
            pd.DataFrame(columns=['Exit_Time', 'Ticker', 'Entry_Price', 'Exit_Price', 
                                  'Shares', 'PnL', 'PnL_Percent', 'Exit_Reason']).to_csv(LOG_TRADES_FILE, index=False)

    def buy(self, ticker, price, sentiment):
        if len(self.positions) >= MAX_POSITIONS: return False
        if ticker in self.positions: return False
        
        amount = min(self.balance, INITIAL_CAPITAL * POSITION_SIZE)
        shares = int(amount / price)
        
        if shares > 0:
            self.balance -= (shares * price)
            self.positions[ticker] = {
                'entry_price': price,
                'shares': shares,
                'sentiment': sentiment
            }
            print(f"{Fore.GREEN}>>> [BUY] {ticker}: {shares} shares @ ${price:.2f}{Style.RESET_ALL}")
            return True
        return False

    def sell(self, ticker, price, reason):
        if ticker not in self.positions: return
        
        pos = self.positions[ticker]
        revenue = pos['shares'] * price
        cost = pos['shares'] * pos['entry_price']
        pnl = revenue - cost
        pnl_pct = (pnl / cost) * 100
        
        self.balance += revenue
        
        # לוג
        record = {
            'Exit_Time': datetime.now(), 'Ticker': ticker,
            'Entry_Price': pos['entry_price'], 'Exit_Price': price,
            'Shares': pos['shares'], 'PnL': round(pnl, 2),
            'PnL_Percent': round(pnl_pct, 2), 'Exit_Reason': reason
        }
        pd.DataFrame([record]).to_csv(LOG_TRADES_FILE, mode='a', header=False, index=False)
        
        color = Fore.GREEN if pnl > 0 else Fore.RED
        print(f"{Fore.MAGENTA}<<< [SELL] {ticker}: ${pnl:.2f} ({pnl_pct:.2f}%) | {reason}{Style.RESET_ALL}")
        del self.positions[ticker]

account = PaperAccount()

def get_server_sentiment(ticker):
    try:
        response = requests.get(f"{SERVER_URL}/sentiment/{ticker}", timeout=0.1) # Timeout קצר מאוד למהירות
        if response.status_code == 200:
            return response.json()['score']
        return 0.0
    except:
        return 0.0

def analyze_market_batch():
    # עדכון רשימת המניות מהשרת פעם ביום (אופציונלי, כרגע נשאר עם הרשימה שנטענה)
    # כאן אנו מורידים Batch של כל ה-100 בבת אחת
    print(f"\n--- Batch Scan ({len(TICKERS)} Stocks) | Balance: ${account.balance:.0f} ---")
    
    try:
        data = yf.download(TICKERS, period="5d", interval="15m", group_by='ticker', threads=True, progress=False)
    except:
        return

    opportunities = []

    for ticker in TICKERS:
        try:
            # חילוץ נתונים
            if isinstance(data.columns, pd.MultiIndex):
                if ticker not in data.columns.get_level_values(0): continue
                df = data[ticker].copy()
            else:
                 # טיפול במקרה של מניה בודדת
                 if ticker == TICKERS[0]: df = data
                 else: continue

            df = df.dropna(subset=['Close'])
            if len(df) < SMA_PERIOD: continue

            price = df['Close'].iloc[-1]
            
            # בדיקת יציאה (Sell)
            if ticker in account.positions:
                entry = account.positions[ticker]['entry_price']
                if price < entry * 0.98: account.sell(ticker, price, "Stop Loss")
                elif price > entry * 1.05: account.sell(ticker, price, "Take Profit")
                continue

            # בדיקת כניסה (Buy)
            # אופטימיזציה: קודם כל בודקים סנטימנט מהר (יש Cache בשרת)
            sentiment = get_server_sentiment(ticker)
            if sentiment < SENTIMENT_THRESHOLD: continue # דילוג מהיר אם אין חדשות טובות

            # רק אם יש חדשות, מחשבים אינדיקטורים כבדים
            rsi = RSIIndicator(close=df['Close'], window=RSI_PERIOD).rsi().iloc[-1]
            sma = SMAIndicator(close=df['Close'], window=SMA_PERIOD).sma_indicator().iloc[-1]
            
            if price <= sma: continue
            
            # חישוב ניקוד
            tech_score = rsi / 100
            news_score = (sentiment + 1) / 2
            total = (tech_score * 0.4) + (news_score * 0.6)
            
            if total > MIN_TOTAL_SCORE:
                opportunities.append((ticker, total, price, sentiment))

        except Exception:
            continue

    # ביצוע עסקאות
    opportunities.sort(key=lambda x: x[1], reverse=True)
    if opportunities:
        print(f"{Fore.YELLOW}Top Picks: {[x[0] for x in opportunities[:3]]}{Style.RESET_ALL}")
        for opp in opportunities:
            account.buy(opp[0], opp[2], opp[3])

if __name__ == '__main__':
    print(f"{Fore.CYAN}Starting S&P 100 Algo (Synced with Server)...{Style.RESET_ALL}")
    try:
        while True:
            analyze_market_batch()
            print("Wait 60s...")
            time.sleep(60)
    except KeyboardInterrupt:
        print("Stopped.")