import pandas as pd
import numpy as np
import yfinance as yf
import pandas_datareader.data as web
import tensorflow as tf
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K
from sqlalchemy import create_engine, text
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import urllib
import os
import time
import requests
import json
import joblib # 關鍵：用來讀取 Scaler
import glob   # 用來搜尋模型檔案
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

print("🚀 啟動 DailyTrader V7.0 (Ensemble + Aggressive Strategy)...")

# ==============================================================================
# 0. 參數設定 (與 V7.0 訓練代碼一致)
# ==============================================================================
LINE_CHANNEL_TOKEN = "4P/Bx3DigqkrmYDUd5YEZGgYAx0HiNMpNNAaN14FUirLtGQPnkk/N1+pNpD1D4hRIVfAcm5ldu/M7NW/lyqhSJ VRxHI11Yb+zUpbR1f/euTDBa/4zrChmYl6WGd9w9gC2bNofK0kDftetdPsqrX+IAdB04t89/1O/w1cDnyilFU=KlEh0GklcKRyKv5WJ8vxyofibabzmOuCRqpL9eijptyHl8Yc5wxGx910jfZvYWIVfAcm5ldu/M7NW/lyqhSJ VRxHI11Yb+zUpbR1f/euQTA8QgvfIGQKIfLAosMzx88mv90u/oqoQb1EAhORP3sgdB04t89/1O/w1cDnyilFU="
LINE_USER_ID = "U0796bba6d4456aba73b578439a32eb90"

# 資料庫連線
DB_SERVER = 'localhost'
DB_NAME = 'quant_db'
DRIVER = 'ODBC Driver 17 for SQL Server'

# 策略參數
SIGMOID_SENSITIVITY = 210  # 高敏感度
MOMENTUM_FACTOR = 2.0      # 一階動能權重
ACCEL_FACTOR = 0.25        # 二階加速度權重
RISK_BUDGET_CVAR = 0.10    # cvar
CVAR_WINDOW = 60           # 風控回顧窗口

# 模型資料夾
MODEL_DIR = 'saved_models_final'

# ==============================================================================
# 1. 基礎函數與類別
def send_line_message(msg):
    url = 'https://api.line.me/v2/bot/message/push'
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {LINE_CHANNEL_TOKEN}'}
    payload = {"to": LINE_USER_ID, "messages": [{"type": "text", "text": msg}]}
    try:
        requests.post(url, headers=headers, data=json.dumps(payload))
        print("LINE 通知已發送")
    except Exception as e:
        print(f"LINE 發送失敗: {e}")

# 自定義 Attention 層
@tf.keras.utils.register_keras_serializable()
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(name='att_w', shape=(input_shape[-1], 1), initializer='normal', trainable=True)
        self.b = self.add_weight(name='att_b', shape=(input_shape[1], 1), initializer='zeros', trainable=True)
        super(Attention, self).build(input_shape)
    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)

# ==============================================================================
# 2. 載入 "大腦" (Scalers + 5 Models)
# ==============================================================================
print(" 載入模型")

if not os.path.exists(MODEL_DIR):
    err_msg = f" 找不到模型資料夾: {MODEL_DIR}。"
    print(err_msg)
    send_line_message(err_msg)
    exit()

try:
    # 1. 載入 Scaler
    scaler_x = joblib.load(os.path.join(MODEL_DIR, 'scaler_x.pkl'))
    scaler_y = joblib.load(os.path.join(MODEL_DIR, 'scaler_y.pkl'))
    
    # 2. 載入所有模型 (.keras 檔案)
    model_files = glob.glob(os.path.join(MODEL_DIR, '*.keras'))
    models = []
    for f in model_files:
        model = tf.keras.models.load_model(f, custom_objects={'Attention': Attention})
        models.append(model)
    
    if len(models) == 0:
        raise FileNotFoundError("資料夾內沒有 .keras 模型檔案")
        
    print(f"成功載入 {len(models)} 個集成模型 與 Scalers")

except Exception as e:
    err_msg = f" 模型載入失敗: {e}"
    print(err_msg)
    send_line_message(err_msg)
    exit()

# ==============================================================================
# 3. 資料庫連線
try:
    params = urllib.parse.quote_plus(f"DRIVER={{{DRIVER}}};SERVER={DB_SERVER};DATABASE={DB_NAME};Trusted_Connection=yes;TrustServerCertificate=yes;")
    engine = create_engine(f"mssql+pyodbc:///?odbc_connect={params}")
    print(" 資料庫連線成功")
    DB_CONNECTED = True
except Exception as e:
    print(f" 資料庫連線失敗 (將無法讀取歷史狀態): {e}")
    DB_CONNECTED = False
    engine = None

# ==============================================================================
# 4. 特徵工程
print("下載市場數據")
try:
    # 抓取稍微長一點的時間，確保 Rolling Window 足夠
    start_date = (datetime.now() - timedelta(days=200)).strftime('%Y-%m-%d')
    
    tickers = {
        'Gold': 'GC=F', 'USD': 'DX-Y.NYB', 'VIX': '^VIX', 
        'Nominal_Rate': '^TNX', 'Copper': 'HG=F', 'JPY': 'JPY=X'
    }
    
    raw_data = yf.download(list(tickers.values()), start=start_date, progress=False, auto_adjust=False)
    
    # 處理 MultiIndex
    if isinstance(raw_data.columns, pd.MultiIndex):
        src = raw_data['Adj Close'] if 'Adj Close' in raw_data.columns else raw_data['Close']
        # 嘗試抓 Volume
        if 'Volume' in raw_data.columns and 'GC=F' in raw_data['Volume'].columns:
            vol_src = raw_data['Volume']['GC=F']
        else:
            vol_src = None
    else:
        src = raw_data['Adj Close'] if 'Adj Close' in raw_data.columns else raw_data['Close']
        vol_src = raw_data['Volume'] if 'Volume' in raw_data.columns else None

    df = pd.DataFrame(index=raw_data.index)
    for name, ticker in tickers.items():
        if ticker in src.columns:
            df[name] = src[ticker]
        else:
            df[name] = np.nan
            
    if vol_src is not None:
        df['Gold_Vol'] = vol_src
    else:
        df['Gold_Vol'] = 0

    # 抓取 FRED
    try:
        spread_data = web.DataReader('T10Y2Y', 'fred', start=start_date)
        spread_data.columns = ['Yield_Spread']
        inflation_data = web.DataReader('T10YIE', 'fred', start=start_date)
        inflation_data.columns = ['Inflation_Expectation']
        df = df.join([spread_data, inflation_data])
    except:
        print("數據下載失敗，使用預設值")
        df['Yield_Spread'] = 0.0
        df['Inflation_Expectation'] = 2.0

    df = df.ffill().dropna()
    
    # 特徵工程
    df['Real_Rate'] = df['Nominal_Rate'] - df['Inflation_Expectation']
    df['Delta_Real_Rate'] = df['Real_Rate'].diff()
    
    window = 60
    df['VIX_Mean'] = df['VIX'].rolling(window=window).mean()
    df['VIX_Std']  = df['VIX'].rolling(window=window).std()
    df['VIX_Z_Score'] = ((df['VIX'] - df['VIX_Mean']) / df['VIX_Std']) # 當天值
    
    df['Gold_USD_Corr'] = df['Gold'].rolling(window=window).corr(df['USD'])
    df['Copper_Gold_Ratio'] = df['Copper'] / df['Gold']
    
    # V7.0 新增特徵
    df['DXY_Return'] = df['USD'].pct_change()
    df['DXY_Momentum'] = df['DXY_Return'].rolling(5).mean()
    df['Vol_Change'] = df['Gold_Vol'].pct_change().replace([np.inf, -np.inf], 0)
    df['Vol_Trend'] = df['Vol_Change'].rolling(10).mean()
    
    ma_window = 20
    df['MA_20'] = df['Gold'].rolling(window=ma_window).mean()
    df['Bias_Ratio'] = (df['Gold'] - df['MA_20']) / df['MA_20']
    
    def calculate_rsi(data, window=14):
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    df['RSI'] = calculate_rsi(df['Gold'])
    
    # 基本面因子
    try:
        Y_reg = df['Gold'].pct_change()
        X_reg = sm.add_constant(df['Delta_Real_Rate'])
        rolling_model = RollingOLS(Y_reg, X_reg, window=60)
        r_res = rolling_model.fit()
        df['Gold_Rate_Delta'] = r_res.params['Delta_Real_Rate']
        df['Fund_Implied_Return'] = df['Delta_Real_Rate'] * df['Gold_Rate_Delta']
    except:
        df['Fund_Implied_Return'] = 0

    # 取最後一段數據進行預測
    feature_cols = [
        'Real_Rate', 'Delta_Real_Rate', 'Yield_Spread', 
        'VIX_Z_Score', 'Gold_USD_Corr', 'Copper_Gold_Ratio', 'JPY', 
        'Bias_Ratio', 'RSI', 'Fund_Implied_Return', 
        'DXY_Momentum', 'Vol_Trend'
    ]
    
    # 檢查是否有 NaN
    df_final = df[feature_cols].dropna().tail(90) # 取長一點
    if len(df_final) < 60:
        raise ValueError("有效數據不足，無法進行預測")

except Exception as e:
    err_msg = f"數據處理失敗: {e}"
    print(err_msg)
    send_line_message(err_msg)
    exit()

# ===============================5. AI 預測===============================================

# 1. 自動偵測模型需要的 Window Size
# model.input_shape 通常是 (None, Window_Size, Features)
# 我們取 index 1 就是 Window Size
required_window = models[0].input_shape[1] 
print(f"偵測到模型需要的 Window Size: {required_window} 天")

# 2. 根據偵測結果截取數據
if len(df_final) < required_window:
    raise ValueError(f"數據不足")

X_raw = df_final[feature_cols].values[-required_window:] # 自動取最後 N 天

# 3. 標準化 & 預測
X_scaled = scaler_x.transform(X_raw)
X_input = np.array([X_scaled]) 

predictions = []
for model in models:
    pred = model.predict(X_input, verbose=0)
    predictions.append(pred[0][0])

# 標準化
X_scaled = scaler_x.transform(X_raw)
X_input = np.array([X_scaled]) # (1, 60, 12)

# 讓 5 個模型分別預測
predictions = []
for model in models:
    # 預測
    pred = model.predict(X_input, verbose=0) # (1, 1)
    predictions.append(pred[0][0])

# 取平均 (Soft Voting)
avg_pred_scaled = np.mean(predictions)
# 反標準化
pred_return = scaler_y.inverse_transform([[avg_pred_scaled]])[0][0]

print(f"預測結果: {pred_return:.6f} (Raw)")


#============================================= 6. 策略邏輯 & 績效比對 =============================================
print("⚖️ 執行策略邏輯與績效結算...")

# 1. 讀取今日市場價格
current_gold_price = df['Gold'].iloc[-1]
current_usd_price = df['USD'].iloc[-1]

last_row = df_final.iloc[-1]
vix_z = last_row['VIX_Z_Score']
fund_signal = last_row['Fund_Implied_Return']

# 2. 初始化帳戶狀態 (預設值 - 若無歷史紀錄則用此值)
# AI 帳戶
current_equity = 1_000_000.0
prev_w_g = 0.0
prev_w_d = 1.0
prev_prediction = 0.0
prev_momentum = 0.0

# 對照組帳戶
prev_bench_equity = 1_000_000.0     # 基準 (75% USD + 25% Gold)
prev_gold_only_equity = 1_000_000.0 # 全倉黃金

# 上次價格 (用來算今日漲跌)
last_p_g = current_gold_price
last_p_u = current_usd_price

# 3. 從 SQL 讀取「昨日」狀態
if DB_CONNECTED:
    try:
        with engine.connect() as conn:
            # 讀取最後一筆紀錄
            prev_data = pd.read_sql("SELECT TOP 1 * FROM account_balance ORDER BY Date DESC", conn)
            
            if not prev_data.empty:
                # 載入 AI 狀態
                current_equity = float(prev_data.iloc[0]['Equity_AI'])
                prev_w_g = float(prev_data.iloc[0]['Weight_Gold'])
                prev_w_d = float(prev_data.iloc[0]['Weight_USD'])
                
                # 載入對照組狀態 (如果欄位存在)
                if 'Equity_Benchmark' in prev_data.columns:
                    prev_bench_equity = float(prev_data.iloc[0]['Equity_Benchmark'])
                if 'Equity_Gold_Only' in prev_data.columns:
                    prev_gold_only_equity = float(prev_data.iloc[0]['Equity_Gold_Only'])
                
                # 載入昨日價格
                last_p_g = float(prev_data.iloc[0]['Price_Gold'])
                last_p_u = float(prev_data.iloc[0]['Price_USD'])
                
                # 載入 AI 記憶 (預測值與動能)
                if 'AI_Pred' in prev_data.columns:
                    prev_prediction = float(prev_data.iloc[0]['AI_Pred'])
                if 'AI_Momentum' in prev_data.columns:
                    prev_momentum = float(prev_data.iloc[0]['AI_Momentum'])

    except Exception as e:
        print(f"⚠️ 讀取歷史狀態失敗 (將以初始資金 100萬 計算): {e}")

# 4. 計算「今日」報酬率 (Mark-to-Market)
# 如果是第一天執行，報酬率設為 0
if last_p_g > 0 and last_p_u > 0:
    ret_gold = (current_gold_price - last_p_g) / last_p_g
    ret_usd = (current_usd_price - last_p_u) / last_p_u
else:
    ret_gold = 0.0
    ret_usd = 0.0

# --- A. 結算 AI 帳戶 ---
port_ret = (prev_w_g * ret_gold) + (prev_w_d * ret_usd)
current_equity = current_equity * (1 + port_ret)

# --- B. 結算 Benchmark (75% 現金 + 25% 黃金) ---
# 假設現金有 3% 年化利息 (每日約 0.00012)
rf_daily = 0.03 / 252 
bench_ret = (0.75 * (ret_usd + rf_daily)) + (0.25 * ret_gold)
final_bench_equity = prev_bench_equity * (1 + bench_ret)

# --- C. 結算 Buy & Hold Gold ---
final_gold_only_equity = prev_gold_only_equity * (1 + ret_gold)

# 5. 生成明日交易訊號 (AI 決策核心)
# 計算微分
momentum = pred_return - prev_prediction
acceleration = momentum - prev_momentum

# 合成訊號
ai_score = pred_return + (momentum * MOMENTUM_FACTOR) + (acceleration * ACCEL_FACTOR)

# Sigmoid & 權重
def get_sigmoid_weight(score, sensitivity=200):
    return 1 / (1 + np.exp(-score * sensitivity))

raw_weight = get_sigmoid_weight(ai_score, sensitivity=SIGMOID_SENSITIVITY)

# 智能濾網
if fund_signal < 0:
    if ai_score > 0.005: raw_weight *= 0.95 
    else: raw_weight *= 0.8

# 目標倉位
target_w_g = np.clip(raw_weight, 0.0, 1.0) # 允許滿倉

# 恐慌濾網
risk_msg = "正常"
if vix_z > 2.0:
    if ai_score < 0:
        target_w_g = 0.0 
        risk_msg = "⚠️ VIX恐慌且趨勢向下 -> 清倉"
    else:
        risk_msg = "⚠️ VIX恐慌但趨勢向上 -> 續抱"

target_w_d = 1.0 - target_w_g

# 扣除 AI 換倉成本 (對照組通常不計頻繁交易成本)
turnover = abs(target_w_g - prev_w_g)
cost = turnover * 0.0005 * current_equity
final_equity = current_equity - cost

# ==============================================================================
# 7. 更新資料庫 & 發送通知 (含比對)
# ==============================================================================
today_str = datetime.now().strftime('%Y-%m-%d')

if DB_CONNECTED:
    try:
        sql_data = {
            'Date': today_str,
            'Equity_AI': float(final_equity),
            'Equity_Benchmark': float(final_bench_equity),   # 新增
            'Equity_Gold_Only': float(final_gold_only_equity), # 新增
            'Weight_Gold': float(target_w_g),
            'Weight_USD': float(target_w_d),
            'Price_Gold': float(current_gold_price),
            'Price_USD': float(current_usd_price),
            'AI_Pred': float(pred_return),
            'AI_Momentum': float(momentum),
            'VIX_Z': float(vix_z)
        }
        
        should_write = True
        try:
            # 檢查是否重複寫入
            check = pd.read_sql(f"SELECT COUNT(*) FROM account_balance WHERE Date='{today_str}'", engine)
            if check.iloc[0,0] > 0:
                should_write = False
                print("⚠️ 今日資料已存在，跳過寫入")
        except:
            print("🆕 偵測到新資料表結構，準備建立...")

        if should_write:
            # 自動處理新欄位 (如果資料庫欄位不夠，pandas 會嘗試新增，但在 SQL Server 有時需手動 Drop Table)
            pd.DataFrame([sql_data]).to_sql('account_balance', engine, if_exists='append', index=False)
            print(f"💾 資料庫更新成功 | AI淨值: ${final_equity:,.0f}")

    except Exception as e:
        print(f"❌ SQL 寫入錯誤 (建議刪除舊表重建): {e}")

# --- 計算績效比較 ---
ai_ret_total = (final_equity / 1_000_000) - 1
bench_ret_total = (final_bench_equity / 1_000_000) - 1
gold_ret_total = (final_gold_only_equity / 1_000_000) - 1

# 計算「今日」單日損益
daily_pnl = final_equity - (current_equity / (1+port_ret)) # 概算
daily_ret_pct = (final_equity / (current_equity + cost)) - 1 # 精確版

# 產生報告
msg = f"""【=======交易日報==========】
{today_str}

帳戶淨值:
•LSTM : ${final_equity:,.0f} ({ai_ret_total:+.1%})
•基準組合: ${final_bench_equity:,.0f} ({bench_ret_total:+.1%})
•持有黃金: ${final_gold_only_equity:,.0f} ({gold_ret_total:+.1%})

市場數據:
• 黃金價格: ${current_gold_price:,.1f}
• 美元指數: {current_usd_price:.2f}
• VIX Z-Score : {vix_z:.2f} 

今日戰況:
• AI 單日: {daily_ret_pct:+.2%}
• 領先基準: {(ai_ret_total - bench_ret_total):+.2%}

模型決策:
• 預測訊號: {pred_return:+.4f}
• 綜合分數: {ai_score:.2f}
• 建議倉位: 黃金 {target_w_g:.0%} / 現金 {target_w_d:.0%}
• 風控狀態: {risk_msg}
"""

print(msg)
send_line_message(msg)