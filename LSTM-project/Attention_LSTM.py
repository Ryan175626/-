# ==============================================================================
# 0. 核心設定與套件匯入
# ==============================================================================
import pandas as pd
import numpy as np
import yfinance as yf
import pandas_datareader.data as web
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import random
import os
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow.keras.backend as K
import optuna
from optuna.samplers import TPESampler
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import joblib

# 設定繪圖風格
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (12, 6)

# 鎖定隨機種子 (確保可重現性)
def set_seeds(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

set_seeds(42)

# ==============================================================================
# 1. 數據下載與特徵工程 (V6.0: 含量能與 DXY 動能)
# ==============================================================================
START_DATE = '2000-01-01'
END_DATE = datetime.today().strftime('%Y-%m-%d')

print("📥 下載資產數據...")
tickers = {
    'Gold': 'GC=F', 'USD': 'DX-Y.NYB', 'VIX': '^VIX', 
    'Nominal_Rate': '^TNX', 'Copper': 'HG=F', 'JPY': 'JPY=X'
}

raw_data = yf.download(list(tickers.values()), start=START_DATE, end=END_DATE, progress=False, auto_adjust=False)

# 處理 MultiIndex 格式
if isinstance(raw_data.columns, pd.MultiIndex):
    src = raw_data['Adj Close'] if 'Adj Close' in raw_data.columns else raw_data['Close']
    # 抓取黃金成交量
    if 'Volume' in raw_data.columns and 'GC=F' in raw_data['Volume'].columns:
        vol_src = raw_data['Volume']['GC=F']
    else:
        vol_src = None
else:
    src = raw_data['Adj Close'] if 'Adj Close' in raw_data.columns else raw_data['Close']
    vol_src = raw_data['Volume'] if 'Volume' in raw_data.columns else None

# 建立基礎 DataFrame
df = pd.DataFrame(index=raw_data.index)
for name, ticker in tickers.items():
    if ticker in src.columns:
        df[name] = src[ticker]
    else:
        df[name] = np.nan

# 填入成交量
df['Gold_Vol'] = vol_src if vol_src is not None else 0

print("📥 下載 FRED 總經數據...")
try:
    spread_data = web.DataReader('T10Y2Y', 'fred', start=START_DATE, end=END_DATE)
    spread_data.columns = ['Yield_Spread']
    inflation_data = web.DataReader('T10YIE', 'fred', start=START_DATE, end=END_DATE)
    inflation_data.columns = ['Inflation_Expectation']
    df = df.join([spread_data, inflation_data])
    df['Yield_Spread'] = df['Yield_Spread'].ffill()
    df['Inflation_Expectation'] = df['Inflation_Expectation'].ffill().fillna(2.0)
except Exception as e:
    print(f"⚠️ FRED 下載失敗: {e} (使用預設值)")
    df['Yield_Spread'] = 0.0
    df['Inflation_Expectation'] = 2.0

print("⚙️ 執行特徵工程...")
df = df.ffill().dropna()

# 輔助函數: RSI
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

# A. 宏觀因子
df['Real_Rate'] = df['Nominal_Rate'] - df['Inflation_Expectation']
df['Delta_Real_Rate'] = df['Real_Rate'].diff()

# B. 風險因子 (VIX)
window = 60
df['VIX_Mean'] = df['VIX'].rolling(window=window).mean()
df['VIX_Std']  = df['VIX'].rolling(window=window).std()
df['VIX_Z_Score'] = ((df['VIX'] - df['VIX_Mean']) / df['VIX_Std']).shift(1)

# C. 相關性因子
df['Gold_USD_Corr'] = df['Gold'].rolling(window=window).corr(df['USD']).shift(1)

# D. 【新增】DXY 動能 (直接看美元強弱)
df['DXY_Return'] = df['USD'].pct_change()
df['DXY_Momentum'] = df['DXY_Return'].rolling(5).mean()

# E. 【新增】成交量趨勢 (抓大戶資金)
df['Vol_Change'] = df['Gold_Vol'].pct_change().replace([np.inf, -np.inf], 0)
df['Vol_Trend'] = df['Vol_Change'].rolling(10).mean()

# F. 其他技術指標
df['Copper_Gold_Ratio'] = df['Copper'] / df['Gold']
df['MA_20'] = df['Gold'].rolling(window=20).mean()
df['Bias_Ratio'] = (df['Gold'] - df['MA_20']) / df['MA_20']
df['RSI'] = calculate_rsi(df['Gold'])

# G. 基本面回歸殘差
try:
    Y_reg = df['Gold'].pct_change()
    X_reg = sm.add_constant(df['Delta_Real_Rate'])
    rolling_model = RollingOLS(Y_reg, X_reg, window=60)
    r_res = rolling_model.fit()
    df['Gold_Rate_Delta'] = r_res.params['Delta_Real_Rate']
    df['Fund_Implied_Return'] = (df['Delta_Real_Rate'] * df['Gold_Rate_Delta']).shift(1)
except:
    df['Fund_Implied_Return'] = 0

# H. 目標變數 (未來 5 日漲跌)
df['Target_Gold_Return_5d'] = df['Gold'].pct_change(5).shift(-5)

# 數據清洗
df_final = df.dropna()
feature_cols = [
    'Real_Rate', 'Delta_Real_Rate', 'Yield_Spread', 
    'VIX_Z_Score', 'Gold_USD_Corr', 'Copper_Gold_Ratio', 'JPY', 
    'Bias_Ratio', 'RSI', 'Fund_Implied_Return', 
    'DXY_Momentum', 'Vol_Trend'
]
target_col = 'Target_Gold_Return_5d'

# 移除無限大值
df_model = df_final[feature_cols + [target_col]].replace([np.inf, -np.inf], np.nan).dropna()
print(f"✅ 數據準備完成，樣本數: {len(df_model)}")

# ==============================================================================
# 2. 數據切分與預處理
# ==============================================================================
split_ratio = 0.5 
train_size = int(len(df_model) * split_ratio)

X_raw = df_model[feature_cols].values
y_raw = df_model[target_col].values

# 標準化
scaler_x = MinMaxScaler((0, 1))
scaler_y = MinMaxScaler((0, 1))

X_train_scaled = scaler_x.fit_transform(X_raw[:train_size])
y_train_scaled = scaler_y.fit_transform(y_raw[:train_size].reshape(-1, 1))

X_test_scaled = scaler_x.transform(X_raw[train_size:])
y_test_scaled = scaler_y.transform(y_raw[train_size:].reshape(-1, 1))

# 序列生成函數
def create_sequences(data_x, data_y, window_size):
    X, y = [], []
    for i in range(len(data_x) - window_size):
        X.append(data_x[i : i + window_size])
        y.append(data_y[i + window_size])
    return np.array(X), np.array(y)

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
# 3. Optuna 自動調參 (已修復：回歸並啟用)
# ==============================================================================
print("🤖 啟動 Optuna 尋找最佳參數...")

def objective(trial):
    # --- A. 參數採樣 ---
    tune_window = trial.suggest_int('window_size', 30, 90, step=5)
    tune_units1 = trial.suggest_int('units_1', 32, 128, step=16)
    tune_units2 = trial.suggest_int('units_2', 16, 64, step=16)
    tune_dropout = trial.suggest_float('dropout', 0.2, 0.5)
    tune_lr = trial.suggest_float('lr', 1e-5, 3e-3, log=True)
    
    # --- B. 數據準備 (只用 Train Set 內部切分) ---
    X_seq, y_seq = create_sequences(X_train_scaled, y_train_scaled, tune_window)
    val_split = int(len(X_seq) * 0.8)
    X_t, X_v = X_seq[:val_split], X_seq[val_split:]
    y_t, y_v = y_seq[:val_split], y_seq[val_split:]
    
    # --- C. 模型建置 ---
    inputs = Input(shape=(tune_window, X_train_scaled.shape[1]))
    x = LSTM(tune_units1, return_sequences=True)(inputs)
    x = Dropout(tune_dropout)(x)
    x = LSTM(tune_units2, return_sequences=True)(x)
    x = Dropout(tune_dropout)(x)
    x = Attention()(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1, activation='linear')(x)
    
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=tune_lr, clipnorm=1.0), loss='mse')
    
    # --- D. 快速試跑 ---
    history = model.fit(
        X_t, y_t,
        validation_data=(X_v, y_v),
        epochs=15, 
        batch_size=32,
        verbose=0,
        callbacks=[EarlyStopping(monitor='val_loss', patience=5)]
    )
    return min(history.history['val_loss'])

# 執行 Optuna (鎖定種子)
sampler = TPESampler(seed=42)
study = optuna.create_study(direction='minimize', sampler=sampler)
study.optimize(objective, n_trials=100) 

print(f"🎉 Optuna 最佳參數: {study.best_params}")

# ==============================================================================
# 4. 集成學習訓練 (使用 Optuna 找到的參數)
# ==============================================================================
print("🚀 啟動集成學習 (Ensemble Training)...")

# 從 Optuna 取出最佳參數
best_window = study.best_params['window_size']
best_units1 = study.best_params['units_1']
best_units2 = study.best_params['units_2']
best_dropout = study.best_params['dropout']
best_lr = study.best_params['lr']

# 重新切分數據 (使用最佳 Window)
X_train, y_train = create_sequences(X_train_scaled, y_train_scaled, best_window)
X_test, y_test   = create_sequences(X_test_scaled, y_test_scaled, best_window)

NUM_MODELS = 5
models = []
predictions = []
all_histories = [] 

for i in range(NUM_MODELS):
    seed_val = 42 + i
    set_seeds(seed_val)
    
    inputs = Input(shape=(best_window, X_train.shape[2]))
    x = LSTM(best_units1, return_sequences=True)(inputs)
    x = Dropout(best_dropout)(x)
    x = LSTM(best_units2, return_sequences=True)(x)
    x = Dropout(best_dropout)(x)
    x = Attention()(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1, activation='linear')(x)
    
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=best_lr), loss='mse')
    
    # 邏輯：如果 5 個 Epoch Loss 沒降，就把學習率乘以 0.5，直到 Loss 往下降為止
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=0)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True), # 耐心設長一點
        reduce_lr ]
    
    history = model.fit(
        X_train, y_train,
        epochs=80, 
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=0
    )
    
    all_histories.append(history)
    models.append(model)
    
    pred = model.predict(X_test)
    predictions.append(pred)

# 整合預測
avg_prediction_scaled = np.mean(predictions, axis=0)
predicted_price = scaler_y.inverse_transform(avg_prediction_scaled).flatten()

# 對齊時間索引
test_start_idx = train_size + best_window
test_indices = df_model.index[test_start_idx : test_start_idx + len(predicted_price)]
limit = min(len(test_indices), len(predicted_price))
test_indices = test_indices[:limit]
predicted_price = predicted_price[:limit]
backtest_data = df_final.loc[test_indices].copy()

# 繪製學習曲線
plt.figure(figsize=(10, 5))
colors = ['blue', 'orange', 'green']
for i, h in enumerate(all_histories):
    plt.plot(h.history['val_loss'], color=colors[i%3], label=f'Model {i+1} Val Loss')
plt.title('Ensemble Learning Curves (with ReduceLROnPlateau)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# =================================回測=============================================
print("策略回測")

gold_ret = backtest_data['Gold'].pct_change().fillna(0).values
dxy_ret = backtest_data['USD'].pct_change().fillna(0).values 
fund_signals = backtest_data['Fund_Implied_Return'].values
vix_z = backtest_data['VIX_Z_Score'].values
rf_rates = backtest_data['Nominal_Rate'].fillna(0).values / 100 / 252

def get_sigmoid_weight(score, sensitivity=210):
    return 1 / (1 + np.exp(-score * sensitivity))

INITIAL_CAPITAL = 1_000_000
TRANSACTION_COST = 0.0005 
RISK_BUDGET_CVAR = 0.08
CVAR_WINDOW = 60
MOMENTUM_FACTOR = 2.0 
ACCEL_FACTOR = 0.25 # 二階加速度權重

equity_curve = [INITIAL_CAPITAL]
rolling_returns_buffer = []
current_w_gold = 0.0

prev_prediction = 0.0
prev_momentum = 0.0

for i in range(len(test_indices)):
    
    current_pred = predicted_price[i]
    
    # 1. 計算微分 (一階與二階)
    if i == 0: 
        momentum = 0
        acceleration = 0
    else:
        momentum = current_pred - prev_prediction
        acceleration = momentum - prev_momentum
    
    # 2. 合成訊號 (Signal Fusion)
    ai_score = current_pred + (momentum * MOMENTUM_FACTOR) + (acceleration * ACCEL_FACTOR)
    
    # 更新歷史
    prev_prediction = current_pred
    prev_momentum = momentum
    
    # 3. 基礎權重
    raw_weight = get_sigmoid_weight(ai_score)
    
    # 4. 智能濾網
    if fund_signals[i] < 0:
        if ai_score > 0.005: 
            raw_weight *= 0.95 
        else: raw_weight *= 0.8
    
    target_w_g = np.clip(raw_weight, 0.0, 1.0)
    if vix_z[i] > 2.0 and ai_score < 0:
        target_w_g = 0.0
        
    # 5. 風控
    if len(rolling_returns_buffer) > CVAR_WINDOW:
        recent_vol = np.std(rolling_returns_buffer[-CVAR_WINDOW:])
        if recent_vol > 0:
            tail_loss = 1.65 * recent_vol
            if tail_loss > RISK_BUDGET_CVAR:
                target_w_g *= (RISK_BUDGET_CVAR / tail_loss)
    
    target_w_cash = 1.0 - target_w_g
    turnover = abs(target_w_g - current_w_gold)
    cost = turnover * TRANSACTION_COST
    
    pnl_gold = float(target_w_g * gold_ret[i])
    pnl_cash = float(target_w_cash * rf_rates[i])
    
    net_return = pnl_gold + pnl_cash - cost
    equity_curve.append(equity_curve[-1] * (1 + net_return))
    rolling_returns_buffer.append(net_return)
    current_w_gold = target_w_g

equity_curve = np.array(equity_curve)

# ==================================績效圖表化============================================
aligned_gold_ret = np.insert(gold_ret, 0, 0)
aligned_dxy_ret = np.insert(dxy_ret, 0, 0)

eq_ai = equity_curve
eq_gold = INITIAL_CAPITAL * np.cumprod(1 + aligned_gold_ret)
base_ret_daily = (0.75 * (aligned_dxy_ret + 0.03/252)) + (0.25 * aligned_gold_ret)
eq_base = INITIAL_CAPITAL * np.cumprod(1 + base_ret_daily)

limit_len = min(len(eq_ai), len(eq_gold), len(eq_base))
eq_ai = eq_ai[:limit_len]
eq_gold = eq_gold[:limit_len]
eq_base = eq_base[:limit_len]

def print_metrics(equity_series, name):
    series = np.array(equity_series)
    ret = pd.Series(series).pct_change().dropna()
    total_ret = (series[-1] / series[0]) - 1
    cagr = (series[-1] / series[0]) ** (252 / len(series)) - 1
    vol = ret.std() * np.sqrt(252)
    sharpe = (cagr - 0.03) / vol if vol > 0 else 0
    max_dd = ((series - np.maximum.accumulate(series)) / np.maximum.accumulate(series)).min()
    print(f"【{name}】 總報酬: {total_ret:>7.2%} | 年化: {cagr:>7.2%} | 夏普值: {sharpe:>5.2f} | Max DD: {max_dd:>7.2%}")

print("-" * 60)
print_metrics(eq_ai, "LSTM")
print_metrics(eq_gold, "持有黃金")
print_metrics(eq_base, "Benchmark")
print("-" * 60)

plt.figure(figsize=(12, 6))
plt.plot(eq_ai, color='#D62728', linewidth=2, label='LSTM ')
plt.plot(eq_gold, color='green', linestyle=':', label='Hold Gold')
plt.plot(eq_base, color='blue', linestyle='--', label='Benchmark')
plt.title('Historical Performance')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 蒙地卡羅
def run_monte_carlo(equity_series, n_years=5, n_sims=1000):
    returns = pd.Series(equity_series).pct_change().dropna().values
    mu, sigma = np.mean(returns), np.std(returns)
    start_val = equity_series[-1]
    n_days = 252 * n_years
    sim_paths = np.zeros((n_sims, n_days))
    for i in range(n_sims):
        shocks = np.random.normal(mu, sigma * 1.2, n_days)
        sim_paths[i, :] = start_val * np.cumprod(1 + shocks)
    return {'p50': np.percentile(sim_paths, 50, axis=0), 'p95': np.percentile(sim_paths, 95, axis=0), 'p05': np.percentile(sim_paths, 5, axis=0)}

mc_ai = run_monte_carlo(eq_ai)
x_future = np.arange(len(eq_ai), len(eq_ai) + len(mc_ai['p50']))

plt.figure(figsize=(12, 6))
plt.plot(eq_ai, color='#D62728', label='History')
plt.plot(x_future, mc_ai['p50'], color='red', linestyle='--', label='Future Median')
plt.fill_between(x_future, mc_ai['p05'], mc_ai['p95'], color='red', alpha=0.1, label='90% Confidence')
plt.title('Monte Carlo Simulation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
# ======================================================================================================================
print("💾 啟動模型存檔程序...")

# 1. 建立資料夾
save_dir = 'saved_models_final'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    print(f"已建立儲存目錄: {save_dir}")

# 2. 儲存 Scaler 變數名稱是 scaler_x 和 scaler_y
try:
    joblib.dump(scaler_x, os.path.join(save_dir, 'scaler_x.pkl'))
    joblib.dump(scaler_y, os.path.join(save_dir, 'scaler_y.pkl'))
    print("Scaler 標準化參數已儲存")
except NameError:
    print("警告: 找不到 scaler_x 或 scaler_y，請確認變數名稱")

# 3. 儲存模型 (遍歷 models 列表)
# 假設您的模型列表變數名稱是 models
if 'models' in locals() and len(models) > 0:
    print(f" {len(models)} 個已訓練模型，開始儲存")
    
    for i, model in enumerate(models):
        # 檔名範例: model_seed_42.keras, model_seed_43.keras ...
        # 這裡假設種子是從 42 開始
        filename = f'model_seed_{42+i}.keras' 
        save_path = os.path.join(save_dir, filename)
        
        model.save(save_path)
        print(f"   -> [{i+1}/{len(models)}] 模型已儲存: {save_path}")
        
    print("\n 存檔完成")
else:
    print("❌ 錯誤: 找不到 'models'")