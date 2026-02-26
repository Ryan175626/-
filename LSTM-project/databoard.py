import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sqlalchemy import create_engine
import urllib

# 設定繪圖風格
plt.style.use('seaborn-v0_8-darkgrid')

print("啟動高階量化分析儀表板...")

# 1. 連線資料庫
DB_SERVER = 'localhost'
DB_NAME = 'quant_db'
DRIVER = 'ODBC Driver 17 for SQL Server'

params = urllib.parse.quote_plus(
    f"DRIVER={{{DRIVER}}};SERVER={DB_SERVER};DATABASE={DB_NAME};"
    "Trusted_Connection=yes;TrustServerCertificate=yes;"
)
engine = create_engine(f"mssql+pyodbc:///?odbc_connect={params}")

# 2. 讀取帳戶紀錄
try:
    query = "SELECT * FROM account_balance ORDER BY Date ASC"
    df = pd.read_sql(query, engine)
    df['Date'] = pd.to_datetime(df['Date'])
    
    if df.empty:
        print("⚠️ 錯誤：目前還沒有交易紀錄。")
        exit()
        
    print(f"✅ 成功讀取 {len(df)} 筆交易紀錄")

except Exception as e:
    print(f"⚠️ 讀取失敗: {e}")
    exit()

# 3. 計算相對績效 (Normalized Performance)
# 將所有淨值歸一化，以第一天為 1.0 (或 100%)，方便比較
initial_equity = df['Equity_AI'].iloc[0]
df['Norm_AI'] = df['Equity_AI'] / initial_equity
df['Norm_Bench'] = df['Equity_Benchmark'] / initial_equity
df['Norm_Gold'] = df['Equity_Gold_Only'] / initial_equity

# 計算最大回撤 (Max Drawdown) 函數
def calculate_max_dd(series):
    peak = series.cummax()
    drawdown = (series - peak) / peak
    return drawdown.min()

dd_ai = calculate_max_dd(df['Equity_AI'])
dd_bench = calculate_max_dd(df['Equity_Benchmark'])
dd_gold = calculate_max_dd(df['Equity_Gold_Only'])

# 4. 繪圖 (上圖：淨值走勢比較 / 下圖：AI 持倉權重)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

# --- 上圖：策略績效比較 ---
ax1.plot(df['Date'], df['Norm_AI'], color='#d62728', linewidth=2.5, label=f'AI Strategy (Active)')
ax1.plot(df['Date'], df['Norm_Bench'], color='#1f77b4', linestyle='--', linewidth=1.5, label='Benchmark (75% USD / 25% Gold)')
ax1.plot(df['Date'], df['Norm_Gold'], color='#ff7f0e', linestyle=':', linewidth=1.5, label='Buy & Hold Gold')

# 標註最新報酬率
last_ret_ai = df['Norm_AI'].iloc[-1] - 1
last_ret_bench = df['Norm_Bench'].iloc[-1] - 1
last_ret_gold = df['Norm_Gold'].iloc[-1] - 1

ax1.set_title('Cumulative Performance Comparison', fontsize=14, fontweight='bold')
ax1.set_ylabel('Normalized Wealth (Start=1.0)', fontsize=12)
ax1.legend(loc='upper left', frameon=True, fontsize=10)
ax1.grid(True, alpha=0.3)

# --- 下圖：AI 持倉權重變化 (可解釋性分析) ---
ax2.stackplot(df['Date'], df['Weight_Gold'], df['Weight_USD'], 
              labels=['Gold Allocation', 'USD Allocation'], colors=['#ffd700', '#2ca02c'], alpha=0.6)
ax2.set_ylabel('Position Weight', fontsize=12)
ax2.set_xlabel('Date', fontsize=12)
ax2.set_ylim(0, 1.0)
ax2.legend(loc='lower left', fontsize=10)
ax2.grid(True, axis='x', alpha=0.3)

# 設定日期格式
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# 5. 分析報告
print(f"\n{'='*60}")
print(f" 量化策略績效評估報告 | 日期: {df['Date'].iloc[-1].date()}")
print(f"{'='*60}")
print(f"{'Strategy':<20} | {'Total Return':<12} | {'Max Drawdown':<12} | {'Final Equity':<15}")
print(f"{'-'*60}")
print(f"{'AI Active Trader':<20} | {last_ret_ai:>11.2%} | {dd_ai:>11.2%} | ${df['Equity_AI'].iloc[-1]:,.0f}")
print(f"{'Benchmark (75/25)':<20} | {last_ret_bench:>11.2%} | {dd_bench:>11.2%} | ${df['Equity_Benchmark'].iloc[-1]:,.0f}")
print(f"{'Buy & Hold Gold':<20} | {last_ret_gold:>11.2%} | {dd_gold:>11.2%} | ${df['Equity_Gold_Only'].iloc[-1]:,.0f}")
print(f"{'='*60}")

print(f"目前持倉: 黃金 {df['Weight_Gold'].iloc[-1]:.1%} | 美元 {df['Weight_USD'].iloc[-1]:.1%}")
print(f"{'='*60}")