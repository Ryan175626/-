import pandas as pd
import numpy as np
import yfinance as yf
import pandas_datareader.data as web
from sqlalchemy import create_engine, text
import urllib
from datetime import datetime, timedelta
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

print("🚀 啟動每日數據更新程序 (V7.0 Compatible)...")

# ==============================================================================
# 1. 設定資料庫連線
# ==============================================================================
DB_SERVER = 'localhost'
DB_NAME = 'quant_db'
DRIVER = 'ODBC Driver 17 for SQL Server'

try:
    params = urllib.parse.quote_plus(
        f"DRIVER={{{DRIVER}}};SERVER={DB_SERVER};DATABASE={DB_NAME};"
        "Trusted_Connection=yes;TrustServerCertificate=yes;"
    )
    engine = create_engine(f"mssql+pyodbc:///?odbc_connect={params}")
    print("✅ 資料庫連線成功")
except Exception as e:
    print(f"❌ 資料庫連線失敗: {e}")
    engine = None

# ==============================================================================
# 2. 判斷更新範圍
# ==============================================================================
if engine:
    try:
        with engine.connect() as conn:
            # 檢查資料表是否存在
            check_table = conn.execute(text("SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 'market_features'"))
            if check_table.fetchone():
                # 抓取最後更新日期
                result = conn.execute(text("SELECT MAX(Date) FROM market_features")).scalar()
                if result:
                    last_date = pd.to_datetime(result)
                    start_date = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
                    print(f"📅 資料庫最後數據日期: {last_date.date()}")
                else:
                    start_date = '2000-01-01'
            else:
                print("⚠️ 資料表不存在，將執行全量下載 (從 2000-01-01 開始)")
                start_date = '2000-01-01'
    except Exception as e:
        print(f"⚠️ 讀取狀態失敗，預設全量下載: {e}")
        start_date = '2000-01-01'

    today_str = datetime.now().strftime('%Y-%m-%d')
    
    if start_date > today_str:
        print("✅ 資料庫已是最新狀態，無需更新。")
    else:
        print(f"📥 準備下載範圍: {start_date} ~ {today_str}")

        # ==============================================================================
        # 3. 下載新資料
        # ==============================================================================
        tickers = {
            'Gold': 'GC=F', 
            'USD': 'DX-Y.NYB', 
            'VIX': '^VIX', 
            'Nominal_Rate': '^TNX',
            'Copper': 'HG=F',
            'JPY': 'JPY=X'
        }

        try:
            # A. 下載 Yahoo Finance
            print("   Downloading Yahoo Finance data...")
            # 注意: yfinance 新版回傳格式可能包含 MultiIndex, 這裡統一處理
            raw_data = yf.download(list(tickers.values()), start=start_date, progress=False, auto_adjust=False)
            
            if raw_data.empty:
                print("❌ 下載回傳為空 (可能是今日尚未收盤或假日)")
            else:
                # 處理價格
                if 'Adj Close' in raw_data.columns:
                    src = raw_data['Adj Close']
                else:
                    src = raw_data['Close']
                
                # 處理成交量 (Gold Volume) - V7.0 關鍵特徵
                if 'Volume' in raw_data.columns:
                    if isinstance(raw_data['Volume'].columns, pd.MultiIndex):
                         # 如果是 MultiIndex，嘗試抓取 GC=F
                        if 'GC=F' in raw_data['Volume'].columns:
                            vol_src = raw_data['Volume']['GC=F']
                        else:
                            vol_src = None
                    else:
                        # 如果不是 MultiIndex，直接看有沒有 GC=F
                        vol_src = raw_data['Volume']['GC=F'] if 'GC=F' in raw_data['Volume'] else None
                else:
                    vol_src = None

                # 建立基礎 DataFrame
                df_new = pd.DataFrame(index=raw_data.index)
                for name, ticker in tickers.items():
                    if ticker in src.columns:
                        df_new[name] = src[ticker]
                    else:
                        df_new[name] = np.nan
                
                # 填入成交量
                if vol_src is not None:
                    df_new['Gold_Vol'] = vol_src
                else:
                    df_new['Gold_Vol'] = 0

                # B. 下載 FRED 利差
                try:
                    print("   Downloading FRED data (T10Y2Y)...")
                    spread_data = web.DataReader('T10Y2Y', 'fred', start=start_date)
                    spread_data.columns = ['Yield_Spread']
                    df_new = df_new.join(spread_data, how='left')
                except:
                    print("⚠️ FRED 下載失敗，暫時填補 NaN")
                    df_new['Yield_Spread'] = np.nan

                # ==============================================================================
                # 4. 特徵工程 (Feature Engineering) - 必須與訓練代碼 100% 一致
                # ==============================================================================
                print("⚙️ 計算 V7.0 特徵 (含 DXY Momentum, Vol Trend)...")
                
                # A. 從資料庫撈取舊資料 (Buffer)
                # 我們需要舊資料來計算 Rolling Window (例如 60天平均)
                # 建議抓取 100 天以上比較保險
                try:
                    query = "SELECT TOP 120 * FROM market_features ORDER BY Date DESC"
                    df_old = pd.read_sql(query, engine, index_col='Date')
                    df_old.index = pd.to_datetime(df_old.index)
                    df_old = df_old.sort_index()
                    
                    # 只保留原始欄位 (非計算後的特徵)，避免重複計算導致誤差
                    # 這裡簡化處理：假設 df_new 的欄位 df_old 都有 (除了新下載的)
                    cols_to_use = [c for c in df_new.columns if c in df_old.columns]
                    
                    if not cols_to_use:
                        # 如果是第一次建立，沒有舊資料
                        df_calc = df_new.copy()
                    else:
                        # 接合舊資料與新資料
                        df_calc = pd.concat([df_old[cols_to_use], df_new], axis=0, sort=False)
                except Exception as e:
                    print(f"⚠️ 無法讀取舊資料 (可能是第一次執行): {e}")
                    df_calc = df_new.copy()

                # 填補空值 (避免計算斷掉)
                df_calc = df_calc.ffill().bfill()

                # --- 開始計算特徵 (複製 V7.0 邏輯) ---
                
                # 1. 宏觀因子
                df_calc['Real_Rate'] = df_calc['Nominal_Rate'] - 2.0 # 簡化版通膨預期，若要精準需再抓 FRED
                df_calc['Delta_Real_Rate'] = df_calc['Real_Rate'].diff()
                
                # 2. 銅金比
                df_calc['Copper_Gold_Ratio'] = df_calc['Copper'] / df_calc['Gold']

                # 3. VIX 統計
                window = 60
                df_calc['VIX_Mean'] = df_calc['VIX'].rolling(window=window).mean()
                df_calc['VIX_Std']  = df_calc['VIX'].rolling(window=window).std()
                df_calc['VIX_Z_Score'] = (df_calc['VIX'] - df_calc['VIX_Mean']) / df_calc['VIX_Std']
                
                # 4. 相關性
                df_calc['Gold_USD_Corr'] = df_calc['Gold'].rolling(window=window).corr(df_calc['USD'])
                
                # 5. 【新增】美元動能 (V7.0 關鍵)
                df_calc['DXY_Return'] = df_calc['USD'].pct_change()
                df_calc['DXY_Momentum'] = df_calc['DXY_Return'].rolling(5).mean()

                # 6. 【新增】量能趨勢 (V7.0 關鍵)
                df_calc['Vol_Change'] = df_calc['Gold_Vol'].pct_change().replace([np.inf, -np.inf], 0)
                df_calc['Vol_Trend'] = df_calc['Vol_Change'].rolling(10).mean()

                # 7. 技術指標
                ma_window = 20
                df_calc['MA_20'] = df_calc['Gold'].rolling(window=ma_window).mean()
                df_calc['Bias_Ratio'] = (df_calc['Gold'] - df_calc['MA_20']) / df_calc['MA_20']

                # RSI
                def calculate_rsi(data, window=14):
                    delta = data.diff()
                    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
                    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
                    rs = gain / loss
                    return 100 - (100 / (1 + rs))
                
                df_calc['RSI'] = calculate_rsi(df_calc['Gold'])

                # 8. 基本面回歸 (Fund_Implied_Return)
                # 為了計算穩定，若資料不足 60 筆則補 0
                if len(df_calc) > 60:
                    try:
                        Y_reg = df_calc['Gold'].pct_change()
                        X_reg = sm.add_constant(df_calc['Delta_Real_Rate'])
                        rolling_model = RollingOLS(Y_reg, X_reg, window=60)
                        r_res = rolling_model.fit()
                        df_calc['Gold_Rate_Delta'] = r_res.params['Delta_Real_Rate']
                        df_calc['Fund_Implied_Return'] = df_calc['Delta_Real_Rate'] * df_calc['Gold_Rate_Delta']
                    except:
                        df_calc['Fund_Implied_Return'] = 0
                else:
                    df_calc['Fund_Implied_Return'] = 0

                # ==============================================================================
                # 5. 寫入資料庫
                # ==============================================================================
                # 只保留「新下載日期」之後的資料，準備寫入
                df_to_save = df_calc[df_calc.index >= pd.to_datetime(start_date)]
                
                # 再次清洗 (移除因為 diff 產生的 NaN)
                df_to_save = df_to_save.replace([np.inf, -np.inf], np.nan).dropna()

                if not df_to_save.empty:
                    print(f"💾 正在寫入 {len(df_to_save)} 筆資料至資料庫...")
                    try:
                        # Chunksize 設為 50，避免封包過大
                        df_to_save.to_sql('market_features', con=engine, if_exists='append', index=True, chunksize=50)
                        print("✅ 更新成功！")
                    except Exception as e:
                        print(f"❌ 寫入失敗: {e}")
                        print("💡 提示：如果您新增了欄位 (如 DXY_Momentum)，請先刪除資料庫中的舊表，或手動 ALTER TABLE 新增欄位。")
                else:
                    print("⚠️ 計算後無有效新資料 (可能是 Rolling Window 導致前幾筆 NaN)。")

        except Exception as e:
            print(f"❌ 執行過程錯誤: {e}")