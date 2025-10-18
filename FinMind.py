#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import requests
import time
import os
import io
from datetime import datetime, timedelta
import pandas as pd
import pandas_ta as ta
from tqdm import tqdm
from FinMind.data import DataLoader
from typing import Optional

# --- 核心功能 (採用您的精確還原邏輯，並增加重試機制) ---

def fetch_with_retry(api_call, max_retries=2, initial_delay=30):
    """帶有重試機制的 API 請求包裝器"""
    for attempt in range(max_retries):
        try:
            # 為了遵守 API 速率限制，在每次調用前暫停
            # 每個 stock 會調用 2 次, 間隔 7 秒, 總共 14 秒, 在安全範圍內
            time.sleep(7)
            return api_call()
        except Exception as e:
            # 捕捉 requests 的 Timeout 異常以及通用的 Timeout 字串
            if isinstance(e, requests.exceptions.Timeout) or "Timeout" in str(e):
                if attempt < max_retries - 1:
                    tqdm.write(f"發生 Timeout 錯誤，將在 {initial_delay} 秒後重試...")
                    time.sleep(initial_delay)
                else:
                    tqdm.write(f"重試失敗，放棄此請求。")
                    raise e # 達到最大重試次數後，拋出異常
            else:
                # 如果是其他類型的錯誤，直接拋出
                raise e

def fetch_price(dl: DataLoader, stock_id: str, start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
    """從 FinMind 獲取並清理每日股價。"""
    px = fetch_with_retry(lambda: dl.taiwan_stock_daily(
        stock_id=stock_id, 
        start_date=start_date, 
        end_date=end_date,
        timeout=60 # 新增 60 秒超時
    ))
    
    if px is None or len(px) == 0:
        return pd.DataFrame()
        
    px = px.rename(columns={"date": "Date", "close": "Close"}).copy()
    px["Date"] = pd.to_datetime(px["Date"])
    px = px.set_index("Date").sort_index()
    px["Close"] = pd.to_numeric(px["Close"], errors="coerce")
    px = px.dropna(subset=["Close"])
    return px

def fetch_adjustment_factors(dl: DataLoader, stock_id: str, start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
    """獲取所有公司行動事件並計算直接調整因子。"""
    events = fetch_with_retry(lambda: dl.taiwan_stock_dividend_result(
        stock_id=stock_id, 
        start_date=start_date, 
        end_date=end_date,
        timeout=60 # 新增 60 秒超時
    ))

    if events is None or events.empty:
        return pd.DataFrame(columns=["Date", "Factor"])

    events = events.rename(columns={
        "date": "Date",
        "reference_price": "RefPrice",
        "before_price": "BeforePrice"
    }).copy()
    
    events["Date"] = pd.to_datetime(events["Date"])
    events["RefPrice"] = pd.to_numeric(events["RefPrice"], errors="coerce")
    events["BeforePrice"] = pd.to_numeric(events["BeforePrice"], errors="coerce")
    events = events.dropna(subset=["Date", "RefPrice", "BeforePrice"])
    events = events[events["BeforePrice"] != 0]
    
    events["Factor"] = events["RefPrice"] / events["BeforePrice"]
    
    factors_df = events.groupby("Date")["Factor"].prod().reset_index()
    factors_df = factors_df.set_index("Date").sort_index()
    
    return factors_df

def calculate_adjusted_close(dl: DataLoader, stock_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    """使用明確的向後循環計算還原收盤價以確保準確性。"""
    tqdm.write(f"正在獲取 {stock_id} 價格資料...")
    prices_df = fetch_price(dl, stock_id, start_date, end_date)
    if prices_df.empty:
        return pd.DataFrame()
    
    tqdm.write(f"正在獲取 {stock_id} 除權息資料...")
    factors_df = fetch_adjustment_factors(dl, stock_id, start_date, end_date)

    prices_df['Adjusted_Close'] = prices_df['Close'].astype(float)
    
    for event_date, row in factors_df.sort_index().iterrows():
        daily_factor = row['Factor']
        mask = prices_df.index < event_date
        prices_df.loc[mask, 'Adjusted_Close'] *= daily_factor
            
    return prices_df

def get_twse_stock_codes():
    """獲取所有上市公司的股票代碼"""
    print("正在獲取所有上市股票代碼...")
    url = "https://isin.twse.com.tw/isin/C_public.jsp?strMode=2"
    try:
        response = requests.get(url, timeout=30)
        response.encoding = 'big5'
        # 使用 io.StringIO 修正 FutureWarning
        df = pd.read_html(io.StringIO(response.text))[0]
        df.columns = df.iloc[0]
        df = df.iloc[1:]
        df = df[df['CFICode'] == 'ESVUFR'] # 只篩選普通股
        stock_codes = [code.split('\u3000')[0] for code in df['有價證券代號及名稱']]
        print(f"成功獲取 {len(stock_codes)} 支上市股票。")
        return stock_codes
    except Exception as e:
        print(f"獲取股票代碼失敗: {e}")
        return []

def consolidate_data(cache_dir: str, final_output_file: str):
    """將所有獨立的歷史資料快取檔案，計算其最新技術指標後，合併成一個最終的 CSV 檔案。"""
    print("\n正在從快取資料計算並合併所有技術指標...")
    all_technicals = []
    
    if not os.path.exists(cache_dir):
        print(f"快取目錄 '{cache_dir}' 不存在。")
        return

    for filename in tqdm(os.listdir(cache_dir), desc="合併進度"):
        if filename.endswith(".csv"):
            file_path = os.path.join(cache_dir, filename)
            stock_no = os.path.splitext(filename)[0]
            try:
                # 讀取完整的歷史資料
                df = pd.read_csv(file_path, index_col='Date', parse_dates=True)

                if df.empty or 'Adjusted_Close' not in df.columns:
                    continue

                # 計算技術指標
                df['MA_20'] = ta.sma(df['Adjusted_Close'], length=20)
                df['MA_50'] = ta.sma(df['Adjusted_Close'], length=50)
                df['RSI_14'] = ta.rsi(df['Adjusted_Close'], length=14)

                latest_data = df.iloc[-1]
                
                if pd.notna(latest_data['MA_20']) and pd.notna(latest_data['MA_50']) and pd.notna(latest_data['RSI_14']):
                    all_technicals.append({
                        "code": stock_no,
                        # 格式化輸出，統一小數點後 4 位
                        "MA_20": round(latest_data['MA_20'], 4),
                        "MA_50": round(latest_data['MA_50'], 4),
                        "RSI_14": round(latest_data['RSI_14'], 4)
                    })

            except Exception as e:
                print(f"處理檔案 {filename} 失敗: {e}")

    if not all_technicals:
        print("沒有找到任何技術指標資料可供合併。")
        return

    final_df = pd.DataFrame(all_technicals)
    final_df = final_df.set_index('code')
    final_df.to_csv(final_output_file)
    print(f"技術指標已成功合併到: {final_output_file}")

# --- 主執行流程 ---
def main():
    """主執行函數"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cache_dir = os.path.join(script_dir, "adjusted_data_cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    # 建立一個共享的 DataLoader 實例
    dl = DataLoader()

    all_stock_codes = get_twse_stock_codes()
    
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=3 * 365)).strftime("%Y-%m-%d")

    print(f"將從 {start_date} 到 {end_date} 抓取歷史資料...")
    
    # --- 步驟 2: 遍歷所有股票，計算還原價並儲存完整歷史資料 ---
    for stock_no in tqdm(all_stock_codes, desc="處理進度"):
        try:
            output_file = os.path.join(cache_dir, f"{stock_no}.csv")
            
            # 如果檔案已存在，則跳過，實現續傳功能
            if os.path.exists(output_file):
                continue
            
            # 1. 計算還原股價 (傳入共享的 dl 實例)
            df = calculate_adjusted_close(dl, stock_no, start_date, end_date)
            
            if df.empty or 'Adjusted_Close' not in df.columns:
                continue

            # 2. 儲存完整的歷史資料 (包含 Close 和 Adjusted_Close)
            df.to_csv(output_file)

        except Exception as e:
            tqdm.write(f"處理 {stock_no} 時發生嚴重錯誤: {e}")
            continue

    # --- 步驟 3: 將所有快取檔案合併成一個包含最新技術指標的大檔案 ---
    final_output_file = os.path.join(script_dir, 'technicals_adjusted.csv')
    consolidate_data(cache_dir, final_output_file)

if __name__ == "__main__":
    main()

