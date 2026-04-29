import math
import os
import akshare as ak
import pandas as pd
import numpy as np
import pytz
from scipy.fft import fft, fftfreq
from scipy.signal import filtfilt, butter
import pywt
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from fractions import Fraction
from sklearn.linear_model import LinearRegression
from PyEMD import EMD
from datetime import datetime, timedelta
from nicegui import ui
from io import BytesIO
import base64
import json

plt.switch_backend('AGG')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

charts = []
analysis_first_chart_dataset = {}

def build_first_chart_data_url(selected_names, add_boll=False):
    if not analysis_first_chart_dataset:
        return ''
    dates = analysis_first_chart_dataset.get('dates')
    series_map = analysis_first_chart_dataset.get('series', {})
    color_map = analysis_first_chart_dataset.get('colors', {})
    if dates is None or not series_map:
        return ''
    selected = list(selected_names) if selected_names else ['data']
    fig, ax = plt.subplots(figsize=(14, 5))
    for name in selected:
        if name not in series_map:
            continue
        ax.plot(dates, series_map[name], label=name, color=color_map.get(name, None), linewidth=1.5)
    ax.set_xlabel('日期')
    ax.set_ylabel('价格')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left')
    for spine in ['top', 'right', 'left', 'bottom']:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both', length=0)
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return f'data:image/png;base64,{img_str}'

def build_first_chart_option(selected_names, add_boll=False):
    if not analysis_first_chart_dataset:
        return {}
    dates = analysis_first_chart_dataset.get('dates')
    series_map = analysis_first_chart_dataset.get('series', {})
    color_map = analysis_first_chart_dataset.get('colors', {})
    if dates is None or not series_map:
        return {}
    x_data = pd.to_datetime(dates).dt.strftime('%Y-%m-%d').tolist()
    selected = list(selected_names) if selected_names else ['data']
    series_list = []
    for name in selected:
        if name not in series_map:
            continue
        s = pd.to_numeric(series_map[name], errors='coerce')
        y = [None if pd.isna(v) else float(round(v, 4)) for v in s]
        series_list.append({
            'name': name,
            'type': 'line',
            'data': y,
            'showSymbol': False,
            'lineStyle': {'width': 2, 'color': color_map.get(name, '#2563eb')},
            'itemStyle': {'color': color_map.get(name, '#2563eb')},
        })
    return {
        'backgroundColor': 'transparent',
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'line'}},
        'legend': {'show': True, 'top': 0},
        'grid': {'left': '5%', 'right': '3%', 'top': '12%', 'bottom': '12%'},
        'xAxis': {
            'type': 'category',
            'data': x_data,
            'boundaryGap': False,
            'axisLine': {'show': False},
            'axisTick': {'show': False},
        },
        'yAxis': {
            'type': 'value',
            'scale': True,
            'axisLine': {'show': False},
            'splitLine': {'lineStyle': {'color': 'rgba(148,163,184,0.25)'}},
        },
        'series': series_list,
    }

def get_shanghai_index_option_2y():
    try:
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=365 * 2)
        df = ak.stock_zh_index_daily(symbol="sh000001")
        if df is None or df.empty:
            return None
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            close = pd.to_numeric(df['close'], errors='coerce')
            date_col = 'date'
        else:
            df = df.reset_index().rename(columns={'index': 'date'})
            df['date'] = pd.to_datetime(df['date'])
            close = pd.to_numeric(df['close'], errors='coerce')
            date_col = 'date'
        df['close'] = close
        df = df.dropna(subset=['close'])
        df = df[(df[date_col] >= start_dt) & (df[date_col] <= end_dt)].copy()
        if df.empty:
            return None
        dates = df[date_col].dt.strftime('%Y-%m-%d').tolist()
        prices = df['close'].round(2).tolist()
        return {
            'backgroundColor': 'transparent',
            'tooltip': {
                'trigger': 'axis',
                'formatter': '{b}<br/>{c}',
                'axisPointer': {'type': 'line'},
            },
            'grid': {'left': '5%', 'right': '3%', 'top': '10%', 'bottom': '12%'},
            'xAxis': {
                'type': 'category',
                'data': dates,
                'boundaryGap': False,
                'axisLine': {'show': False},
                'axisTick': {'show': False},
            },
            'yAxis': {
                'type': 'value',
                'scale': True,
                'axisLine': {'show': False},
                'splitLine': {'lineStyle': {'color': 'rgba(200,220,255,0.20)'}},
            },
            'series': [{
                'name': '上证指数',
                'type': 'line',
                'data': prices,
                'showSymbol': True,
                'symbolSize': 5,
                'smooth': False,
                'lineStyle': {'width': 2, 'color': '#60a5fa'},
                'itemStyle': {'color': '#60a5fa'},
                'areaStyle': {'color': 'rgba(96,165,250,0.08)'},
            }],
        }
    except Exception as e:
        print(f"获取上证指数图表失败: {e}")
        return None

def calculate_max_drawdown(equity_curve):
    if not equity_curve:
        return 0.0
    arr = np.array(equity_curve, dtype=float)
    running_max = np.maximum.accumulate(arr)
    drawdown = (arr - running_max) / running_max
    return float(abs(np.min(drawdown)))

def run_strategy_backtest(
    price_df,
    strategy_name,
    initial_capital=100000.0,
    position_pct=1.0,
    years=1,
):
    df = price_df.copy()
    df['日期'] = pd.to_datetime(df['日期'])
    df = df.sort_values('日期').reset_index(drop=True)
    df['收盘价'] = pd.to_numeric(df['收盘价'], errors='coerce')
    df = df.dropna(subset=['收盘价'])
    price_series = df['收盘价'].copy()
    close_denoised = price_series.rolling(5).mean()
    mask = close_denoised.notna()
    df_work = df.loc[mask].copy().reset_index(drop=True)
    close_raw = price_series.loc[mask].reset_index(drop=True).values
    close_denoised = close_denoised.loc[mask].reset_index(drop=True).values
    if len(df_work) < 30:
        return None

    position_pct = float(np.clip(position_pct, 0.01, 1.0))

    signal = np.zeros(len(df_work), dtype=int)
    curvature = np.full(len(df_work), np.nan)
    close_filtered = close_denoised
    histogram = np.zeros(len(df_work))
    
    if strategy_name == '多均线策略':
        """多均线策略 v4.0

        买入条件：SG滤波曲线斜率从下往上穿过下阈值
        卖出条件：SG滤波曲线斜率从上往下穿过上阈值
        """
        window = 31
        polyorder = 3
        slope_smooth_window = 5  # 斜率平滑窗口
        sg_filtered = np.zeros(len(close_raw))  # 用于绘图
        slope = np.zeros(len(close_raw))  # 用于绘图的平滑斜率
        slope_raw = np.zeros(len(close_raw))  # 原始斜率

        # 预计算指数移动平均线（使用shift(1)，只用昨天及之前的数据）
        ma_period = 20
        ema = pd.Series(close_raw).ewm(span=ma_period, adjust=False).mean().shift(1).values

        signal = np.zeros(len(df_work), dtype=int)
        actual_position_ratio = np.full(len(df_work), 0.0)
        current_equity = initial_capital
        current_position_ratio = 0.0
        last_action_idx = -999
        min_action_interval = 2
        slope_prev = 0  # 存储前一个斜率（平滑后）

        for i in range(len(df_work)):
            if i > window:
                # 单侧 SG 滤波：只用 i-1 及之前的数据（不包含今天收盘价）
                # 今天的收盘价在回测时是不知道的，只能用昨天及之前的数据
                start_idx_prev = max(0, (i-1) - window + 1)
                x_prev = np.arange(start_idx_prev, i)
                y_prev = close_raw[start_idx_prev:i]
                if len(x_prev) >= polyorder + 1:
                    coeffs_prev = np.polyfit(x_prev, y_prev, polyorder)
                    sg_prev = np.polyval(coeffs_prev, i - 1)
                else:
                    sg_prev = close_raw[i - 1]

                # 再前一天的数据，用于计算 slope_prev
                start_idx_prev2 = max(0, (i-2) - window + 1)
                x_prev2 = np.arange(start_idx_prev2, i - 1)
                y_prev2 = close_raw[start_idx_prev2:i - 1]
                if len(x_prev2) >= polyorder + 1:
                    coeffs_prev2 = np.polyfit(x_prev2, y_prev2, polyorder)
                    sg_prev2 = np.polyval(coeffs_prev2, i - 2)
                else:
                    sg_prev2 = close_raw[i - 2]

                # 计算当天的 SG 滤波值（用于绘图，不影响回测逻辑）
                start_idx_curr = max(0, i - window + 1)
                x_curr = np.arange(start_idx_curr, i + 1)
                y_curr = close_raw[start_idx_curr:i + 1]
                if len(x_curr) >= polyorder + 1:
                    coeffs_curr = np.polyfit(x_curr, y_curr, polyorder)
                    sg_curr = np.polyval(coeffs_curr, i)
                else:
                    sg_curr = close_raw[i]
                sg_filtered[i] = sg_curr

                # 原始斜率 = 相邻两天 SG 滤波值的差
                slope_raw[i] = sg_prev - sg_prev2

                # 使用移动平均对斜率进行平滑（只看过去的数据，不含当天）
                if i >= slope_smooth_window:
                    slope[i] = np.mean(slope_raw[i - slope_smooth_window + 1:i + 1])
                else:
                    slope[i] = slope_raw[i]

                valid = not (np.isnan(sg_prev) or np.isnan(sg_prev2) or np.isnan(slope[i]))

                # === 买入条件：斜率从下往上穿过0 ===
                prev_below = slope_prev < 0
                curr_above_or_eq = slope[i] >= 0
                buy_cond = valid and prev_below and curr_above_or_eq

                # === 卖出条件：斜率从上往下穿过0 ===
                prev_above = slope_prev > 0
                curr_below_or_eq = slope[i] <= 0
                sell_cond = valid and prev_above and curr_below_or_eq

                can_action = (i - last_action_idx) >= min_action_interval

                # 计算当日收益：今天持仓的话，收益 = (今天收盘价 - 昨天收盘价) / 昨天收盘价
                if current_position_ratio > 0 and valid:
                    daily_r = (close_raw[i] - close_raw[i-1]) / close_raw[i-1]
                    current_equity = current_equity * (1 + daily_r * current_position_ratio)

                action_taken = False

                # === 卖出 ===
                if current_position_ratio > 0 and sell_cond and can_action:
                    print(f"[卖出] 日期: {df_work['日期'].iloc[i]}, 收益率: {(current_equity/initial_capital-1)*100:.2f}%")
                    last_action_idx = i
                    current_position_ratio = 0
                    signal[i] = 0
                    actual_position_ratio[i] = 0
                    action_taken = True

                # === 买入 ===
                elif current_position_ratio == 0 and buy_cond and can_action:
                    print(f"[买入] 日期: {df_work['日期'].iloc[i]}, 价格: {close_raw[i]:.2f}")
                    last_action_idx = i
                    current_position_ratio = 1.0
                    signal[i] = 1
                    actual_position_ratio[i] = 1.0
                    action_taken = True

                if not action_taken:
                    signal[i] = 1 if current_position_ratio > 0 else 0
                    actual_position_ratio[i] = current_position_ratio

                slope_prev = slope[i]  # 更新前一个斜率（平滑后），供下次迭代使用
            else:
                signal[i] = 0
                actual_position_ratio[i] = 0
                slope_prev = 0  # 初始化
    elif strategy_name == '趋势策略':
        """趋势策略 v1.0

        买入条件：i-1相比i-2上涨
        卖出条件：i-1相比i-2下跌
        """
        signal = np.zeros(len(df_work), dtype=int)
        actual_position_ratio = np.full(len(df_work), 0.0)
        current_equity = initial_capital
        current_position_ratio = 0.0
        last_action_idx = -999
        min_action_interval = 1

        for i in range(len(df_work)):
            if i >= 2:
                # i-1 相比 i-2 的涨跌
                price_change = close_raw[i-1] - close_raw[i-2]
                valid = not np.isnan(price_change)

                # 买入：i-1 比 i-2 涨了
                buy_cond = valid and price_change > 0
                # 卖出：i-1 比 i-2 跌了
                sell_cond = valid and price_change < 0

                can_action = (i - last_action_idx) >= min_action_interval

                # 计算当日收益
                if current_position_ratio > 0 and i >= 1:
                    daily_r = (close_raw[i] - close_raw[i-1]) / close_raw[i-1]
                    current_equity = current_equity * (1 + daily_r * current_position_ratio)

                action_taken = False

                # === 卖出 ===
                if current_position_ratio > 0 and sell_cond and can_action:
                    print(f"[卖出] 日期: {df_work['日期'].iloc[i]}, 收益率: {(current_equity/initial_capital-1)*100:.2f}%")
                    last_action_idx = i
                    current_position_ratio = 0
                    signal[i] = 0
                    actual_position_ratio[i] = 0
                    action_taken = True

                # === 买入 ===
                elif current_position_ratio == 0 and buy_cond and can_action:
                    print(f"[买入] 日期: {df_work['日期'].iloc[i]}, 价格: {close_raw[i]:.2f}")
                    last_action_idx = i
                    current_position_ratio = 1.0
                    signal[i] = 1
                    actual_position_ratio[i] = 1.0
                    action_taken = True

                if not action_taken:
                    signal[i] = 1 if current_position_ratio > 0 else 0
                    actual_position_ratio[i] = current_position_ratio
            else:
                signal[i] = 0
                actual_position_ratio[i] = 0
    else:
        raise ValueError(f"未知策略: {strategy_name}")
    
    position = np.roll(signal, 1)
    position[0] = 0

    daily_ret = np.zeros(len(df_work))
    daily_ret[1:] = (close_raw[1:] - close_raw[:-1]) / close_raw[:-1]
    daily_ret[0] = 0

    # 分批卖出策略：使用实际持仓比例
    # actual_position_ratio[i] = 第i天收盘后是否持仓（1=持仓，0=空仓）
    # 第i天的收益由 actual_position_ratio[i-1] 决定（昨天的持仓决定今天的收益）
    if 'actual_position_ratio' in dir():
        actual_pos_ratio = np.roll(actual_position_ratio, 1)
        actual_pos_ratio[0] = 0
        exposure = actual_pos_ratio
    else:
        exposure = position * position_pct
    
    strategy_ret = exposure * daily_ret
    equity = np.cumprod(1 + strategy_ret) * initial_capital
    benchmark = np.cumprod(1 + daily_ret) * initial_capital
    equity_dates = df_work['日期'].values

    # 基于 actual_position_ratio 的变化来识别买卖点
    trade_points = np.diff(actual_position_ratio)
    buy_idx = np.where(trade_points > 0)[0]
    sell_idx = np.where(trade_points < 0)[0]

    trades = []
    last_i = len(df_work) - 1
    for trade_seq, i in enumerate(buy_idx):
        sell_after = [x for x in sell_idx if x > i]
        if not sell_after:
            if position[last_i] == 1 and i <= last_i:
                j = last_i
            else:
                continue
        else:
            j = sell_after[0]
        buy_price = float(close_raw[i])
        sell_price = float(close_raw[j])
        if buy_price <= 0:
            continue
        stock_ret_pct = (sell_price / buy_price - 1) * 100
        bd = str(df_work['日期'].iloc[i])[:10]
        sd = str(df_work['日期'].iloc[j])[:10]
        trades.append({
            'row_id': f'{trade_seq}_{bd}_{sd}',
            '买入日期': bd,
            '卖出日期': sd,
            '买入价': round(buy_price, 2),
            '卖出价': round(sell_price, 2),
            '区间收益': round(stock_ret_pct, 2),
            '股票仓位': round(position_pct * 100, 1),
            '组合贡献': round(stock_ret_pct * position_pct, 2),
        })

    total_return = float(equity[-1] / initial_capital - 1)
    annual_return = float((1 + total_return) ** (252 / max(len(df_work), 1)) - 1)
    max_drawdown = calculate_max_drawdown(equity.tolist())
    volatility = float(strategy_ret.std() * np.sqrt(252))
    sharpe = float((strategy_ret.mean() * 252) / volatility) if volatility > 0 else 0.0
    win_rate = float(np.mean([1 if x['区间收益'] > 0 else 0 for x in trades])) if trades else 0.0

    if strategy_name == '多均线策略':
        # 先绘制matplotlib图用于返回
        fig = plt.figure(figsize=(14, 14))
        gs = fig.add_gridspec(7, 1, height_ratios=[1, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], hspace=0.15)
        ax_eq = fig.add_subplot(gs[0])
        ax_imf1 = fig.add_subplot(gs[1], sharex=ax_eq)
        ax_imf2 = fig.add_subplot(gs[2], sharex=ax_eq)
        ax_imf3 = fig.add_subplot(gs[3], sharex=ax_eq)
        ax_imf4 = fig.add_subplot(gs[4], sharex=ax_eq)
        ax_imf5 = fig.add_subplot(gs[5], sharex=ax_eq)
        ax_slope = fig.add_subplot(gs[6], sharex=ax_eq)
        ax_imfs = [ax_imf1, ax_imf2, ax_imf3, ax_imf4, ax_imf5]
        ax_eq.plot(equity_dates, equity, label='策略净值', color='#2563eb', linewidth=2)
        ax_eq.plot(equity_dates, benchmark, label='基准收益', color='#9ca3af', linewidth=1.5, linestyle='--')
        if len(buy_idx) > 0:
            ax_eq.scatter(equity_dates[buy_idx], equity[buy_idx], marker='^', color='green', label='买入', s=40)
        if len(sell_idx) > 0:
            ax_eq.scatter(equity_dates[sell_idx], equity[sell_idx], marker='v', color='red', label='卖出', s=40)
        ax_eq.set_title(f'{strategy_name} 回测净值曲线')
        ax_eq.set_ylabel('累计净值')
        ax_eq.grid(alpha=0.3)
        ax_eq.legend(loc='upper left')

        # EMD分解图 - 每个IMF单独一个子图（使用全数据）
        try:
            emd_sift = EMD()
            num_imf = 5
            imfs = emd_sift.emd(close_raw)
            imf_results = np.full((num_imf, len(close_raw)), np.nan)
            for j in range(min(num_imf, imfs.shape[0])):
                imf_results[j] = imfs[j]
            print(f"[EMD调试] 数据长度: {len(close_raw)}, IMF数量: {imfs.shape[0]}")
            colors_imf = ['#ef4444', '#f59e0b', '#22c55e', '#3b82f6', '#8b5cf6', '#ec4899']
            for i in range(num_imf):
                valid_mask = ~np.isnan(imf_results[i])
                if np.any(valid_mask):
                    ax_imfs[i].plot(equity_dates[valid_mask], imf_results[i][valid_mask], label=f'IMF{i+1}', color=colors_imf[i], linewidth=0.8, alpha=0.9)
                ax_imfs[i].set_ylabel(f'IMF{i+1}')
                ax_imfs[i].grid(alpha=0.3)
                ax_imfs[i].legend(loc='upper left')
                if i == 0:
                    ax_imfs[i].set_title('EMD分解')

            # IMF4、IMF5的斜率
            slope_smooth = 5
            for imf_idx in [3, 4]:
                slope = np.diff(imf_results[imf_idx])
                slope_ma = np.full(len(slope), np.nan)
                for i in range(slope_smooth, len(slope)):
                    slope_ma[i] = np.mean(slope[i - slope_smooth + 1:i + 1])
                valid_mask = ~np.isnan(slope_ma)
                if np.any(valid_mask):
                    ax_slope.plot(equity_dates[1:][valid_mask], slope_ma[valid_mask], label=f'IMF{imf_idx+1}斜率', color=colors_imf[imf_idx], linewidth=1.0, alpha=0.8)
            ax_slope.axhline(0, color='#64748b', linestyle='--', linewidth=0.8)
            ax_slope.set_ylabel('斜率')
            ax_slope.set_xlabel('日期')
            ax_slope.grid(alpha=0.3)
            ax_slope.legend(loc='upper left')
            ax_slope.set_title('IMF4/5 斜率')
        except Exception as e:
            import traceback
            print(f"EMD整体失败: {e}")
            traceback.print_exc()
            for ax in ax_imfs:
                ax.text(0.5, 0.5, f'EMD分解失败: {str(e)}', ha='center', va='center', transform=ax.transAxes)
            try:
                ax_slope.text(0.5, 0.5, f'EMD分解失败: {str(e)}', ha='center', va='center', transform=ax_slope.transAxes)
            except:
                pass

        ax_imf5.set_ylabel('IMF5')
        fig.align_ylabels([ax_eq, ax_imf1, ax_imf2, ax_imf3, ax_imf4, ax_imf5, ax_slope])
        
        print(f"[图表生成] 开始保存图片...")
        
        try:
            buf = BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
            buf.seek(0)
            img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
            plt.close(fig)
            print(f"[图表生成] 图片保存成功，长度: {len(img_str)}")
            
            return {
                'chart': f'data:image/png;base64,{img_str}',
                'metrics': {
                    '累计收益率': total_return,
                    '年化收益率': annual_return,
                    '最大回撤': max_drawdown,
                    '年化波动率': volatility,
                    '夏普比率': sharpe,
                    '交易次数': len(trades),
                    '胜率': win_rate,
                },
                'trades': trades[-20:],
            }
        except Exception as e:
            import traceback
            print(f"[图表生成] 保存图片失败: {e}")
            traceback.print_exc()
            return None
    elif strategy_name == 'MACD策略':
        fig, (ax_eq, ax_px, ax_macd) = plt.subplots(
            3, 1, figsize=(14, 12), sharex=True, gridspec_kw={'height_ratios': [1, 1, 0.8]}
        )
        ax_eq.plot(equity_dates, equity, label='策略净值', color='#2563eb', linewidth=2)
        ax_eq.plot(equity_dates, benchmark, label='基准收益', color='#9ca3af', linewidth=1.5, linestyle='--')
        if len(buy_idx) > 0:
            ax_eq.scatter(equity_dates[buy_idx], equity[buy_idx], marker='^', color='green', label='买入', s=40)
        if len(sell_idx) > 0:
            ax_eq.scatter(equity_dates[sell_idx], equity[sell_idx], marker='v', color='red', label='卖出', s=40)
        ax_eq.set_title(f'{strategy_name} 回测净值曲线')
        ax_eq.set_ylabel('累计净值')
        ax_eq.grid(alpha=0.3)
        ax_eq.legend(loc='upper left')
        
        ax_px.plot(equity_dates, close_raw, label='收盘价', color='#2563eb', linewidth=1.5)
        ax_px.set_ylabel('价格')
        ax_px.set_title('收盘价')
        ax_px.grid(alpha=0.3)
        ax_px.legend(loc='upper left')
        
        colors = ['#dc2626' if h >= 0 else '#16a34a' for h in histogram]
        ax_macd.bar(equity_dates, histogram, color=colors, alpha=0.7, width=0.8)
        ax_macd.axhline(0, color='#64748b', linestyle='-', linewidth=0.8)
        ax_macd.set_ylabel('MACD柱')
        ax_macd.set_xlabel('日期')
        ax_macd.set_title('MACD柱状图 (绿柱上升买入, 红柱下降卖出)')
        ax_macd.grid(alpha=0.3)
        
        fig.align_ylabels((ax_eq, ax_px, ax_macd))

        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)

        return {
            'chart': f'data:image/png;base64,{img_str}',
            'metrics': {
                '累计收益率': total_return,
                '年化收益率': annual_return,
                '最大回撤': max_drawdown,
                '年化波动率': volatility,
                '夏普比率': sharpe,
                '交易次数': len(trades),
                '胜率': win_rate,
            },
            'trades': trades[-20:],
        }
    else:
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(equity_dates, equity, label='策略净值', color='#2563eb', linewidth=2)
        ax.plot(equity_dates, benchmark, label='基准收益', color='#9ca3af', linewidth=1.5, linestyle='--')
        if len(buy_idx) > 0:
            ax.scatter(equity_dates[buy_idx], equity[buy_idx], marker='^', color='green', label='买入', s=40)
        if len(sell_idx) > 0:
            ax.scatter(equity_dates[sell_idx], equity[sell_idx], marker='v', color='red', label='卖出', s=40)
        ax.set_title(f'{strategy_name} 回测净值曲线')
        ax.set_xlabel('日期')
        ax.set_ylabel('累计净值')
        ax.grid(alpha=0.3)
        ax.legend()

        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)

        return {
            'chart': f'data:image/png;base64,{img_str}',
            'metrics': {
                '累计收益率': total_return,
                '年化收益率': annual_return,
                '最大回撤': max_drawdown,
                '年化波动率': volatility,
                '夏普比率': sharpe,
                '交易次数': len(trades),
                '胜率': win_rate,
            },
            'trades': trades[-20:],
        }

def calculate_cycle_consistency(seasonal, period):
    n = len(seasonal)
    n_complete = n // period
    if n_complete < 2:
        return 0
    cycles = [seasonal[i * period:(i + 1) * period] for i in range(n_complete)]
    first_cycle = cycles[0]
    correlations = []
    for i in range(1, n_complete):
        try:
            corr, _ = pearsonr(first_cycle, cycles[i])
            if np.isnan(corr): corr = 0
            correlations.append(corr)
        except:
            correlations.append(0)
    consistency = np.mean(correlations)
    consistency_penalized = consistency - np.std(correlations)
    return max(0, consistency_penalized)

class AdvancedStockSelector:
    def __init__(self, stock_list, start_date, end_date, adjust="qfq"):
        self.stock_list = stock_list
        self.start_date = start_date
        self.end_date = end_date
        self.adjust = adjust
        self.nodata_stock_list = []
        self.new_stock_list = []
        self.high_stock_price_list = []
        self.period_upward_stock_list = []
        self.period_downward_stock_list = []
        self.period_stable_stock_list = []
        self.trend_upward_stock_list = []
        self.trend_downward_stock_list = []
        self.trend_stable_stock_list = []
        self.results = {}

    def get_stock_data(self, stock_code):
        try:
            df = ak.stock_zh_a_daily(
                symbol=stock_code,
                start_date=self.start_date.replace('-', ''),
                end_date=self.end_date.replace('-', ''),
                adjust=self.adjust
            )
            if df.empty:
                return None
            df.rename(columns={
                'date': '日期', 'close': '收盘价', 'open': '开盘价',
                'high': '最高价', 'low': '最低价', 'volume': '成交量',
                'amount': '成交额', 'outstanding_share': '流通股本', 'turnover': '换手率'
            }, inplace=True)
            return df[['日期', '收盘价']]
        except Exception as e:
            print(f"获取{stock_code}数据失败: {e}")
            return None

    def _push_figure(self, fig):
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
        charts.append(f'data:image/png;base64,{img_str}')
        plt.close(fig)

    def _figure_to_data_url(self, fig):
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)
        return f'data:image/png;base64,{img_str}'

    def data_display(self, df):
        global analysis_first_chart_dataset
        df = df.copy()
        df['日期'] = pd.to_datetime(df['日期'])
        window_df = df.copy()
        window_df = window_df.sort_values('日期').reset_index(drop=True)
        price = pd.to_numeric(window_df['收盘价'], errors='coerce')
        window_df['收盘价'] = price
        window_df = window_df.dropna(subset=['收盘价']).reset_index(drop=True)
        if window_df.empty:
            return pd.Series(dtype=float)

        ma5 = window_df['收盘价'].rolling(5).mean()
        ma10 = window_df['收盘价'].rolling(10).mean()
        ma20 = window_df['收盘价'].rolling(20).mean()
        ma30 = window_df['收盘价'].rolling(30).mean()

        def zero_phase_filter(data, cutoff=0.03, fs=1.0, order=4):
            nyq = 0.5 * fs
            normal_cutoff = cutoff / nyq
            b, a = butter(order, normal_cutoff, btype='low', analog=False)
            filtered = filtfilt(b, a, data, padlen=min(3*max(len(a), len(b))-1, len(data)-1))
            return pd.Series(filtered, index=data.index)

        raw_price = window_df['收盘价'].values
        if len(raw_price) > 10:
            zero_phase_smoothed = zero_phase_filter(pd.Series(raw_price))
        else:
            zero_phase_smoothed = window_df['收盘价']

        series_map = {
            'data': window_df['收盘价'],
            '零相位移': zero_phase_smoothed,
            'MA5': ma5,
            'MA10': ma10,
            'MA20': ma20,
            'MA30': ma30,
        }
        option_colors = {
            'data': '#0f172a',
            '零相位移': '#f59e0b',
            'MA5': '#2563eb',
            'MA10': '#7c3aed',
            'MA20': '#ea580c',
            'MA30': '#16a34a',
        }
        analysis_first_chart_dataset = {
            'dates': window_df['日期'],
            'series': series_map,
            'colors': option_colors,
        }
        default_lines = {"data", "零相位移"}
        charts.append(build_first_chart_data_url(default_lines))

        poly_slope = pd.Series(ma20.values).diff()
        poly_slope_ma5 = poly_slope.rolling(5).mean()
        fig5, ax5 = plt.subplots(figsize=(14, 4))
        full_poly_slope = pd.Series(index=window_df['日期'], dtype=float)
        full_poly_slope.iloc[-len(poly_slope):] = poly_slope.values
        full_poly_slope_ma5 = pd.Series(index=window_df['日期'], dtype=float)
        full_poly_slope_ma5.iloc[-len(poly_slope_ma5):] = poly_slope_ma5.values
        ax5.plot(window_df['日期'], full_poly_slope, color='#94a3b8', linewidth=1.0, alpha=0.6, label='MA20斜率')
        ax5.plot(window_df['日期'], full_poly_slope_ma5, color='#ea580c', linewidth=1.8, label='MA20斜率(MA5平滑)')
        ax5.axhline(0, color='#64748b', linestyle='--', linewidth=1.0)
        ax5.set_xlabel('日期')
        ax5.set_ylabel('价格斜率')
        ax5.grid(alpha=0.3)
        ax5.legend(loc='upper left')
        for spine in ['top', 'right', 'left', 'bottom']:
            ax5.spines[spine].set_visible(False)
        ax5.tick_params(axis='both', length=0)
        self._push_figure(fig5)

        slope_of_slope = pd.Series(poly_slope_ma5.values).diff()
        slope_of_slope_ma6 = slope_of_slope.rolling(6).mean()
        fig6, ax6 = plt.subplots(figsize=(14, 4))
        full_slope_of_slope = pd.Series(index=window_df['日期'], dtype=float)
        full_slope_of_slope.iloc[-len(slope_of_slope):] = slope_of_slope.values
        full_slope_of_slope_ma6 = pd.Series(index=window_df['日期'], dtype=float)
        full_slope_of_slope_ma6.iloc[-len(slope_of_slope_ma6):] = slope_of_slope_ma6.values
        ax6.plot(window_df['日期'], full_slope_of_slope, color='#94a3b8', linewidth=1.0, alpha=0.6, label='MA20斜率(MA5平滑)斜率')
        ax6.plot(window_df['日期'], full_slope_of_slope_ma6, color='#ea580c', linewidth=1.8, label='MA20斜率(MA5平滑)斜率(MA6平滑)')
        ax6.axhline(0, color='#64748b', linestyle='--', linewidth=1.0)
        ax6.set_xlabel('日期')
        ax6.set_ylabel('斜率变化')
        ax6.grid(alpha=0.3)
        ax6.legend(loc='upper left')
        for spine in ['top', 'right', 'left', 'bottom']:
            ax6.spines[spine].set_visible(False)
        ax6.tick_params(axis='both', length=0)
        self._push_figure(fig6)

        return window_df['收盘价'].reset_index(drop=True)

    def linearregression(self, data):
        try:
            x = np.arange(len(data)).reshape(-1, 1)
            y = np.array(data)
            model = LinearRegression()
            model.fit(x, y)
            slope = model.coef_[0]
            xdslope = slope / np.mean(data)
            return xdslope
        except Exception as e:
            print(e)
            return 0

    def fourier_analysis(self, seasonal_component, stock):
        try:
            seasonal_clean = seasonal_component.dropna().values
            n = len(seasonal_clean)
            fft_vals = fft(seasonal_clean)
            fft_freqs = fftfreq(len(seasonal_clean))
            positive_mask = fft_freqs > 0
            positive_freqs = fft_freqs[positive_mask]
            positive_fft = fft_vals[positive_mask]
            positive_amps = np.abs(positive_fft)
            main_indices = np.argsort(positive_amps)[::-1][:4]
            main_freqs = positive_freqs[main_indices]
            main_periods = 1 / main_freqs
            return main_periods[0]
        except Exception as e:
            print(e)
            return 9999

    def select_stocks(self):
        global charts
        global analysis_first_chart_dataset
        charts = []
        analysis_first_chart_dataset = {}
        for stock in self.stock_list:
            print(f"正在处理{stock}")
            data = self.get_stock_data(stock)
            if data is None:
                self.nodata_stock_list.append(stock)
                continue
            price_data = self.data_display(data)
            if len(price_data) < 100:
                self.new_stock_list.append(stock)
                continue
            if price_data.iloc[-1] >= 40:
                self.high_stock_price_list.append(stock)
                continue
            period = self.fourier_analysis(price_data, stock)
            xdslope = self.linearregression(price_data)
            if xdslope > 0.001:
                trend = "上升趋势"
                self.trend_upward_stock_list.append(stock)
            elif xdslope < -0.001:
                trend = "下降趋势"
                self.trend_downward_stock_list.append(stock)
            else:
                trend = "横盘震荡"
                self.trend_stable_stock_list.append(stock)
            if period <= 20:
                cycle_state = "短周期"
                self.period_upward_stock_list.append(stock)
            elif period <= 60:
                cycle_state = "中周期"
                self.period_stable_stock_list.append(stock)
            else:
                cycle_state = "长周期"
                self.period_downward_stock_list.append(stock)
            self.results[stock] = {
                "period": float(period),
                "slope": float(xdslope),
                "trend": trend,
                "cycle_state": cycle_state,
            }
        return self.results

USER_DATA_DIR = "user_data"

def create_user_dirs():
    if not os.path.exists(USER_DATA_DIR):
        os.makedirs(USER_DATA_DIR)

def _get_user_file(username):
    user_folder = os.path.join(USER_DATA_DIR, username)
    return os.path.join(user_folder, "账号信息.json")

def _load_user_data(username):
    user_file = _get_user_file(username)
    if not os.path.exists(user_file):
        return None
    with open(user_file, "r", encoding="utf-8") as f:
        return json.load(f)

def _save_user_data(username, data):
    user_file = _get_user_file(username)
    with open(user_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

def register_user(username, password, nickname, avatar_data=''):
    create_user_dirs()
    user_folder = os.path.join(USER_DATA_DIR, username)
    os.makedirs(user_folder, exist_ok=True)
    user_file = os.path.join(user_folder, "账号信息.json")
    if os.path.exists(user_file):
        return False
    with open(user_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "password": password,
                "nickname": nickname,
                "avatar": avatar_data,
            },
            f,
            ensure_ascii=False,
        )
    return True

def check_login(username, password):
    data = _load_user_data(username)
    if not data:
        return False
    return data.get("password") == password

def get_user_profile(username):
    data = _load_user_data(username)
    if not data:
        return {"nickname": username, "avatar": ""}
    return {
        "nickname": data.get("nickname") or username,
        "avatar": data.get("avatar") or "",
    }

def update_user_profile(username, nickname, avatar_data=None):
    data = _load_user_data(username)
    if not data:
        return False
    data["nickname"] = nickname
    if avatar_data:
        data["avatar"] = avatar_data
    _save_user_data(username, data)
    return True

def upload_to_data_url(e):
    try:
        raw = e.content.read()
        mime = e.type if getattr(e, "type", None) else "image/png"
        b64 = base64.b64encode(raw).decode("utf-8")
        return f"data:{mime};base64,{b64}"
    except Exception:
        return ""

@ui.page('/')
def root():
    ui.run_javascript('window.location.href = "/login"')

@ui.page('/login')
def login_page():
    ui.page_title('VTrade')
    ui.add_body_html("""
    <canvas id="login-bg-canvas" style="
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      z-index: 0;
      pointer-events: none;
      background: radial-gradient(circle at 20% 20%, #0f2a46 0%, #091a2e 55%, #061221 100%);
    "></canvas>
    <script>
    (function () {
      const canvas = document.getElementById('login-bg-canvas');
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const DPR = window.devicePixelRatio || 1;
      let w = 0, h = 0;
      const particles = [];
      let count = 30;
      let frameId = 0;
      function resize() {
        w = window.innerWidth;
        h = window.innerHeight;
        count = Math.max(20, Math.min(34, Math.floor((w * h) / 52000)));
        canvas.width = Math.floor(w * DPR);
        canvas.height = Math.floor(h * DPR);
        ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
      }
      function rand(min, max) { return Math.random() * (max - min) + min; }
      function init() {
        particles.length = 0;
        for (let i = 0; i < count; i++) {
          particles.push({
            x: rand(0, w),
            y: rand(0, h),
            vx: rand(-1.2, 1.2),
            vy: rand(-1.0, 1.0),
            r: rand(2.2, 4.5),
          });
        }
      }
      function tick() {
        frameId++;
        ctx.clearRect(0, 0, w, h);
        if (frameId % 2 === 0) {
          for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
              const a = particles[i], b = particles[j];
              const dx = a.x - b.x, dy = a.y - b.y;
              const d2 = dx * dx + dy * dy;
              if (d2 < 120 * 120) {
                const d = Math.sqrt(d2);
                const alpha = (1 - d / 120) * 0.22;
                ctx.strokeStyle = `rgba(147, 197, 253, ${alpha})`;
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.stroke();
              }
            }
          }
        }
        for (let i = 0; i < particles.length; i++) {
          const p = particles[i];
          p.x += p.vx;
          p.y += p.vy;
          if (p.x < p.r || p.x > w - p.r) p.vx *= -1;
          if (p.y < p.r || p.y > h - p.r) p.vy *= -1;
          p.x = Math.max(p.r, Math.min(w - p.r, p.x));
          p.y = Math.max(p.r, Math.min(h - p.r, p.y));
        }
        for (let i = 0; i < particles.length; i++) {
          for (let j = i + 1; j < particles.length; j++) {
            const a = particles[i], b = particles[j];
            const dx = b.x - a.x, dy = b.y - a.y;
            const dist = Math.hypot(dx, dy);
            const minDist = a.r + b.r;
            if (dist > 0 && dist < minDist) {
              const nx = dx / dist, ny = dy / dist;
              const overlap = (minDist - dist) * 0.5;
              a.x -= nx * overlap; a.y -= ny * overlap;
              b.x += nx * overlap; b.y += ny * overlap;
              const vx = a.vx - b.vx, vy = a.vy - b.vy;
              const impact = vx * nx + vy * ny;
              if (impact < 0) {
                a.vx -= impact * nx; a.vy -= impact * ny;
                b.vx += impact * nx; b.vy += impact * ny;
              }
            }
          }
        }
        for (const p of particles) {
          ctx.fillStyle = 'rgba(147, 197, 253, 0.88)';
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
          ctx.fill();
        }
        requestAnimationFrame(tick);
      }
      window.addEventListener('resize', () => { resize(); init(); });
      resize();
      init();
      tick();
    })();
    </script>
    """)
    with ui.column().style(
        'position: relative; z-index: 2; width: 500px; margin: 100px auto; padding: 30px; '
        'border-radius:10px; box-shadow: 0 0 15px rgba(0,0,0,0.1); background: rgba(255,255,255,0.95); '
        'backdrop-filter: blur(3px);'
    ):
        ui.label('VTrade').style('font-size: 28px; font-weight: bold; text-align: center; width: 100%; margin-bottom: 20px;')
        username = ui.input('用户名', value='').style('width: 100%; margin-bottom: 10px;')
        password = ui.input('密码', password=True, value='').style('width: 100%; margin-bottom: 20px;')
        msg = ui.label('').style('color: red; text-align: center;')
        def do_login():
            if check_login(username.value, password.value):
                ui.run_javascript(f'window.location.href = "/index?user={username.value}"')
            else:
                msg.set_text('❌ 用户名或密码错误！')
        ui.button('登录').style('width: 100%;').on('click', do_login)
        ui.button('去注册').style('width: 100%; margin-top: 10px;').on('click', lambda: ui.run_javascript('window.location.href="/register"'))

@ui.page('/register')
def register_page():
    with ui.column().style('width: 500px; margin: 100px auto; padding: 30px; border-radius:10px; box-shadow: 0 0 15px rgba(0,0,0,0.1);'):
        ui.label('👤 用户注册').style('font-size: 28px; font-weight: bold; text-align: center; margin-bottom: 20px;')
        nickname = ui.input('昵称').style('width: 100%; margin-bottom: 10px;')
        username = ui.input('用户名').style('width: 100%; margin-bottom: 10px;')
        password = ui.input('密码', password=True).style('width: 100%; margin-bottom: 10px;')
        msg = ui.label('').style('color: green; text-align: center;')
        def do_register():
            if not username.value or not nickname.value or not password.value:
                msg.set_text('❌ 请填写用户名、昵称和密码')
                return
            if register_user(username.value, password.value, nickname.value):
                msg.set_text('✅ 注册成功，即将跳转到登录...')
                ui.run_javascript('setTimeout(() => window.location.href="/login", 1500)')
            else:
                msg.set_text('❌ 用户名已存在')
        ui.button('注册').style('width: 100%;').on('click', do_register)
        ui.button('去登录').style('width: 100%; margin-top: 10px;').on('click', lambda: ui.run_javascript('window.location.href="/login"'))

@ui.page('/index')
def index(user: str = ''):
    ui.page_title('VTrade')
    profile = get_user_profile(user) if user else {"nickname": "管理员", "avatar": ""}
    display_name = profile.get("nickname") or user or "管理员"
    sh_chart_option = get_shanghai_index_option_2y()
    with ui.column().style('width: 100%; min-height: 100vh; background: linear-gradient(180deg,#0b1a2d 0%,#122b46 100%); color: #e6f1ff;'):
        with ui.row().style('width: 100%; justify-content: space-between; align-items: center; padding: 14px 28px; border-bottom: 1px solid rgba(255,255,255,0.15);'):
            with ui.row().style('align-items: center; gap: 12px; flex-wrap: wrap;'):
                ui.label('📈 VTrade').style('font-size: 26px; font-weight: 700; letter-spacing: 1px; margin-right: 8px;')
                ui.button('📊 策略回测').props('flat text-color=white') \
                    .style('padding: 8px 14px; font-size: 14px;') \
                    .on('click', lambda: ui.run_javascript(f'window.location.href="/backtest?user={user}"'))
                ui.button('💼 我的交易').props('flat text-color=white') \
                    .style('padding: 8px 14px; font-size: 14px;') \
                    .on('click', lambda: ui.notify('我的交易功能开发中'))
                ui.button('👤 我的账户').props('flat text-color=white') \
                    .style('padding: 8px 14px; font-size: 14px;') \
                    .on('click', lambda: ui.run_javascript(f'window.location.href="/account?user={user}"'))
                ui.button('🛠️ 设置').props('flat text-color=white') \
                    .style('padding: 8px 14px; font-size: 14px;') \
                    .on('click', lambda: ui.notify('设置功能开发中'))
            with ui.dropdown_button(f'👤 {display_name}', auto_close=True):
                ui.menu_item('个人信息', on_click=lambda: ui.run_javascript(f'window.location.href="/account?user={user}"'))
                ui.menu_item('退出登录', on_click=lambda: ui.run_javascript('window.location.href="/login"'))
        with ui.card().style('width: 95%; max-width: 1500px; margin: 18px auto 24px auto; background: #102740; color: #d7e9ff;'):
            ui.label('📊 上证指数').style('font-size: 18px; font-weight: 700; margin-bottom: 8px;')
            if sh_chart_option:
                ui.echart(sh_chart_option).style('width: 100%; height: 360px; border: none;')
            else:
                ui.label('暂时无法加载上证指数数据，请稍后再试。').style('opacity: 0.85;')

@ui.page('/account')
def account_page(user: str = ''):
    ui.page_title('个人信息')
    if not user:
        ui.run_javascript('window.location.href="/login"')
        return
    profile = get_user_profile(user)
    avatar_data = {'value': profile.get('avatar', '')}
    with ui.column().style('width: 100%; min-height: 100vh; background: #f2f6fb;'):
        with ui.row().style('width: 100%; justify-content: space-between; align-items: center; padding: 16px 24px; background:#10253d; color:#ecf4ff;'):
            ui.label('👤 个人信息').style('font-size: 24px; font-weight: 700;')
            ui.button('🔙 返回首页').props('flat color=white') \
                .on('click', lambda: ui.run_javascript(f'window.location.href="/index?user={user}"'))
        with ui.card().style('width: 560px; margin: 30px auto; padding: 20px;'):
            ui.label(f'账号：{user}').style('font-size: 14px; color:#4a5568; margin-bottom: 8px;')
            preview = ui.image(avatar_data['value']).style(
                'width: 120px; height: 120px; border-radius: 50%; object-fit: cover; margin: 10px auto;'
            )
            nickname_input = ui.input('昵称', value=profile.get('nickname', user)).style('width: 100%; margin: 10px 0;')
            msg = ui.label('').style('color: #2d3748; margin-bottom: 8px;')
            def on_account_upload(e):
                img = upload_to_data_url(e)
                if not img:
                    msg.set_text('❌ 头像上传失败，请重试')
                    return
                avatar_data['value'] = img
                preview.set_source(img)
                msg.set_text('✅ 已选新头像，点击保存后生效')
            ui.upload(
                on_upload=on_account_upload,
                auto_upload=True,
                max_files=1,
                label='上传头像'
            ).props('accept=image/*').style('width: 100%; margin: 8px 0 12px 0;')
            def save_profile():
                new_nick = (nickname_input.value or '').strip()
                if not new_nick:
                    msg.set_text('❌ 昵称不能为空')
                    return
                ok = update_user_profile(user, new_nick, avatar_data['value'])
                if ok:
                    msg.set_text('✅ 资料已更新')
                else:
                    msg.set_text('❌ 更新失败，请重新登录后再试')
            ui.button('保存修改').props('color=primary').style('width: 100%;').on('click', save_profile)

@ui.page('/backtest')
def backtest_page(user: str = ''):
    ui.page_title('策略回测')
    with ui.column().style('width: 100%; min-height: 100vh; background: #f2f6fb;'):
        with ui.row().style('width: 100%; justify-content: space-between; align-items: center; padding: 16px 24px; background:#10253d; color:#ecf4ff;'):
            ui.label('📊 策略回测').style('font-size: 24px; font-weight: 700;')
            ui.button('🔙 返回首页').props('flat color=white') \
                .on('click', lambda: ui.run_javascript(f'window.location.href="/index?user={user}"'))
        with ui.row().style('width: 98%; max-width: 1800px; margin: 18px auto; gap: 16px; align-items: flex-start;'):
            with ui.card().style('width: 360px; min-width: 320px; background: #ffffff;'):
                ui.label('⚙️ 回测参数').style('font-size: 20px; font-weight: 700;')
                bt_stock_input = ui.input(label='股票代码', placeholder='例如：sh600028', value='sh600028') \
                    .style('width: 100%; margin-top: 8px;')
                strategy_select = ui.select(
                    ['多均线策略', '趋势策略'],
                    value='多均线策略',
                    label='策略类型'
                ).style('width: 100%; margin-top: 10px;')
                beijing_tz = pytz.timezone('Asia/Shanghai')
                now_beijing = datetime.now(beijing_tz)
                default_start = (now_beijing - timedelta(days=365)).strftime('%Y-%m-%d')
                default_end = now_beijing.strftime('%Y-%m-%d')
                with ui.row().style('width: 100%; gap: 8px; margin-top: 10px;'):
                    bt_start_date = ui.input(label='开始日期', value=default_start, placeholder='YYYY-MM-DD') \
                        .style('flex: 1;')
                    bt_end_date = ui.input(label='结束日期', value=default_end, placeholder='YYYY-MM-DD') \
                        .style('flex: 1;')
                bt_capital_input = ui.number(label='初始资金(元)', value=100000, format='%.0f') \
                    .style('width: 100%; margin-top: 10px;')
                bt_position_pct = ui.number(
                    label='股票仓位(%)',
                    value=100,
                    min=1,
                    max=100,
                    format='%.0f',
                ).style('width: 100%; margin-top: 10px;')
                ui.label(
                    '100% 为全仓进出；调低则仅部分资金参与涨跌（固定比例），'
                    '与「一次卖出一半、再卖一半」等分批规则不同，后者需在策略里单独建模。'
                ).style('font-size: 11px; color:#718096; margin-top: 6px; line-height: 1.45;')
                bt_button = ui.button('🚀 开始回测').props('type="button" color=primary') \
                    .style('width: 100%; margin-top: 14px; padding: 10px 0;')
                bt_status_label = ui.label('等待回测...').style('font-size: 14px; color:#4a5568; margin-top: 12px;')
            with ui.column().style('flex: 1; gap: 12px; min-width: 760px;'):
                with ui.row().style('gap: 12px; flex-wrap: wrap;'):
                    metric_labels = {}
                    for name in ['累计收益率', '年化收益率', '最大回撤', '年化波动率', '夏普比率', '交易次数', '胜率']:
                        with ui.card().style('flex: 1; min-width: 180px;'):
                            ui.label(name).style('font-size: 12px; color:#718096;')
                            metric_labels[name] = ui.label('--').style('font-size: 24px; font-weight: 700; color:#1a365d;')
                bt_chart_card = ui.card().style('width: 100%;')
                latest_bt_chart_src = {'value': ''}
                with bt_chart_card:
                    with ui.row().style('width: 100%; justify-content: space-between; align-items: center;'):
                        ui.label('📉 回测净值').style('font-size: 18px; font-weight: 700;')
                        ui.button('🔍 放大').props('flat color=primary dense').on(
                            'click',
                            lambda: (
                                bt_preview_image.set_source(latest_bt_chart_src['value']),
                                bt_preview_dialog.open(),
                            ),
                        )
                    bt_chart = ui.image('').props('id=bt_chart_img').style('width: 100%; height: auto;')
                with ui.dialog() as bt_preview_dialog, ui.card().style('width: 90vw; max-width: 1400px;'):
                    with ui.row().style('width: 100%; justify-content: space-between; align-items: center;'):
                        ui.label('回测图预览').style('font-size: 18px; font-weight: 700;')
                        ui.button('关闭').props('flat color=primary').on('click', bt_preview_dialog.close)
                    bt_preview_image = ui.image('').style('width: 100%; height: auto; max-height: 80vh; object-fit: contain;')
                ui.label('🧾 近20笔交易记录').style('font-size: 18px; font-weight: 700;')
                trade_columns = [
                    {'name': '买入日期', 'label': '买入日期', 'field': '买入日期', 'align': 'left'},
                    {'name': '卖出日期', 'label': '卖出日期', 'field': '卖出日期', 'align': 'left'},
                    {'name': '买入价', 'label': '买入价', 'field': '买入价', 'align': 'right'},
                    {'name': '卖出价', 'label': '卖出价', 'field': '卖出价', 'align': 'right'},
                    {'name': '区间收益', 'label': '标的区间涨跌(%)', 'field': '区间收益', 'align': 'right'},
                    {'name': '股票仓位', 'label': '本策略股票仓位(%)', 'field': '股票仓位', 'align': 'right'},
                    {'name': '组合贡献', 'label': '近似组合贡献(%)', 'field': '组合贡献', 'align': 'right'},
                ]
                trade_table = ui.table(
                    columns=trade_columns,
                    rows=[],
                    row_key='row_id',
                ).style('width: 100%; background: #fff;')
        result_holder = {'metric': None, 'chart': None, 'trades': [], 'done': False, 'error': None}

        def do_backtest():
            try:
                stock_code = bt_stock_input.value.strip()
                if not stock_code:
                    result_holder['error'] = '请输入有效股票代码'
                    result_holder['done'] = True
                    return
                bt_status_label.set_text(f'🔄 正在回测 {stock_code}...')
                start_date = bt_start_date.value.strip()
                end_date = bt_end_date.value.strip()
                selector = AdvancedStockSelector([stock_code], start_date, end_date)
                price_data = selector.get_stock_data(stock_code)
                if price_data is None or price_data.empty:
                    result_holder['error'] = '获取数据失败'
                    result_holder['done'] = True
                    return
                pct = float(bt_position_pct.value if bt_position_pct.value is not None else 100)
                pct = max(1.0, min(100.0, pct)) / 100.0
                backtest_result = run_strategy_backtest(
                    price_data,
                    strategy_select.value,
                    float(bt_capital_input.value or 100000),
                    position_pct=pct,
                )
                if backtest_result is None:
                    result_holder['error'] = '数据量太少'
                    result_holder['done'] = True
                    return
                result_holder['metric'] = backtest_result['metrics']
                result_holder['chart'] = backtest_result['chart']
                result_holder['trades'] = backtest_result['trades']
                result_holder['done'] = True
            except Exception as e:
                result_holder['error'] = str(e)
                result_holder['done'] = True

        def update_ui():
            if result_holder['error']:
                bt_status_label.set_text(f"❌ {result_holder['error']}")
                return
            if not result_holder['done']:
                return
            metric = result_holder['metric']
            metric_labels['累计收益率'].set_text(f"{metric['累计收益率'] * 100:.2f}%")
            metric_labels['年化收益率'].set_text(f"{metric['年化收益率'] * 100:.2f}%")
            metric_labels['最大回撤'].set_text(f"{metric['最大回撤'] * 100:.2f}%")
            metric_labels['年化波动率'].set_text(f"{metric['年化波动率'] * 100:.2f}%")
            metric_labels['夏普比率'].set_text(f"{metric['夏普比率']:.2f}")
            metric_labels['交易次数'].set_text(str(metric['交易次数']))
            metric_labels['胜率'].set_text(f"{metric['胜率'] * 100:.2f}%")
            bt_chart.set_source(result_holder['chart'])
            latest_bt_chart_src['value'] = result_holder['chart']
            trade_table.rows = result_holder['trades']
            trade_table.update()
            bt_status_label.set_text('✅ 回测完成')

        polling_timer = None

        def check_result():
            if result_holder['done']:
                update_ui()
                if polling_timer:
                    polling_timer.deactivate()

        def run_backtest():
            nonlocal polling_timer
            result_holder['done'] = False
            result_holder['error'] = None
            result_holder['metric'] = None
            result_holder['chart'] = None
            result_holder['trades'] = []
            import threading
            t = threading.Thread(target=do_backtest)
            t.daemon = True
            t.start()
            polling_timer = ui.timer(0.5, check_result, active=True)

        bt_button.on('click', run_backtest)

if __name__ == "__main__":
    ui.run(host='0.0.0.0', port=8082, reload=False)
