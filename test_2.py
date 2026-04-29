import akshare as ak
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from datetime import date, timedelta
from PyEMD import EMD

plt.switch_backend('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def plot_imf_chart(df, strategy_name='IMF分析'):
    """绘制IMF分量图（不依赖回测结果）"""
    df = df.copy()
    df['日期'] = pd.to_datetime(df['日期'])
    df = df.sort_values('日期').reset_index(drop=True)
    df['收盘价'] = pd.to_numeric(df['收盘价'], errors='coerce')
    df = df.dropna(subset=['收盘价'])
    
    close_raw = df['收盘价'].values
    equity_dates = df['日期'].values
    
    # EMD分解
    emd = EMD()
    imfs = emd.emd(close_raw)
    print(f"[EMD分解] 共分解出 {len(imfs)} 个IMF分量")
    
    n_imf = min(7, len(imfs))
    imf_start = 4  # 从IMF5开始（跳过IMF4）
    imf_labels = [f'IMF{i+1}' for i in range(imf_start, n_imf)]
    for i in range(imf_start, n_imf):
        print(f"[EMD分解] IMF{i+1} 标准差: {np.std(imfs[i]):.4f}")
    
    # 绘制图表
    n_display = n_imf - imf_start  # 显示的IMF数量
    fig = plt.figure(figsize=(14, 7 + n_display * 2))
    gs = fig.add_gridspec(n_display + 4, 1, height_ratios=[2] + [1] * (n_display + 3), hspace=1.0)
    ax_eq = fig.add_subplot(gs[0])
    ax_fft = [fig.add_subplot(gs[i+1], sharex=ax_eq) for i in range(n_display)]
    ax_slope = fig.add_subplot(gs[n_display + 1], sharex=ax_eq)
    ax_hist = fig.add_subplot(gs[-2])
    ax_return = fig.add_subplot(gs[-1])
    
    ax_eq.plot(equity_dates, close_raw, label='原始收盘价', color='#2563eb', linewidth=1.5)
    total_days = (pd.Timestamp(equity_dates[-1]) - pd.Timestamp(equity_dates[0])).days
    total_months = total_days / 30
    ax_eq.set_title(f'原始数据 (日期间隔: {total_months:.1f}月, 总数据: {len(close_raw)/30:.1f}月)')
    ax_eq.set_ylabel('价格')
    ax_eq.grid(alpha=0.3)
    ax_eq.legend(loc='upper left')
    
    colors = ['#22c55e', '#06b6d4', '#8b5cf6', '#ec4899']
    intervals = []  # 存储时间间隔数据
    returns = []    # 存储涨幅数据
    
    for i in range(imf_start, n_imf):
        imf_idx = i - imf_start
        ax_fft[imf_idx].plot(equity_dates, imfs[i], color=colors[imf_idx], linewidth=1.2, label=f'{imf_labels[imf_idx]}')
        ax_fft[imf_idx].set_title(f'{imf_labels[imf_idx]} 分量 (标准差={np.std(imfs[i]):.2f})')
        ax_fft[imf_idx].set_ylabel('值')
        ax_fft[imf_idx].grid(alpha=0.3)
        ax_fft[imf_idx].legend(loc='upper right', fontsize=8)
        
        # IMF5标记极值点
        if imf_labels[imf_idx] == 'IMF5':
            imf5 = imfs[i]
            # 找极值点
            diff1 = np.diff(imf5)
            peaks = np.where((diff1[:-1] > 0) & (diff1[1:] <= 0))[0] + 1  # 极大值
            valleys = np.where((diff1[:-1] < 0) & (diff1[1:] >= 0))[0] + 1  # 极小值
            ax_fft[imf_idx].scatter(equity_dates[peaks], imf5[peaks], color='#f59e0b', s=25, zorder=5, label='峰值', marker='^')
            ax_fft[imf_idx].scatter(equity_dates[valleys], imf5[valleys], color='#06b6d4', s=25, zorder=5, label='谷值', marker='v')
            # 显示原始价格
            for idx in peaks:
                ax_fft[imf_idx].annotate(f'{close_raw[idx]:.2f}', (equity_dates[idx], imf5[idx]),
                    textcoords='offset points', xytext=(0, 8), ha='center', fontsize=7, color='#f59e0b')
            for idx in valleys:
                ax_fft[imf_idx].annotate(f'{close_raw[idx]:.2f}', (equity_dates[idx], imf5[idx]),
                    textcoords='offset points', xytext=(0, -12), ha='center', fontsize=7, color='#06b6d4')
            
            # 计算极值点间时间间隔和涨幅
            all_extremes = np.sort(np.concatenate([peaks, valleys]))
            for j in range(len(all_extremes) - 1):
                days = (equity_dates[all_extremes[j+1]] - equity_dates[all_extremes[j]]).astype('timedelta64[D]').astype(int)
                intervals.append(days)
                price_change = (close_raw[all_extremes[j+1]] - close_raw[all_extremes[j]]) / close_raw[all_extremes[j]] * 100
                returns.append(price_change)
    
    # 绘制IMF5斜率图
    if 'imf5' in dir():
        imf5_diff = np.gradient(imf5)
        ax_slope.plot(equity_dates, imf5_diff, color='#f59e0b', linewidth=1.2, label='IMF5斜率')
        ax_slope.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
        # 标注斜率=0的点（区分极大值和极小值）
        diff1 = imf5_diff
        # 从负变正（极小值点）
        valley_slope = np.where((diff1[:-1] < 0) & (diff1[1:] >= 0))[0]
        # 从正变负（极大值点）
        peak_slope = np.where((diff1[:-1] > 0) & (diff1[1:] <= 0))[0]
        ax_slope.scatter(equity_dates[valley_slope], imf5_diff[valley_slope], color='#06b6d4', s=30, zorder=5, marker='v')
        ax_slope.scatter(equity_dates[peak_slope], imf5_diff[peak_slope], color='#f59e0b', s=30, zorder=5, marker='^')
        # 显示斜率数值
        for idx in valley_slope:
            ax_slope.annotate(f'{imf5_diff[idx]:.4f}', (equity_dates[idx], imf5_diff[idx]),
                textcoords='offset points', xytext=(0, -15), ha='center', fontsize=7, color='#06b6d4')
        for idx in peak_slope:
            ax_slope.annotate(f'{imf5_diff[idx]:.4f}', (equity_dates[idx], imf5_diff[idx]),
                textcoords='offset points', xytext=(0, 8), ha='center', fontsize=7, color='#f59e0b')
        ax_slope.set_title(f'IMF5斜率 (最大值:{imf5_diff.max():.4f}, 最小值:{imf5_diff.min():.4f}, 今日:{imf5_diff[-1]:.4f})')
        ax_slope.set_ylabel('斜率')
        ax_slope.grid(alpha=0.3)
    
    # 绘制时间间隔柱状图
    if intervals:
        avg_interval = np.mean(intervals)
        std_interval = np.std(intervals)
        max_interval = np.max(intervals)
        ax_hist.bar(range(len(intervals)), intervals, color='#6366f1', alpha=0.7)
        ax_hist.axhline(y=avg_interval, color='#ef4444', linestyle='--', linewidth=1.5, label=f'平均: {avg_interval:.1f}天')
        cv_interval = std_interval / avg_interval
        ax_hist.set_title(f'IMF5极值点时间间隔 (平均: {avg_interval:.1f}天, 标准差: {std_interval:.1f}天, 最大: {max_interval:.1f}天, CV: {cv_interval:.2f})')
        ax_hist.set_ylabel('天数')
        ax_hist.legend()
        ax_hist.grid(alpha=0.3, axis='y')
        print(f"[IMF5极值点分析] 共{len(intervals)+1}个极值点，相邻平均间隔: {avg_interval:.1f}天，标准差: {std_interval:.1f}天")
    
    # 绘制涨幅柱状图
    if returns:
        up_returns = [r for r in returns if r > 0]  # 只取上涨的涨幅
        if up_returns:
            avg_return = np.mean(up_returns)
            std_return = np.std(up_returns)
            min_return = np.min(up_returns)
            total_return = np.sum(up_returns)
            ax_return.bar(range(len(up_returns)), up_returns, color='#22c55e', alpha=0.7)
            ax_return.axhline(y=avg_return, color='#ef4444', linestyle='--', linewidth=1.5, label=f'平均: {avg_return:.2f}%')
            cv_return = std_return / avg_return
            ax_return.set_title(f'IMF5上涨间隔涨幅 (平均: {avg_return:.2f}%, 标准差: {std_return:.2f}%, 最小: {min_return:.2f}%, 总涨幅: {total_return:.2f}%, CV: {cv_return:.2f})')
            ax_return.set_ylabel('涨幅(%)')
            ax_return.legend()
            ax_return.grid(alpha=0.3, axis='y')
            print(f"[IMF5涨幅分析] 共{len(up_returns)}个上涨间隔，平均涨幅: {avg_return:.2f}%，标准差: {std_return:.2f}%")
        else:
            ax_return.set_title('IMF5上涨间隔涨幅 (无上涨间隔)')
    
    ax_hist.set_xlabel('间隔序号')
    ax_fft[-1].set_xlabel('日期')
    ax_return.set_xlabel('上涨间隔序号')
    
    plt.tight_layout()
    plt.show()
    print("[图表显示] 图表已显示")
    
    return True

def calculate_max_drawdown(equity_curve):
    if not equity_curve:
        return 0.0
    arr = np.array(equity_curve, dtype=float)
    running_max = np.maximum.accumulate(arr)
    drawdown = (arr - running_max) / running_max
    return float(abs(np.min(drawdown)))

def run_strategy_backtest(
    price_df,
    strategy_name='多均线策略',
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
    volume_raw = df['成交量'].loc[mask].reset_index(drop=True).values
    close_denoised = close_denoised.loc[mask].reset_index(drop=True).values
    ma5 = df['收盘价'].rolling(5).mean().loc[mask].reset_index(drop=True).values
    ma10 = df['收盘价'].rolling(10).mean().loc[mask].reset_index(drop=True).values
    ma20 = df['收盘价'].rolling(20).mean().loc[mask].reset_index(drop=True).values
    ma30 = df['收盘价'].rolling(30).mean().loc[mask].reset_index(drop=True).values
    ma60 = df['收盘价'].rolling(60).mean().loc[mask].reset_index(drop=True).values
    ma90 = df['收盘价'].rolling(90).mean().loc[mask].reset_index(drop=True).values
    # MA5简单差分斜率
    ma5_diff_slope = np.zeros(len(close_raw))
    ma5_diff_slope[1:] = ma5[1:] - ma5[:-1]
    ma5_diff_slope[0] = 0
    

    # FFT分析：计算原始收盘价的前5个最大振幅主频
    n = len(close_raw)
    # EMD分解：将原始收盘价进行经验模态分解
    emd = EMD()
    imfs = emd.emd(close_raw)
    print(f"[EMD分解] 共分解出 {len(imfs)} 个IMF分量")
    # 取IMF4、IMF5、IMF6、IMF7分量
    n_imf = min(7, len(imfs))
    imf_start = 3  # 从IMF4开始
    imf_labels = [f'IMF{i+1}' for i in range(imf_start, n_imf)]
    for i in range(imf_start, n_imf):
        print(f"[EMD分解] IMF{i+1} 标准差: {np.std(imfs[i]):.4f}")
    
    if len(df_work) < 30:
        return None

    position_pct = float(np.clip(position_pct, 0.01, 1.0))

    window = 31
    polyorder = 3
    slope_smooth_window = 5
    sg_filtered = np.zeros(len(close_raw))
    slope = np.zeros(len(close_raw))
    slope_raw = np.zeros(len(close_raw))

    # MA5抛物线拟合参数
    ma_fit_window = 20  # 使用前20个点拟合
    ma_fit_order = 1    # 一阶多项式拟合（一次项系数即斜率）
    ma_slope = np.zeros(len(close_raw))  # MA5拟合的一次项系数

    signal = np.zeros(len(df_work), dtype=int)
    actual_position_ratio = np.full(len(df_work), 0.0)
    current_equity = initial_capital
    current_position_ratio = 0.0
    last_action_idx = -999
    min_action_interval = 2
    slope_prev = 0
    buy_price = 0.0
    last_sell_idx = -1
    buy_idx = -1  # 记录买入时的索引
    max_hold_days = 10  # 最大持仓天数
    ma_diff_slope_prev = 0  # 上一时刻的MA5差分斜率
    
    # 直接记录买卖点索引
    buy_points = []
    sell_points = []

    for i in range(len(df_work)):
        if i > window:
            start_idx_prev = max(0, (i-1) - window + 1)
            x_prev = np.arange(start_idx_prev, i)
            y_prev = close_raw[start_idx_prev:i]
            if len(x_prev) >= polyorder + 1:
                coeffs_prev = np.polyfit(x_prev, y_prev, polyorder)
                sg_prev = np.polyval(coeffs_prev, i - 1)
            else:
                sg_prev = close_raw[i - 1]

            start_idx_prev2 = max(0, (i-2) - window + 1)
            x_prev2 = np.arange(start_idx_prev2, i - 1)
            y_prev2 = close_raw[start_idx_prev2:i - 1]
            if len(x_prev2) >= polyorder + 1:
                coeffs_prev2 = np.polyfit(x_prev2, y_prev2, polyorder)
                sg_prev2 = np.polyval(coeffs_prev2, i - 2)
            else:
                sg_prev2 = close_raw[i - 2]

            start_idx_curr = max(0, i - window + 1)
            x_curr = np.arange(start_idx_curr, i + 1)
            y_curr = close_raw[start_idx_curr:i + 1]
            if len(x_curr) >= polyorder + 1:
                coeffs_curr = np.polyfit(x_curr, y_curr, polyorder)
                sg_curr = np.polyval(coeffs_curr, i)
            else:
                sg_curr = close_raw[i]
            sg_filtered[i] = sg_curr

            slope_raw[i] = sg_prev - sg_prev2

            if i >= slope_smooth_window:
                slope[i] = np.mean(slope_raw[i - slope_smooth_window + 1:i + 1])
            else:
                slope[i] = slope_raw[i]

            valid = not (np.isnan(sg_prev) or np.isnan(sg_prev2) or np.isnan(slope[i]))

            # MA5抛物线拟合，计算一次项系数
            if i >= ma_fit_window:
                ma_x = np.arange(i - ma_fit_window, i)
                ma_y = ma5[i - ma_fit_window:i]
                if len(ma_x) >= ma_fit_order + 1:
                    ma_coeffs = np.polyfit(ma_x, ma_y, ma_fit_order)
                    ma_slope[i] = ma_coeffs[0]  # 一次项系数
                else:
                    ma_slope[i] = 0
            else:
                ma_slope[i] = 0

            # 买卖信号判断（基于MA5差分斜率）
            # 买入：MA5斜率由负变为非负（>=0）
            # 卖出：MA5斜率由正变为非正（<=0）或持仓超过10天
            prev_slope = ma5_diff_slope[i-1] if i > 0 else 0
            buy_cond = valid and (prev_slope < 0) and (ma5_diff_slope[i] >= 0)
            hold_days = i - buy_idx if buy_idx > 0 else 999
            sell_cond = valid and ((prev_slope > 0) and ((ma5_diff_slope[i] <= 0) or (hold_days >= max_hold_days)))

            can_action = (i - last_action_idx) >= min_action_interval

            if current_position_ratio > 0 and valid:
                daily_r = (close_raw[i] - close_raw[i-1]) / close_raw[i-1]
                current_equity = current_equity * (1 + daily_r * current_position_ratio)

            action_taken = False

            if current_position_ratio > 0 and sell_cond and can_action:
                hold_days = i - buy_idx
                print(f"[卖出] 日期: {df_work['日期'].iloc[i]}, 前日斜率: {prev_slope:.6f}, 当日斜率: {ma5_diff_slope[i]:.6f}, 持仓天数: {hold_days}")
                sell_points.append(i)
                last_action_idx = i
                last_sell_idx = i
                current_position_ratio = 0
                signal[i] = 0
                actual_position_ratio[i] = 0
                action_taken = True
                buy_price = 0.0
                buy_idx = -1

            elif current_position_ratio == 0 and buy_cond and can_action:
                print(f"[买入] 日期: {df_work['日期'].iloc[i]}, 价格: {close_raw[i]:.2f}, 前日斜率: {prev_slope:.6f}, 当日斜率: {ma5_diff_slope[i]:.6f}")
                buy_points.append(i)
                last_action_idx = i
                current_position_ratio = 1.0
                buy_price = close_raw[i]
                buy_idx = i
                signal[i] = 1
                actual_position_ratio[i] = 1.0
                action_taken = True

            if not action_taken:
                signal[i] = 1 if current_position_ratio > 0 else 0
                actual_position_ratio[i] = current_position_ratio

            slope_prev = slope[i]
        else:
            signal[i] = 0
            actual_position_ratio[i] = 0
            slope_prev = 0
            ma_diff_slope_prev = 0

    position = np.roll(signal, 1)
    position[0] = 0

    daily_ret = np.zeros(len(df_work))
    daily_ret[1:] = (close_raw[1:] - close_raw[:-1]) / close_raw[:-1]
    daily_ret[0] = 0

    actual_pos_ratio = np.roll(actual_position_ratio, 1)
    actual_pos_ratio[0] = 0
    exposure = actual_pos_ratio

    strategy_ret = exposure * daily_ret
    equity = np.cumprod(1 + strategy_ret) * initial_capital
    benchmark = np.cumprod(1 + daily_ret) * initial_capital
    equity_dates = df_work['日期'].values

    trade_points = np.diff(actual_position_ratio)
    buy_idx = np.where(trade_points > 0)[0]
    sell_idx = np.where(trade_points < 0)[0]

    # 使用直接记录的买卖点
    buy_idx = np.array(buy_points)
    sell_idx = np.array(sell_points)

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

    fig = plt.figure(figsize=(14, 16))
    gs = fig.add_gridspec(5, 1, height_ratios=[2, 1, 1, 1, 1], hspace=0.6)
    ax_eq = fig.add_subplot(gs[0])
    ax_fft = [fig.add_subplot(gs[i], sharex=ax_eq) for i in range(1, 5)]

    ax_eq.plot(equity_dates, close_raw, label='原始收盘价', color='#2563eb', linewidth=1.5)
    total_days = (pd.Timestamp(equity_dates[-1]) - pd.Timestamp(equity_dates[0])).days
    total_months = total_days / 30
    ax_eq.set_title(f'原始数据 (日期间隔: {total_months:.1f}月, 总数据: {len(close_raw)/30:.1f}月)')
    ax_eq.set_ylabel('价格')
    ax_eq.grid(alpha=0.3)
    ax_eq.legend(loc='upper left')

    # 绘制IMF4、IMF5、IMF6、IMF7分量图
    colors = ['#22c55e', '#06b6d4', '#8b5cf6', '#ec4899']
    for i in range(imf_start, n_imf):
        imf_idx = i - imf_start
        ax_fft[imf_idx].plot(equity_dates, imfs[i], color=colors[imf_idx], linewidth=1.2, label=f'{imf_labels[imf_idx]}')
        ax_fft[imf_idx].set_title(f'{imf_labels[imf_idx]} 分量 (标准差={np.std(imfs[i]):.2f})')
        ax_fft[imf_idx].set_ylabel('值')
        ax_fft[imf_idx].grid(alpha=0.3)
        ax_fft[imf_idx].legend(loc='upper right', fontsize=8)
    ax_fft[n_imf - imf_start - 1].set_xlabel('日期')

    print(f"[图表生成] 开始保存图片...")

    try:
        fig.savefig('backtest_result.png', format='png', bbox_inches='tight', dpi=100)
        plt.show()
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
            'ma5_diff_slope': ma5_diff_slope,
        }
    except Exception as e:
        import traceback
        print(f"[图表生成] 保存图片失败: {e}")
        traceback.print_exc()
        return None


if __name__ == '__main__':
    stock_code = 'sh600048'
    start_date = '2022-07-01'
    end_date = date.today().strftime('%Y-%m-%d')

    print(f"正在获取 {stock_code} 的数据...")
    df = ak.stock_zh_a_daily(
        symbol=stock_code,
        start_date=start_date.replace('-', ''),
        end_date=end_date.replace('-', ''),
        adjust='qfq'
    )
    df.rename(columns={
        'date': '日期', 'close': '收盘价', 'open': '开盘价',
        'high': '最高价', 'low': '最低价', 'volume': '成交量'
    }, inplace=True)

    print(f"数据获取成功，共 {len(df)} 条记录")
    print(f"日期范围: {df['日期'].min()} ~ {df['日期'].max()}")

    # 显示IMF图表（不进行回测）
    print("显示IMF图表...")
    plot_imf_chart(df, strategy_name='MA5抛物线拟合策略')
