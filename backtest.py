import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class TradingBacktester:
    def __init__(self,
                 symbol: str = "BTC-USD",
                 initial_balance: float = 10000,
                 risk_per_trade: float = 0.02,
                 rsi_threshold: float = 40,
                 tp_pct: float = 0.03,
                 sl_pct: float = 0.015,
                 rsi_period: int = 14,
                 volume_ma_period: int = 20):

        self.symbol = symbol
        self.initial_balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.rsi_threshold = rsi_threshold
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.rsi_period = rsi_period
        self.volume_ma_period = volume_ma_period

        # Results storage
        self.trades = []
        self.equity_curve = []
        self.data = None

    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def get_historical_data(self, period: str = "1mo", interval: str = "1h") -> pd.DataFrame:
        """Fetch historical data for backtesting"""
        try:
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(period=period, interval=interval)

            if data.empty:
                raise Exception("No data received")

            # Calculate indicators
            data['RSI'] = self.calculate_rsi(data['Close'], self.rsi_period)
            data['Volume_MA'] = data['Volume'].rolling(window=self.volume_ma_period).mean()

            # Forward fill any NaN values
            data = data.fillna(method='ffill').dropna()

            print(f"📊 Loaded {len(data)} data points from {data.index[0]} to {data.index[-1]}")

            return data

        except Exception as e:
            print(f"Error fetching historical data: {e}")
            return None

    def check_entry_signal(self, data: pd.DataFrame, idx: int) -> bool:
        """Check if entry conditions are met at given index"""
        if idx < max(self.rsi_period, self.volume_ma_period, 20):
            return False

        current_rsi = data['RSI'].iloc[idx]
        current_close = data['Close'].iloc[idx]
        current_volume = data['Volume'].iloc[idx]
        current_volume_ma = data['Volume_MA'].iloc[idx]

        if pd.isna(current_rsi) or pd.isna(current_volume_ma):
            return False

        # Look back 10 periods for support level
        lookback_start = max(0, idx - 10)
        prev_lows = data['Low'].iloc[lookback_start:idx]

        if len(prev_lows) == 0:
            return False

        recent_support = prev_lows.min()

        # Entry conditions (same as original strategy)
        condition = (current_rsi < self.rsi_threshold and
                     current_close > recent_support * 1.005 and
                     current_volume > current_volume_ma)

        return condition

    def simulate_trade(self, entry_idx: int, data: pd.DataFrame) -> Optional[Dict]:
        """Simulate a single trade from entry to exit"""
        entry_price = data['Close'].iloc[entry_idx]
        entry_time = data.index[entry_idx]

        # Calculate position sizing
        risk_amount = self.risk_per_trade
        stop_loss = entry_price * (1 - self.sl_pct)
        take_profit = entry_price * (1 + self.tp_pct)

        # Look for exit conditions in future bars
        exit_idx = None
        exit_price = None
        exit_reason = None

        # Search forward for exit
        for i in range(entry_idx + 1, len(data)):
            current_high = data['High'].iloc[i]
            current_low = data['Low'].iloc[i]
            current_close = data['Close'].iloc[i]

            # Check stop loss first (more conservative)
            if current_low <= stop_loss:
                exit_idx = i
                exit_price = stop_loss
                exit_reason = "stop_loss"
                break

            # Check take profit
            if current_high >= take_profit:
                exit_idx = i
                exit_price = take_profit
                exit_reason = "take_profit"
                break

        # If no exit found, close at end of data
        if exit_idx is None:
            exit_idx = len(data) - 1
            exit_price = data['Close'].iloc[exit_idx]
            exit_reason = "end_of_data"

        exit_time = data.index[exit_idx]

        # Calculate P&L
        if exit_reason == "stop_loss":
            pnl_pct = -self.risk_per_trade
        elif exit_reason == "take_profit":
            pnl_pct = self.risk_per_trade * (self.tp_pct / self.sl_pct)
        else:
            # For end_of_data, calculate actual P&L
            price_change_pct = (exit_price - entry_price) / entry_price
            pnl_pct = self.risk_per_trade * (price_change_pct / self.sl_pct)

        return {
            'entry_time': entry_time,
            'exit_time': exit_time,
            'entry_idx': entry_idx,
            'exit_idx': exit_idx,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'pnl_pct': pnl_pct,
            'exit_reason': exit_reason,
            'duration_hours': (exit_time - entry_time).total_seconds() / 3600,
            'rsi_at_entry': data['RSI'].iloc[entry_idx]
        }

    def run_backtest(self, period: str = "1mo", interval: str = "1h") -> Dict:
        """Run the complete backtest"""
        print(f"🔄 Running backtest for {self.symbol}")
        print(f"Period: {period}, Interval: {interval}")
        print(f"Strategy: RSI < {self.rsi_threshold}, TP: {self.tp_pct * 100:.1f}%, SL: {self.sl_pct * 100:.1f}%")

        # Get historical data
        self.data = self.get_historical_data(period, interval)
        if self.data is None:
            return {}

        # Initialize tracking variables
        self.trades = []
        balance = self.initial_balance
        in_position = False
        current_trade_exit_idx = 0

        # Simulate trading
        for i in range(len(self.data)):
            # Skip if we're still in a position
            if in_position and i <= current_trade_exit_idx:
                continue

            # Check for entry signal
            if not in_position and self.check_entry_signal(self.data, i):
                trade = self.simulate_trade(i, self.data)

                if trade:
                    # Calculate actual P&L in dollars
                    trade['pnl_dollars'] = balance * trade['pnl_pct']
                    balance += trade['pnl_dollars']
                    trade['balance_after'] = balance

                    self.trades.append(trade)

                    # Set position tracking
                    in_position = True
                    current_trade_exit_idx = trade['exit_idx']

                    # Debug output for first few trades
                    if len(self.trades) <= 5:
                        print(f"Trade {len(self.trades)}: {trade['exit_reason']} | "
                              f"P&L: ${trade['pnl_dollars']:.2f} | "
                              f"Balance: ${balance:.2f}")

            # Update equity curve
            self.equity_curve.append({
                'timestamp': self.data.index[i],
                'balance': balance,
                'in_position': in_position and i <= current_trade_exit_idx
            })

            # Reset position flag after trade exit
            if in_position and i > current_trade_exit_idx:
                in_position = False

        print(f"✅ Backtest complete! {len(self.trades)} trades executed")

        return self.calculate_performance_metrics()

    def calculate_performance_metrics(self) -> Dict:
        """Calculate comprehensive performance metrics"""
        if not self.trades:
            return {}

        trades_df = pd.DataFrame(self.trades)

        # Basic metrics
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl_dollars'] > 0])
        losing_trades = len(trades_df[trades_df['pnl_dollars'] < 0])

        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0

        total_pnl = trades_df['pnl_dollars'].sum()
        final_balance = self.initial_balance + total_pnl
        total_return = (final_balance / self.initial_balance - 1) * 100

        avg_win = trades_df[trades_df['pnl_dollars'] > 0]['pnl_dollars'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['pnl_dollars'] < 0]['pnl_dollars'].mean() if losing_trades > 0 else 0

        # Risk metrics
        returns = trades_df['pnl_pct'].values
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0

        # Drawdown calculation
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df['peak'] = equity_df['balance'].cummax()
        equity_df['drawdown'] = (equity_df['balance'] - equity_df['peak']) / equity_df['peak'] * 100
        max_drawdown = equity_df['drawdown'].min()

        # Trade duration analysis
        avg_duration = trades_df['duration_hours'].mean()

        # Consecutive wins/losses
        trades_df['win'] = trades_df['pnl_dollars'] > 0
        trades_df['streak'] = (trades_df['win'] != trades_df['win'].shift()).cumsum()
        win_streaks = trades_df[trades_df['win']].groupby('streak').count()['win']
        loss_streaks = trades_df[~trades_df['win']].groupby('streak').count()['win']

        max_consecutive_wins = win_streaks.max() if len(win_streaks) > 0 else 0
        max_consecutive_losses = loss_streaks.max() if len(loss_streaks) > 0 else 0

        profit_factor = abs(
            avg_win * winning_trades / (avg_loss * losing_trades)) if losing_trades > 0 and avg_loss != 0 else float(
            'inf')

        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_return': total_return,
            'total_pnl': total_pnl,
            'final_balance': final_balance,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'avg_duration_hours': avg_duration,
            'max_consecutive_wins': max_consecutive_wins,
            'max_consecutive_losses': max_consecutive_losses,
            'calmar_ratio': total_return / abs(max_drawdown) if max_drawdown != 0 else float('inf')
        }

    def print_results(self):
        """Print detailed backtest results"""
        metrics = self.calculate_performance_metrics()

        if not metrics:
            print("No trades to analyze")
            return

        print(f"\n{'=' * 60}")
        print(f"BACKTEST RESULTS - {self.symbol}")
        print(f"{'=' * 60}")

        print(f"\n💰 PERFORMANCE SUMMARY")
        print(f"Initial Balance:      ${self.initial_balance:,.2f}")
        print(f"Final Balance:        ${metrics['final_balance']:,.2f}")
        print(f"Total Return:         {metrics['total_return']:.2f}%")
        print(f"Total P&L:            ${metrics['total_pnl']:,.2f}")

        print(f"\n📊 TRADE STATISTICS")
        print(f"Total Trades:         {metrics['total_trades']}")
        print(f"Winning Trades:       {metrics['winning_trades']}")
        print(f"Losing Trades:        {metrics['losing_trades']}")
        print(f"Win Rate:             {metrics['win_rate']:.1f}%")
        print(f"Average Win:          ${metrics['avg_win']:,.2f}")
        print(f"Average Loss:         ${metrics['avg_loss']:,.2f}")
        print(f"Profit Factor:        {metrics['profit_factor']:.2f}")

        print(f"\n⚡ RISK METRICS")
        print(f"Sharpe Ratio:         {metrics['sharpe_ratio']:.2f}")
        print(f"Max Drawdown:         {metrics['max_drawdown']:.2f}%")
        print(f"Calmar Ratio:         {metrics['calmar_ratio']:.2f}")
        print(f"Max Consecutive Wins: {metrics['max_consecutive_wins']}")
        print(f"Max Consecutive Loss: {metrics['max_consecutive_losses']}")

        print(f"\n⏱️  TIMING")
        print(f"Avg Trade Duration:   {metrics['avg_duration_hours']:.1f} hours")

        if self.data is not None:
            print(
                f"Backtest Period:      {self.data.index[0].strftime('%Y-%m-%d')} to {self.data.index[-1].strftime('%Y-%m-%d')}")

    def plot_results(self, figsize=(15, 10)):
        """Create comprehensive visualization of backtest results"""
        if not self.trades or self.data is None:
            print("No data to plot")
            return

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f'Backtest Results - {self.symbol}', fontsize=16, fontweight='bold')

        # 1. Equity Curve
        equity_df = pd.DataFrame(self.equity_curve)
        axes[0, 0].plot(equity_df['timestamp'], equity_df['balance'], linewidth=2, color='blue')
        axes[0, 0].axhline(y=self.initial_balance, color='red', linestyle='--', alpha=0.7, label='Initial Balance')
        axes[0, 0].set_title('Equity Curve')
        axes[0, 0].set_ylabel('Balance ($)')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()

        # 2. Drawdown
        equity_df['peak'] = equity_df['balance'].cummax()
        equity_df['drawdown'] = (equity_df['balance'] - equity_df['peak']) / equity_df['peak'] * 100
        axes[0, 1].fill_between(equity_df['timestamp'], equity_df['drawdown'], 0,
                                color='red', alpha=0.3)
        axes[0, 1].plot(equity_df['timestamp'], equity_df['drawdown'], color='red', linewidth=1)
        axes[0, 1].set_title('Drawdown')
        axes[0, 1].set_ylabel('Drawdown (%)')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Trade P&L Distribution
        trades_df = pd.DataFrame(self.trades)
        axes[1, 0].hist(trades_df['pnl_dollars'], bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[1, 0].axvline(x=0, color='red', linestyle='--', alpha=0.7)
        axes[1, 0].set_title('P&L Distribution')
        axes[1, 0].set_xlabel('P&L ($)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Monthly Returns Heatmap
        trades_df['month'] = pd.to_datetime(trades_df['entry_time']).dt.to_period('M')
        monthly_returns = trades_df.groupby('month')['pnl_dollars'].sum()
        monthly_returns_pct = (monthly_returns / self.initial_balance * 100)

        if len(monthly_returns_pct) > 1:
            # Reshape for heatmap
            monthly_data = monthly_returns_pct.reset_index()
            monthly_data['year'] = monthly_data['month'].dt.year
            monthly_data['month_num'] = monthly_data['month'].dt.month

            pivot_data = monthly_data.pivot(index='year', columns='month_num', values='pnl_dollars')

            sns.heatmap(pivot_data, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                        ax=axes[1, 1], cbar_kws={'label': 'Return (%)'})
            axes[1, 1].set_title('Monthly Returns Heatmap')
            axes[1, 1].set_xlabel('Month')
            axes[1, 1].set_ylabel('Year')
        else:
            axes[1, 1].text(0.5, 0.5, 'Insufficient data\nfor monthly heatmap',
                            ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Monthly Returns Heatmap')

        plt.tight_layout()
        plt.show()

    def export_results(self, filename_prefix: str = "backtest"):
        """Export results to CSV and Excel"""
        if not self.trades:
            print("No trades to export")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Export trades
        trades_df = pd.DataFrame(self.trades)
        csv_file = f"{filename_prefix}_{self.symbol.replace('-', '_')}_{timestamp}.csv"
        trades_df.to_csv(csv_file, index=False)

        # Export equity curve
        equity_df = pd.DataFrame(self.equity_curve)
        equity_csv = f"{filename_prefix}_equity_{self.symbol.replace('-', '_')}_{timestamp}.csv"
        equity_df.to_csv(equity_csv, index=False)

        print(f"📁 Results exported:")
        print(f"  • Trades: {csv_file}")
        print(f"  • Equity: {equity_csv}")

    def optimize_parameters(self, param_ranges: Dict) -> Dict:
        """Simple parameter optimization"""
        print("🔧 Starting parameter optimization...")

        best_return = -float('inf')
        best_params = None
        results = []

        # Generate parameter combinations
        rsi_values = param_ranges.get('rsi_threshold', [25, 30, 35, 40])
        tp_values = param_ranges.get('tp_pct', [0.02, 0.03, 0.04, 0.05])
        sl_values = param_ranges.get('sl_pct', [0.01, 0.015, 0.02, 0.025])

        total_combinations = len(rsi_values) * len(tp_values) * len(sl_values)
        current_combo = 0

        for rsi in rsi_values:
            for tp in tp_values:
                for sl in sl_values:
                    current_combo += 1
                    print(f"Testing combination {current_combo}/{total_combinations}: "
                          f"RSI={rsi}, TP={tp:.1%}, SL={sl:.1%}")

                    # Create temporary backtester with new parameters
                    temp_backtester = TradingBacktester(
                        symbol=self.symbol,
                        initial_balance=self.initial_balance,
                        risk_per_trade=self.risk_per_trade,
                        rsi_threshold=rsi,
                        tp_pct=tp,
                        sl_pct=sl,
                        rsi_period=self.rsi_period,
                        volume_ma_period=self.volume_ma_period
                    )

                    # Run backtest
                    temp_backtester.data = self.data.copy()  # Use same data
                    metrics = temp_backtester.run_backtest(period="1mo", interval="1h")

                    if metrics and 'total_return' in metrics:
                        result = {
                            'rsi_threshold': rsi,
                            'tp_pct': tp,
                            'sl_pct': sl,
                            'total_return': metrics['total_return'],
                            'win_rate': metrics['win_rate'],
                            'total_trades': metrics['total_trades'],
                            'profit_factor': metrics['profit_factor'],
                            'max_drawdown': metrics['max_drawdown']
                        }
                        results.append(result)

                        if metrics['total_return'] > best_return:
                            best_return = metrics['total_return']
                            best_params = result.copy()

        # Display optimization results
        print(f"\n🏆 OPTIMIZATION RESULTS")
        print(f"{'=' * 50}")
        print(f"Best Parameters:")
        print(f"RSI Threshold: {best_params['rsi_threshold']}")
        print(f"Take Profit: {best_params['tp_pct']:.1%}")
        print(f"Stop Loss: {best_params['sl_pct']:.1%}")
        print(f"Total Return: {best_params['total_return']:.2f}%")
        print(f"Win Rate: {best_params['win_rate']:.1f}%")
        print(f"Total Trades: {best_params['total_trades']}")

        # Export optimization results
        results_df = pd.DataFrame(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        opt_file = f"optimization_results_{self.symbol.replace('-', '_')}_{timestamp}.csv"
        results_df.to_csv(opt_file, index=False)
        print(f"📁 Optimization results saved to: {opt_file}")

        return best_params


# Example usage and comprehensive testing
if __name__ == "__main__":
    # Initialize backtester
    backtester = TradingBacktester(
        symbol="BTC-USD",
        initial_balance=2500,
        risk_per_trade=0.02,
        rsi_threshold=35,
        tp_pct=0.05,
        sl_pct=0.01
    )

    # Run backtest
    print("Starting backtest...")
    metrics = backtester.run_backtest(period="1mo", interval="1h")

    # Print results
    backtester.print_results()

    # Plot results
    backtester.plot_results()

    # Export results
    backtester.export_results()

    # Optional: Run parameter optimization
    '''
    optimize_params = {
         'rsi_threshold': [25, 30, 35, 40],
         'tp_pct': [0.02, 0.03, 0.04, 0.05],
         'sl_pct': [0.01, 0.015, 0.02, 0.025]
    }
    best_params = backtester.optimize_parameters(optimize_params)
    '''