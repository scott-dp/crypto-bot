import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import json
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, List, Optional


class EmailNotifier:
    def __init__(self, smtp_server: str, smtp_port: int, email: str, password: str, to_email: str):
        """
        Initialize email notifier

        Args:
            smtp_server: SMTP server (e.g., 'smtp.gmail.com')
            smtp_port: SMTP port (e.g., 587 for Gmail)
            email: Your email address
            password: Your email password or app password
            to_email: Email to send notifications to (can be same as email)
        """
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.email = email
        self.password = password
        self.to_email = to_email

    def send_email(self, subject: str, body: str, is_html: bool = False):
        """Send email notification"""
        try:
            msg = MIMEMultipart()
            msg['From'] = self.email
            msg['To'] = self.to_email
            msg['Subject'] = subject

            # Add body to email
            msg.attach(MIMEText(body, 'html' if is_html else 'plain'))

            # Create SMTP session
            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()  # Enable security
            server.login(self.email, self.password)

            # Send email
            text = msg.as_string()
            server.sendmail(self.email, self.to_email, text)
            server.quit()

            print(f"📧 Email sent: {subject}")

        except Exception as e:
            print(f"❌ Failed to send email: {e}")


class PaperTradingSystem:
    def __init__(self,
                 symbol: str = "BTC-USD",
                 initial_balance: float = 10000,
                 risk_per_trade: float = 0.02,
                 rsi_threshold: float = 35,
                 tp_pct: float = 0.05,
                 sl_pct: float = 0.01,
                 rsi_period: int = 14,
                 volume_ma_period: int = 20,
                 email_config: Dict = None):

        self.symbol = symbol
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.rsi_threshold = rsi_threshold
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.rsi_period = rsi_period
        self.volume_ma_period = volume_ma_period

        # Trading state
        self.position_open = False
        self.current_trade = None
        self.trades_history = []
        self.data_history = []

        # Files for persistence
        self.trades_file = f"paper_trades_{symbol.replace('-', '_')}.json"
        self.state_file = f"trading_state_{symbol.replace('-', '_')}.json"

        # Email notifications
        self.email_notifier = None
        if email_config:
            self.email_notifier = EmailNotifier(**email_config)
            print("📧 Email notifications enabled")

        # Load existing state if available
        self.load_state()

        print(f"Paper Trading System initialized for {symbol}")
        print(f"Initial Balance: ${initial_balance:,.2f}")
        print(f"Strategy: Oversold Bounce")
        print(f"RSI Threshold: {rsi_threshold}")
        print(f"Take Profit: {tp_pct * 100:.1f}%")
        print(f"Stop Loss: {sl_pct * 100:.1f}%")

    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def get_current_data(self) -> pd.DataFrame:
        """Fetch current market data"""
        try:
            # Get last 100 periods to have enough data for indicators
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(period="100d", interval="1h")

            if data.empty:
                raise Exception("No data received")

            # Calculate indicators
            data['RSI'] = self.calculate_rsi(data['Close'], self.rsi_period)
            data['Volume_MA'] = data['Volume'].rolling(window=self.volume_ma_period).mean()

            return data

        except Exception as e:
            print(f"Error fetching data: {e}")
            return None

    def check_entry_signal(self, data: pd.DataFrame) -> bool:
        """Check if entry conditions are met"""
        if len(data) < max(self.rsi_period, self.volume_ma_period, 20):
            return False

        current_idx = -1
        current_rsi = data['RSI'].iloc[current_idx]
        current_close = data['Close'].iloc[current_idx]
        current_volume = data['Volume'].iloc[current_idx]
        current_volume_ma = data['Volume_MA'].iloc[current_idx]

        if pd.isna(current_rsi) or pd.isna(current_volume_ma):
            return False

        # Oversold bounce strategy only
        prev_lows = data['Low'].iloc[-11:-1]
        recent_support = prev_lows.min()
        condition = (current_rsi < self.rsi_threshold and
                     current_close > recent_support * 1.005 and
                     current_volume > current_volume_ma)

        return condition

    def send_buy_email(self, trade_data: dict):
        """Send email notification for buy signal"""
        if not self.email_notifier:
            return

        subject = f"🟢 BUY SIGNAL - {self.symbol}"

        body = f"""
<html>
<body>
    <h2>🚀 POSITION OPENED - {self.symbol}</h2>

    <table border="1" style="border-collapse: collapse;">
        <tr><td><strong>Time</strong></td><td>{trade_data['entry_time']}</td></tr>
        <tr><td><strong>Entry Price</strong></td><td>${trade_data['entry_price']:.2f}</td></tr>
        <tr><td><strong>Stop Loss</strong></td><td>${trade_data['stop_loss']:.2f}</td></tr>
        <tr><td><strong>Take Profit</strong></td><td>${trade_data['take_profit']:.2f}</td></tr>
        <tr><td><strong>Position Size</strong></td><td>{trade_data['position_size']:.6f}</td></tr>
        <tr><td><strong>Risk Amount</strong></td><td>${trade_data['risk_amount']:.2f}</td></tr>
        <tr><td><strong>RSI</strong></td><td>{trade_data['rsi_at_entry']:.1f}</td></tr>
        <tr><td><strong>Current Balance</strong></td><td>${self.current_balance:,.2f}</td></tr>
    </table>

    <p><strong>Strategy:</strong> Oversold Bounce (RSI < {self.rsi_threshold})</p>
    <p><strong>Expected R:R:</strong> 1:{self.tp_pct / self.sl_pct:.1f}</p>
</body>
</html>
        """

        self.email_notifier.send_email(subject, body, is_html=True)

    def send_sell_email(self, trade_record: dict):
        """Send email notification for sell signal"""
        if not self.email_notifier:
            return

        pnl = trade_record['pnl']
        is_profit = pnl > 0

        emoji = "🟢" if is_profit else "🔴"
        status = "PROFIT" if is_profit else "LOSS"

        subject = f"{emoji} SELL - {status} ${pnl:.2f} - {self.symbol}"

        total_return = (self.current_balance / self.initial_balance - 1) * 100

        body = f"""
<html>
<body>
    <h2>📊 POSITION CLOSED - {self.symbol}</h2>

    <h3 style="color: {'green' if is_profit else 'red'};">{emoji} {status}: ${pnl:.2f}</h3>

    <table border="1" style="border-collapse: collapse;">
        <tr><td><strong>Entry Time</strong></td><td>{trade_record['entry_time']}</td></tr>
        <tr><td><strong>Exit Time</strong></td><td>{trade_record['exit_time']}</td></tr>
        <tr><td><strong>Entry Price</strong></td><td>${trade_record['entry_price']:.2f}</td></tr>
        <tr><td><strong>Exit Price</strong></td><td>${trade_record['exit_price']:.2f}</td></tr>
        <tr><td><strong>Exit Reason</strong></td><td>{trade_record['exit_reason'].replace('_', ' ').title()}</td></tr>
        <tr><td><strong>Position Size</strong></td><td>{trade_record['position_size']:.6f}</td></tr>
        <tr><td><strong>P&L</strong></td><td style="color: {'green' if is_profit else 'red'};">${pnl:.2f}</td></tr>
        <tr><td><strong>P&L %</strong></td><td style="color: {'green' if is_profit else 'red'};">{trade_record['pnl_pct']:.2f}%</td></tr>
        <tr><td><strong>RSI Entry</strong></td><td>{trade_record['rsi_at_entry']:.1f}</td></tr>
        <tr><td><strong>RSI Exit</strong></td><td>{trade_record['rsi_at_exit']:.1f}</td></tr>
    </table>

    <h3>Account Summary</h3>
    <table border="1" style="border-collapse: collapse;">
        <tr><td><strong>New Balance</strong></td><td>${self.current_balance:,.2f}</td></tr>
        <tr><td><strong>Total Return</strong></td><td style="color: {'green' if total_return > 0 else 'red'};">{total_return:.2f}%</td></tr>
        <tr><td><strong>Total Trades</strong></td><td>{len(self.trades_history)}</td></tr>
    </table>

    <p><em>Keep up the good work! 📈</em></p>
</body>
</html>
        """

        self.email_notifier.send_email(subject, body, is_html=True)

    def open_position(self, data: pd.DataFrame):
        """Open a new position"""
        current_price = data['Close'].iloc[-1]

        # Calculate position size based on risk
        risk_amount = self.current_balance * self.risk_per_trade
        stop_loss = current_price * (1 - self.sl_pct)
        take_profit = current_price * (1 + self.tp_pct)

        # Position size based on stop loss distance
        position_size = risk_amount / (current_price - stop_loss)

        self.current_trade = {
            'entry_time': datetime.now().isoformat(),
            'entry_price': current_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'position_size': position_size,
            'risk_amount': risk_amount,
            'rsi_at_entry': data['RSI'].iloc[-1]
        }

        self.position_open = True

        print(f"\n🚀 POSITION OPENED")
        print(f"Time: {self.current_trade['entry_time']}")
        print(f"Entry Price: ${current_price:.2f}")
        print(f"Stop Loss: ${stop_loss:.2f}")
        print(f"Take Profit: ${take_profit:.2f}")
        print(f"Position Size: ${position_size:.6f}")
        print(f"Risk Amount: ${risk_amount:.2f}")
        print(f"RSI: {data['RSI'].iloc[-1]:.1f}")

        # Send buy email notification
        self.send_buy_email(self.current_trade)

        self.save_state()

    def check_exit_conditions(self, data: pd.DataFrame) -> Optional[str]:
        """Check if position should be closed"""
        if not self.position_open or not self.current_trade:
            return None

        current_high = data['High'].iloc[-1]
        current_low = data['Low'].iloc[-1]
        current_price = data['Close'].iloc[-1]

        # Check stop loss
        if current_low <= self.current_trade['stop_loss']:
            return "stop_loss"

        # Check take profit
        if current_high >= self.current_trade['take_profit']:
            return "take_profit"

        return None

    def close_position(self, exit_reason: str, exit_price: float, data: pd.DataFrame):
        """Close current position"""
        if not self.current_trade:
            return

        # Calculate P&L
        if exit_reason == "stop_loss":
            pnl = -self.current_trade['risk_amount']
            exit_price = self.current_trade['stop_loss']
        elif exit_reason == "take_profit":
            pnl = self.current_trade['risk_amount'] * (self.tp_pct / self.sl_pct)
            exit_price = self.current_trade['take_profit']
        else:
            # Manual close at current price
            price_change = (exit_price - self.current_trade['entry_price']) / self.current_trade['entry_price']
            pnl = self.current_trade['position_size'] * self.current_trade['entry_price'] * price_change

        # Update balance
        self.current_balance += pnl

        # Record trade
        trade_record = {
            'entry_time': self.current_trade['entry_time'],
            'exit_time': datetime.now().isoformat(),
            'entry_price': self.current_trade['entry_price'],
            'exit_price': exit_price,
            'position_size': self.current_trade['position_size'],
            'pnl': pnl,
            'pnl_pct': (pnl / self.current_balance) * 100,
            'exit_reason': exit_reason,
            'rsi_at_entry': self.current_trade['rsi_at_entry'],
            'rsi_at_exit': data['RSI'].iloc[-1],
            'balance_after': self.current_balance
        }

        self.trades_history.append(trade_record)

        # Save to detailed log file
        self.save_trade_log(trade_record)

        print(f"\n📊 POSITION CLOSED")
        print(f"Exit Reason: {exit_reason}")
        print(f"Exit Price: ${exit_price:.2f}")
        print(f"P&L: ${pnl:.2f} ({pnl / self.current_balance * 100:.2f}%)")
        print(f"New Balance: ${self.current_balance:.2f}")
        print(f"Total Return: {(self.current_balance / self.initial_balance - 1) * 100:.2f}%")

        # Send sell email notification
        self.send_sell_email(trade_record)

        # Reset position
        self.position_open = False
        self.current_trade = None

        self.save_state()
        self.save_trades()

    def run_trading_cycle(self):
        """Run one trading cycle"""
        data = self.get_current_data()
        if data is None:
            print("Failed to get market data")
            return

        current_price = data['Close'].iloc[-1]
        current_rsi = data['RSI'].iloc[-1]

        print(f"\n📈 Market Update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Price: ${current_price:.2f} | RSI: {current_rsi:.1f} | Balance: ${self.current_balance:.2f}")

        if self.position_open:
            # Check exit conditions
            exit_reason = self.check_exit_conditions(data)
            if exit_reason:
                exit_price = self.current_trade['stop_loss'] if exit_reason == "stop_loss" else self.current_trade[
                    'take_profit']
                self.close_position(exit_reason, exit_price, data)
            else:
                # Show current position status
                unrealized_pnl = self.current_trade['position_size'] * (
                        current_price - self.current_trade['entry_price'])
                print(f"Position open | Unrealized P&L: ${unrealized_pnl:.2f}")
        else:
            # Check entry conditions
            if self.check_entry_signal(data):
                self.open_position(data)
            else:
                print("No entry signal")

    def save_state(self):
        """Save current trading state"""
        state = {
            'current_balance': self.current_balance,
            'position_open': self.position_open,
            'current_trade': self.current_trade,
            'last_updated': datetime.now().isoformat()
        }

        with open(self.state_file, 'w') as f:
            json.dump(state, f, indent=2)

    def load_state(self):
        """Load saved trading state"""
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, 'r') as f:
                    state = json.load(f)

                self.current_balance = state.get('current_balance', self.initial_balance)
                self.position_open = state.get('position_open', False)
                self.current_trade = state.get('current_trade')


                print(f"Loaded previous state - Balance: ${self.current_balance:.2f}")
        except Exception as e:
            print(f"Could not load previous state: {e}")

    def save_trades(self):
        """Save trades history to both JSON and CSV"""
        # Save to JSON (existing functionality)
        with open(self.trades_file, 'w') as f:
            json.dump(self.trades_history, f, indent=2)

        # Save to CSV for easy viewing
        if self.trades_history:
            trades_df = pd.DataFrame(self.trades_history)
            csv_file = self.trades_file.replace('.json', '.csv')
            trades_df.to_csv(csv_file, index=False)
            print(f"💾 Trades saved to {csv_file}")

    def save_trade_log(self, trade_record):
        """Append each trade to a detailed log file"""
        log_file = f"trade_log_{self.symbol.replace('-', '_')}.txt"

        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"\n{'=' * 60}\n")
            f.write(f"TRADE #{len(self.trades_history)}\n")
            f.write(f"{'=' * 60}\n")
            f.write(f"Entry Time: {trade_record['entry_time']}\n")
            f.write(f"Exit Time: {trade_record['exit_time']}\n")
            f.write(f"Entry Price: ${trade_record['entry_price']:.2f}\n")
            f.write(f"Exit Price: ${trade_record['exit_price']:.2f}\n")
            f.write(f"Position Size: {trade_record['position_size']:.6f}\n")
            f.write(f"P&L: ${trade_record['pnl']:.2f}\n")
            f.write(f"P&L %: {trade_record['pnl_pct']:.2f}%\n")
            f.write(f"Exit Reason: {trade_record['exit_reason']}\n")
            f.write(f"RSI at Entry: {trade_record['rsi_at_entry']:.1f}\n")
            f.write(f"RSI at Exit: {trade_record['rsi_at_exit']:.1f}\n")
            f.write(f"Balance After: ${trade_record['balance_after']:.2f}\n")
            f.write(f"Total Return: {(trade_record['balance_after'] / self.initial_balance - 1) * 100:.2f}%\n")

        print(f"📝 Trade logged to {log_file}")

    def export_trades_excel(self):
        """Export trades to Excel with formatting"""
        if not self.trades_history:
            print("No trades to export")
            return

        try:
            trades_df = pd.DataFrame(self.trades_history)

            # Create filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            excel_file = f"paper_trades_{self.symbol.replace('-', '_')}_{timestamp}.xlsx"

            # Convert timestamps to readable format
            trades_df['entry_time'] = pd.to_datetime(trades_df['entry_time']).dt.strftime('%Y-%m-%d %H:%M:%S')
            trades_df['exit_time'] = pd.to_datetime(trades_df['exit_time']).dt.strftime('%Y-%m-%d %H:%M:%S')

            # Add summary statistics
            stats = self.get_performance_stats()

            with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
                # Write trades
                trades_df.to_excel(writer, sheet_name='Trades', index=False)

                # Write summary
                summary_data = {
                    'Metric': ['Initial Balance', 'Current Balance', 'Total Return %', 'Total P&L',
                               'Total Trades', 'Winning Trades', 'Losing Trades', 'Win Rate %',
                               'Average Win', 'Average Loss', 'Profit Factor'],
                    'Value': [f"${stats.get('current_balance', 0):,.2f}".replace(str(stats.get('current_balance', 0)),
                                                                                 str(self.initial_balance)) if 'Initial Balance' in 'Initial Balance' else f"${stats.get('current_balance', 0):,.2f}",
                              f"${stats.get('current_balance', 0):,.2f}",
                              f"{stats.get('total_return', 0):.2f}%",
                              f"${stats.get('total_pnl', 0):,.2f}",
                              stats.get('total_trades', 0),
                              stats.get('winning_trades', 0),
                              stats.get('losing_trades', 0),
                              f"{stats.get('win_rate', 0):.1f}%",
                              f"${stats.get('avg_win', 0):,.2f}",
                              f"${stats.get('avg_loss', 0):,.2f}",
                              f"{stats.get('profit_factor', 0):.2f}"]
                }
                summary_data['Value'][0] = f"${self.initial_balance:,.2f}"  # Fix initial balance

                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='Summary', index=False)

            print(f"📊 Trades exported to {excel_file}")

        except Exception as e:
            print(f"Error exporting to Excel: {e}")
            print("Make sure you have openpyxl installed: pip install openpyxl")

    def get_performance_stats(self) -> Dict:
        """Calculate performance statistics"""
        if not self.trades_history:
            return {}

        trades_df = pd.DataFrame(self.trades_history)

        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        losing_trades = len(trades_df[trades_df['pnl'] < 0])

        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0

        total_pnl = trades_df['pnl'].sum()
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0

        total_return = (self.current_balance / self.initial_balance - 1) * 100

        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'total_return': total_return,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'current_balance': self.current_balance,
            'profit_factor': abs(avg_win * winning_trades / (
                    avg_loss * losing_trades)) if losing_trades > 0 and avg_loss != 0 else float('inf')
        }

    def load_trades(self):
        """Load trades history"""
        try:
            if os.path.exists(self.trades_file):
                with open(self.trades_file, 'r') as f:
                    self.trades_history = json.load(f)
                print(f"Loaded {len(self.trades_history)} previous trades")
        except Exception as e:
            print(f"Could not load trades history: {e}")

    def print_performance_report(self):
        """Print detailed performance report"""
        stats = self.get_performance_stats()

        if not stats:
            print("No trades completed yet.")
            return

        print(f"\n{'=' * 50}")
        print(f"PAPER TRADING PERFORMANCE REPORT")
        print(f"{'=' * 50}")
        print(f"Initial Balance: ${self.initial_balance:,.2f}")
        print(f"Current Balance: ${stats['current_balance']:,.2f}")
        print(f"Total Return: {stats['total_return']:.2f}%")
        print(f"Total P&L: ${stats['total_pnl']:,.2f}")
        print(f"\nTrade Statistics:")
        print(f"Total Trades: {stats['total_trades']}")
        print(f"Winning Trades: {stats['winning_trades']}")
        print(f"Losing Trades: {stats['losing_trades']}")
        print(f"Win Rate: {stats['win_rate']:.1f}%")
        print(f"Average Win: ${stats['avg_win']:,.2f}")
        print(f"Average Loss: ${stats['avg_loss']:,.2f}")
        print(f"Profit Factor: {stats['profit_factor']:.2f}")

        # Offer to export
        print(f"\n📁 Files created:")
        print(f"  • JSON: {self.trades_file}")
        print(f"  • CSV: {self.trades_file.replace('.json', '.csv')}")
        print(f"  • Log: trade_log_{self.symbol.replace('-', '_')}.txt")
        print(f"\n💡 Run trader.export_trades_excel() for Excel export")

    def wait_for_new_candle(self, interval_minutes: int = 60):
        """Wait until the next candle forms"""
        now = datetime.now()

        # Calculate minutes until next candle
        minutes_into_hour = now.minute
        minutes_until_next = interval_minutes - (minutes_into_hour % interval_minutes)

        if minutes_until_next < 2:  # If less than 2 minutes, wait for the one after
            minutes_until_next += interval_minutes

        next_check = now + timedelta(minutes=minutes_until_next)

        print(f"⏰ Next check at: {next_check.strftime('%H:%M:%S')} ({minutes_until_next} minutes)")

        # Sleep until next candle
        time.sleep(minutes_until_next * 60)

    def run_continuous(self, check_interval_minutes: int = 60):
        """Run paper trading continuously, checking on new candles"""
        print(f"\n🚀 Starting continuous paper trading...")
        print(f"Checking every {check_interval_minutes} minutes (new candle)")
        print("Press Ctrl+C to stop")

        try:
            while True:
                self.run_trading_cycle()

                # Wait for next candle instead of fixed interval
                self.wait_for_new_candle(check_interval_minutes)

        except KeyboardInterrupt:
            print(f"\n\n⏹️  Paper trading stopped by user")
            self.print_performance_report()

    def run_continuous_simple(self, check_interval_seconds: int = 3600):
        """Simple continuous run - check every X seconds"""
        print(f"\n🚀 Starting simple continuous paper trading...")
        print(f"Checking every {check_interval_seconds / 60:.0f} minutes")
        print("Press Ctrl+C to stop")

        try:
            while True:
                self.run_trading_cycle()
                print(f"💤 Sleeping for {check_interval_seconds / 60:.0f} minutes...")
                time.sleep(check_interval_seconds)
        except KeyboardInterrupt:
            print(f"\n\n⏹️  Paper trading stopped by user")
            self.print_performance_report()


# Example usage
if __name__ == "__main__":
    # Email configuration - UPDATE THESE WITH YOUR DETAILS
    email_config = {
        'smtp_server': 'smtp.gmail.com',  # Gmail SMTP
        'smtp_port': 587,  # Gmail port
        'email': 'krisefikser4@gmail.com',  # Your email address
        'password': '',  #TODO fill in: Your email app password (NOT regular password)
        'to_email': 'scott.duplessis123@gmail.com'  # Email to receive notifications (can be same)
    }

    # Set to None to disable email notifications
    # email_config = None

    # Initialize paper trading system with your best parameters
    trader = PaperTradingSystem(
        symbol="BTC-USD",
        initial_balance=10000,
        risk_per_trade=0.02,
        rsi_threshold=35,  # Use your optimal threshold
        tp_pct=0.05,  # Use your optimal take profit
        sl_pct=0.01,  # Use your optimal stop loss
        email_config=email_config  # Add email configuration
    )

    # Load existing trades
    trader.load_trades()

    # Run single cycle for testing
    trader.run_trading_cycle()

    # Choose your preferred running mode:

    # Option 1: Smart timing - waits for new hourly candles
    trader.run_continuous(check_interval_minutes=60)

    # Option 2: Simple timing - checks every hour regardless of candle timing
    # trader.run_continuous_simple(check_interval_seconds=3600)  # 1 hour = 3600 seconds

    # Option 3: More frequent checks (every 15 minutes)
    # trader.run_continuous_simple(check_interval_seconds=900)   # 15 minutes = 900 seconds

    # Print performance report
    trader.print_performance_report()