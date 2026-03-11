import asyncio
from decimal import Decimal
from x10.perpetual.accounts import StarkPerpetualAccount
from x10.perpetual.configuration import MAINNET_CONFIG
from x10.perpetual.orders import OrderSide
from x10.perpetual.trading_client import PerpetualTradingClient

api_key = "" #Set your api key
public_key = "" #Set public key
private_key = "" #Set private key
vault = 0 #Set vault

async def main():
    stark_account = StarkPerpetualAccount(
        vault=vault,
        private_key=private_key,
        public_key=public_key,
        api_key=api_key,
    )

    trading_client = PerpetualTradingClient(MAINNET_CONFIG, stark_account)

    placed_order = await trading_client.place_order(
        market_name="BTC-USD",
        amount_of_synthetic=Decimal("0"),
        price=Decimal("63000.1"),
        side=OrderSide.SELL,
    )

    await trading_client.orders.cancel_order(order_id=placed_order.id)
    print(placed_order)

# Run the async main
asyncio.run(main())
