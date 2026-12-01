import asyncio
import os

import websockets
from websockets.exceptions import ConnectionClosed


async def main() -> None:
    call_id = os.environ["CALL_ID"]
    uri = f"ws://127.0.0.1:8080/ws/live/{call_id}"

    print("Connecting:", uri)

    try:
        async with websockets.connect(
            uri,
            max_size=None,
        ) as websocket:
            print("FastAPI WebSocket connected successfully")

            try:
                message = await asyncio.wait_for(
                    websocket.recv(),
                    timeout=15,
                )
                print("Received:", message)

            except asyncio.TimeoutError:
                print(
                    "Socket stayed open, but no Gemini startup "
                    "message was received."
                )

    except ConnectionClosed as exc:
        print(
            "Socket closed:",
            exc.code,
            exc.reason,
        )


if __name__ == "__main__":
    asyncio.run(main())
