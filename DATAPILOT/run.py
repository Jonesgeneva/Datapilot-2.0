"""Start DataPilot 2.0:  python run.py   (then open http://127.0.0.1:8000)"""
import threading
import webbrowser

import uvicorn

if __name__ == "__main__":
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run("server.main:app", host="127.0.0.1", port=8000, reload=False)
