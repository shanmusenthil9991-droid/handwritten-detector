import os
import sys
import time
import threading
import webbrowser
import uvicorn

def main():
    print("=" * 60)
    print("Starting TrOCR Handwritten Text Recognition Web App")
    print("=" * 60)

    # Ensure current directory is in sys.path
    app_dir = os.path.dirname(os.path.abspath(__file__))
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    url = "http://localhost:8000"

    # The TrOCR models (handwritten + printed) are loaded in a background
    # thread as soon as the FastAPI app starts up (see backend/main.py's
    # startup_event). Rather than opening the browser immediately -- which
    # is what caused the page to sit there half-loaded / throwing 503s --
    # we poll the app's internal state here and only open the browser once
    # the models have actually finished loading. That way the page is
    # instantly usable the moment it opens.
    def wait_for_model_then_open_browser():
        from backend import main as backend_main

        print("[STARTUP] Loading TrOCR handwritten model (single model, fast mode)...")
        print("[STARTUP] This can take a bit on first run while the ~330MB model")
        print("[STARTUP] weights are downloaded and cached to disk. Subsequent")
        print("[STARTUP] runs load from the local cache in a few seconds.")
        print("[STARTUP] Recognition never triggers extra downloads mid-request.")

        start = time.time()
        last_message_time = 0

        while True:
            engine = backend_main.ocr_engine
            if engine is not None and engine.loaded:
                elapsed = round(time.time() - start, 1)
                print(f"[STARTUP] Models ready in {elapsed}s. Opening browser at {url} ...")
                webbrowser.open(url)
                return
            if engine is not None and not backend_main.loading_in_progress and not engine.loaded:
                # Loading finished but failed
                print("[STARTUP] Model failed to load. Opening browser anyway; check terminal for errors.")
                webbrowser.open(url)
                return

            elapsed = time.time() - start
            if elapsed - last_message_time >= 5:
                print(f"[STARTUP] Still loading... ({int(elapsed)}s elapsed)")
                last_message_time = elapsed

            time.sleep(0.5)

    threading.Thread(target=wait_for_model_then_open_browser, daemon=True).start()

    # Run uvicorn server
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)

if __name__ == "__main__":
    main()
