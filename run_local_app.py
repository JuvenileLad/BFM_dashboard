import webview
import threading
import time
import sys
import os

# Add current directory to path
base_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_path)
os.chdir(base_path)

from dashboard import app

def start_server():
    # Run the Dash app
    # debug=False is crucial for running in a thread/standalone
    app.run(port=8050, debug=False, use_reloader=False)

if __name__ == '__main__':
    # Start the Dash server in a separate thread
    t = threading.Thread(target=start_server)
    t.daemon = True
    t.start()
    
    # Wait a moment for the server to spin up
    time.sleep(1)
    
    # Create a native window pointing to the Dash app
    webview.create_window(
        'Financial Intelligence Dashboard', 
        'http://127.0.0.1:8050',
        min_size=(1280, 800),
        maximized=True
    )
    
    # Start the native GUI loop
    webview.start()
