"""
Startup script for Render deployment
This ensures the app starts correctly on Render's infrastructure
"""

import os
import sys
from web_service import app

if __name__ == "__main__":
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting pneumonia detection service on port {port}")
    
    # Run the Flask app directly if gunicorn is not available
    try:
        import gunicorn.app.base
        from gunicorn.app.base import Application
        
        # If we want to run with gunicorn programmatically
        class StandaloneApplication(gunicorn.app.base.BaseApplication):
            def __init__(self, app, options=None):
                self.options = options or {}
                self.application = app
                super().__init__()

            def load_config(self):
                config = {key: value for key, value in self.options.items()
                          if key in self.cfg.settings and value is not None}
                for key, value in config.items():
                    self.cfg.set(key.lower(), value)

            def load(self):
                return self.application

        options = {
            'bind': f'0.0.0.0:{port}',
            'workers': 1,
            'worker_class': 'sync',
            'timeout': 120,
            'max_requests': 100,
            'max_requests_jitter': 10
        }
        StandaloneApplication(app, options).run()
        
    except ImportError:
        # Fallback to running Flask directly
        print("Gunicorn not found, running Flask development server")
        app.run(host='0.0.0.0', port=port, debug=False)