# Entry point for Render deployment
# This file simply imports and runs the main web service

from web_service import app

if __name__ == "__main__":
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)