import requests
import os
import time
# --- Configuration ---
api_url = "http://127.0.0.1:8000/chat" # Adjust host/port if needed
image_path = "./image.jpg" # <-- IMPORTANT: Set correct path
session_id = "4567"
query_text = "What is in the left of this image?" # <-- IMPORTANT: Set your query text
# ---

# 1. Prepare the non-file form data
payload = {
    'session_id': session_id,
    'query': query_text
}

# 2. Prepare the file data
#    The key 'image' MUST match the parameter name in your FastAPI endpoint.
try:
    with open(image_path, 'rb') as image_file: # Open in binary read mode!
        files_to_upload = {
            'image': (os.path.basename(image_path), image_file, 'image/jpg') # (filename, file_object, content_type)
            # You can often omit the content_type and requests might guess,
            # but it's safer to provide it if you know it.
            # Simpler version: 'image': image_file
        }

        print(f"Sending request to {api_url}...")
        print(f"  Payload: {payload}")
        print(f"  File: {image_path}")

        # 3. Send the POST request
        #    requests automatically handles the multipart/form-data encoding
        response = requests.post(api_url, data=payload, files=files_to_upload, timeout=30)

        # 4. Check the response
        response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
        print("\n--- Response ---")
        print(f"Status Code: {response.status_code}")
        print("JSON Body:")
        print(response.json())

except FileNotFoundError:
    print(f"ERROR: Image file not found at '{image_path}'")
except requests.exceptions.RequestException as e:
    print(f"ERROR: Request failed: {e}")
except Exception as e:
    print(f"ERROR: An unexpected error occurred: {e}")