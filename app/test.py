from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
import io
import base64
import uvicorn
app = FastAPI()

def segment_image(input_image: Image.Image) -> Image.Image:
    return ImageOps.invert(input_image)

@app.post("/segment_base64")
async def segment_image_base64(file: UploadFile = File(...)):
    input_image = Image.open(file.file)
    segmented_image = segment_image(input_image)

    buffer = io.BytesIO()
    segmented_image.save(buffer, format="PNG")
    encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return JSONResponse(content={"image_base64": encoded_image})

# --- Run the Server ---
if __name__ == "__main__":
    print("Starting FastAPI server...")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
