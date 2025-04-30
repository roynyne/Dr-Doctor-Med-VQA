import os
import torchxrayvision as xrv

import torch, skimage, torchvision
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Any, Type
from matplotlib import pyplot as plt
from app.app_config import TEMP_DIR
import numpy as np

class SegmentationQueryInput(BaseModel):
    """Input schema for Segmentation tool."""
    image_path: str = Field(description="Path to the image file")
    question: str = Field(description="Question to ask about the image")


class SegmentationTool(BaseTool):
    """ 
        Tool for querying medical images using segmentation model.
        This tool uses the segmentation model to segment the region in the question.
        It requires the image path and the question as input.
    """

    name: str = "segmentation_tool"
    description: str = (
        "Use this tool ONLY when you need to segment the image based on a specific question about the content of a medical image."
        "Input Must be the user's query(question) and the exact file path of the image (image_path)."
        "Returns a textual answer based on the image and question."
    )

    args_schema: Type[BaseModel] = SegmentationQueryInput

    def load_model(self):
        """
        Load the segmentation model.
        This method should be implemented to load the actual segmentation model.
        """
        # Load your segmentation model here
        model = xrv.baseline_models.chestx_det.PSPNet()
        return model
    
    def pred(self, img_path:str, label:str)-> Any:
        img = skimage.io.imread(img_path)
        img = xrv.datasets.normalize(img, 255) # convert 8-bit image to [-1024, 1024] range
        img = img.mean(2)[None, ...] # Make single color channel

        transform = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(),xrv.datasets.XRayResizer(512)])

        img = transform(img)
        img = torch.from_numpy(img)
        model = self.load_model()
        with torch.no_grad():
            pred = model(img)
            
        # ids = model.targets.index(label)
        ids = None 
        organs = None    
        for i, organ in enumerate(model.targets):
            if organ.lower() in label:
                ids = i
                organs = organ
                print(f"Organ ID for '{label}': {ids}")
                break
        

        # threshold = 0.8  
        # # Convert to NumPy array first
        # heatmap = pred[0, ids].detach().cpu().numpy()

        # # Zero out low-activation regions
        # threshold = 0.8
        # heatmap[heatmap < threshold] = 0

        # # Display the base image
        # plt.imshow(img[0].detach().cpu().numpy(), cmap='gray')

        # # Overlay the thresholded heatmap
        # plt.imshow(heatmap, cmap='jet', alpha=0.2)

        # plt.axis('off')
        # plt.show()
        if ids is None:
            raise ValueError(f"Label '{label}' not found in model targets.")

        # Create heatmap
        heatmap = pred[0, ids].detach().cpu().numpy()
        heatmap[heatmap < 0.8] = 0  # Apply threshold

        # Plot but don't show
        fig, ax = plt.subplots()
        ax.imshow(img[0].detach().cpu().numpy(), cmap='gray')
        ax.imshow(heatmap, cmap='jet', alpha=0.2)
        ax.axis('off')

        # Save to a static folder
        # static_dir = "static"
        # os.makedirs(TEMP_DIR, exist_ok=True)

        # Unique filename
        filename = f"segmented_result_{organs}.png"
        save_path =  os.path.join(TEMP_DIR, filename)

        fig.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig)  # Close to free memory

        # Return the URL (you must serve /static in FastAPI)
        url = f"/temp/{filename}"
        return url

    def _run(self, image_path:str, question:str):
        url = self.pred(image_path, question)
        return f"Segmentation completed for {question} on image. Show it as it is. \"location\":{url}."
    
    async def _arun(self, image_path:str, question:str) -> str:
        return self._run(image_path, question)
    

if __name__ == "__main__":
    # Example usage
    tool = SegmentationTool()
    image_path = "../../image.jpg"
    question = "locate right lung"
    result = tool._run(image_path=image_path, question=question)
    print(result)