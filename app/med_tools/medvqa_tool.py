import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Any, Type
import asyncio
# from ..api import infer
import json

from inference import infer

label2ans_json = '../slakelabel2ans.json'
label2ans = json.load(open(label2ans_json))

class ImageQueryInput(BaseModel):
    """Input schema for MedVQA tool."""
    image_path:str = Field(description="Path to the image file")
    question:str = Field(description="Question to ask about the image")


class MedVQATool(BaseTool):
    """ 
        Tool for querying medical images using MedVQA model.
        This tool uses the MedVQA model to answer questions about medical images.
        It requires the image path and the question as input.
    """

    name: str = "medvqa_tool"
    description:str = (
        "Use this tool ONLY when you need to answer a specific question about the content of a medical image."
        "Input Must be the user's query(question) and the exact file path of the image (image_path)."
        "Returns a textual answer based on the image and question."
    )

    args_schema: Type[BaseModel] = ImageQueryInput

    def _run(self, image_path:str, question:str)-> str:
        """
        Run the MedVQA model on the provided image and question.
        Args:
            image_path (str): Path to the image file.
            question (str): Question to ask about the image.
        Returns:
            str: Answer to the question based on the image.
        """
        if not isinstance(image_path, str):
            err_msg = f"Error! Invalid image_path: {image_path}"
            print(err_msg)
            return err_msg
        
        if not os.path.exists(image_path):
            err_msg = f"Error! Image file not found at: {image_path}"
            print(err_msg)
            return err_msg
        
        try:
        # Call your inference function
            predicted_label_index = infer(image_path=image_path, question=question) # Pass named arguments

            # Convert label index to string for dictionary lookup
            predicted_label_str = str(predicted_label_index)

            # Look up the answer in the loaded mapping
            answer = label2ans.get(predicted_label_str, f"Answer not found for label index: {predicted_label_str}")

            print(f"  Predicted Label Index: {predicted_label_index}")
            print(f"  Tool Result (Answer): {answer}")
            print(f"--- Finished MedVQATool ---\n")
            # Return *only* the answer string, Gemini will formulate the final response
            return answer

        except Exception as e:
            print(f"Error during MedVQATool execution: {e}")
            # Provide a meaningful error message back to the LLM
            return f"Error analyzing image: {e}"
        
    async def _arun(self, image_path:str, question:str) -> str:
        """
        Asynchronous run method for the MedVQA model.
        Args:
            image_path (str): Path to the image file.
            question (str): Question to ask about the image.
        Returns:
            str: Answer to the question based on the image.
        """
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, self._run, image_path, question
        )
        return result
    

if __name__ == "__main__":
    # Example usage
    tool = MedVQATool()
    image_path = "../../image.jpg"
    question = "What is in the left of this image?"
    result = tool._run(image_path=image_path, question=question)
    print(result)