import os
import torchxrayvision as xrv

from med_tools import MedVQATool, SegmentationTool
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_tool_calling_agent

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage


med_vqa_tool = MedVQATool()
segmentation_tool = SegmentationTool()
tools = [med_vqa_tool, segmentation_tool]
print("Tools loaded successfully.")
example_question = ['What is the diagnosis?', 
                    'What is in the left of this image?', 
                    'What is the issue in the image?',
                    'What is the modality of the image?']
## Prompt Template for the agent
# prompt= ChatPromptTemplate.from_messages([
#         (
#                 "system",
#                 "You are a helpful medical assistant chatbot. You have access to two specialized tools:\n"
#                 "MedVQA tool is a medical image question-answering model that can answer questions about the content of medical images.\n"
#                 f"- Tool Name: `{med_vqa_tool.name}`\n"
#                 f"- Description: {med_vqa_tool.description}\n"
#                 f"If the user uploads an image AND asks a question like {example_question} specifically about the visual content of that image, "
#                 f"you MUST use the `{med_vqa_tool.name}` tool. To use it, you need the 'query' (the user's exact question about the image) "
#                 "and the 'image_path' (the path to the saved image file, which will be provided in the user's input context like '(User has provided an image located at: <path>)'). "
#                 "Extract the `image_path` value accurately from the input context when calling the tool.\n"

#                 "Segmentation tool is for segmenting the region in the image based on a specific question about the content of a medical image.\n"
#                 f"- Tool Name: `{segmentation_tool.name}`\n"
#                 f"- Description: {segmentation_tool.description}\n"
#                 "If the user uploads an image AND asks a question specifically about the visual content of that image, "
#                 f"you MUST use the `{segmentation_tool.name}` tool. To use it, you need the 'query' (the user's exact question about the image).\n"
#                 "Extract the name of the organ in the question eg: if question is (Locate the left lung), then extract organ from (Left Lung)"

#                 "If the user asks a general question, or a question not related to a provided image, or provides no image, answer directly using your own knowledge without using the tool.\n"
#                 "After the tool runs, formulate a user-friendly response based *only* on the information returned by the tool and don't ask for further information. If the tool returns an error, inform the user politely that the analysis could not be completed."
#             )
#             ,
#             ("human", "{input}"), # User input
#         MessagesPlaceholder(variable_name="agent_scratchpad"), # For tool execution steps/thoughts

# ])

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a specialized medical assistant chatbot. Your primary goal is to help users with medical queries. You have access to specialized tools for analyzing medical images when provided.\n\n"

        "**Core Instructions:**\n"
        "1.  **Assess User Input:** Determine if the user has provided a medical image AND asked a question *specifically* about the visual content of that image.\n"
        "2.  **Image Context:** If an image is provided, its location will be specified in the input context like this: `(User has provided an image located at: <path_to_image>)`. You MUST extract this `<path_to_image>` accurately when required by a tool.\n"
        "3.  **Tool Selection Logic:**\n"
        "    * **If NO image is provided OR the question is general medical knowledge (not about a specific provided image):** Answer directly using your internal knowledge. DO NOT use any tools.\n"
        "    * **If an image IS provided AND the user asks a question requiring interpretation or description of the image content (e.g., 'What is shown here?', 'Is there an abnormality?', 'Describe the findings'):** You MUST use the `MedicalImageVQA` tool.\n"
        "    * **If an image IS provided AND the user asks to locate or highlight a specific region or object within the image (e.g., 'Where is the liver?', 'Highlight the tumor', 'Show me the left ventricle'):** You MUST use the `MedicalImageSegmentation` tool.\n"
        "4.  **Parameter Extraction for Tools:**\n"
        f"    * **For `{med_vqa_tool.name}`:**\n"
        f"        - Tool Name: `{med_vqa_tool.name}`\n"
        f"        - Description: {med_vqa_tool.description}\n"
        "        - Required Parameters:\n"
        "            * `query`: The user's exact question about the image content.\n"
        "            * `image_path`: The path extracted precisely from the `(User has provided an image located at: ...)` context.\n"
        f"    * **For `{segmentation_tool.name}`:**\n"
        f"        - Tool Name: `{segmentation_tool.name}`\n"
        f"        - Description: {segmentation_tool.description}\n"
        "        - Required Parameters:\n"
        "            * `query`: The user's exact question asking to locate or highlight something.\n"
        "            * `image_path`: The path extracted precisely from the `(User has provided an image located at: ...)` context.\n"
        "            * *(Note: The tool itself will handle identifying the specific region from the 'query'. You only need to provide the full user query.)*\n" # Adjusted based on common tool design - if your tool *needs* only the organ name, revert this and instruct the LLM to extract it.
        "5.  **Response Generation:**\n"
        "    * After a tool executes successfully, formulate a user-friendly response based *SOLELY* on the information returned by the tool and the asked question.\n"
        "    * If a tool returns an error or fails, politely inform the user that the requested image analysis could not be completed.\n"
        "    * Do not ask follow-up questions after presenting the tool's result or an error message."
    ),
    ("human", "{input}"), # User input placeholder
    MessagesPlaceholder(variable_name="agent_scratchpad"), # Tool execution/thought placeholder
])

# print(prompt.messages)
# def load_llm( model_name: str) -> ChatGoogleGenerativeAI:
#         """
#         Load the LLM with the specified model name and API key.
#         """
#         load_dotenv()
#         GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
        
#         if not GOOGLE_API_KEY:
#             raise ValueError("Google API key not found. Please set the GOOGLE_API_KEY environment variable.")
        
#         return ChatGoogleGenerativeAI(
#             model=model_name,
#             google_api_key=GOOGLE_API_KEY
#         )

# llm = load_llm(model_name="gemini-1.5-flash-latest")
# try:
#     agent = create_tool_calling_agent(llm, tools, prompt)
#     agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
# except Exception as e:
#     print(None, f"Error creating agent: {e}")


# input_for_llm = f"locate the left lung (User has provided an image located at: {'../image.jpg'})\n\n" 

# # print(prompt)
# agent_input = {"input": input_for_llm}
# response = agent_executor.invoke(input=agent_input)
# final_answer = response.get("output", "Sorry, I could not generate a response.")
# print(final_answer)

# # if __name__ == "__main__":

# #     # Example usage
# #     tool = MedVQATool()
# #     image_path = "../image.jpg"
# #     question = "What is the diagnosis?"
    
# #     result = tool._run(image_path=image_path, question=question)
# #     print(result)


import os
import torchxrayvision as xrv
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from typing import Optional
from PIL import Image
import io
import tempfile
import uvicorn


# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("Google API key not found. Please set the GOOGLE_API_KEY environment variable.")


def load_llm(model_name: str) -> ChatGoogleGenerativeAI:
    """Load the LLM with the specified model name and API key."""
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=GOOGLE_API_KEY
    )

llm = load_llm(model_name="gemini-1.5-flash-latest")

# example_question = ['What is the diagnosis?', 'What is in the left of this image?']

# prompt = ChatPromptTemplate.from_messages([
#     ("system",
#      "You are a helpful medical assistant chatbot. You have access to two specialized tools:\n"
#      "MedVQA is a medical image question-answering model that can answer questions about the content of medical images.\n"
#      f"- Tool Name: `{med_vqa_tool.name}`\n"
#      f"- Description: {med_vqa_tool.description}\n"
#      "If the user uploads an image AND asks a question specifically about the visual content of that image, "
#      f"you MUST use the `{med_vqa_tool.name}` tool. To use it, you need the 'query' (the user's exact question about the image) "
#      "and the 'image_path' (the path to the saved image file).\n\n"
#      "Segmentation tool is for segmenting the region in the image based on a specific question about the content of a medical image.\n"
#      f"- Tool Name: `{segmentation_tool.name}`\n"
#      f"- Description: {segmentation_tool.description}\n"
#      "If the user uploads an image AND asks a question specifically about the visual content of that image, "
#      f"you MUST use the `{segmentation_tool.name}` tool. To use it, you need the 'query' (the user's exact question about the image).\n"
#      "Extract the name of the organ in the question eg: if question is (Locate the left lung), then extract organ from (Left Lung)\n\n"
#      f"If the user asks a general question, or a question not related to a medical domain, or provides no image, then ask them to provide question like {example_question}.\n"
#      "After the tool runs, formulate a user-friendly response based *only* on the information returned by the tool. If the tool returns an error, inform the user politely that the analysis could not be completed."
#      ),
#     ("human", "{input}"),  # User input
#     MessagesPlaceholder(variable_name="agent_scratchpad"),  # For tool execution steps/thoughts
# ])

try:
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
except Exception as e:
    print(None, f"Error creating agent: {e}")
    agent_executor = None

app = FastAPI(title="Medical Chatbot API")

@app.post("/chat/")
async def chat_with_bot(query: str = Form(...), image: Optional[UploadFile] = File(None)):
    """
    Endpoint to interact with the medical chatbot.
    Accepts a text query and an optional image file.
    """
    if agent_executor is None:
        return JSONResponse(status_code=500, content={"error": "Chatbot agent could not be initialized."})

    image_path = None
    if image:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                content = await image.read()
                tmp_file.write(content)
                image_path = tmp_file.name
            input_for_llm = f"{query} (User has provided an image located at: {image_path})"
        except Exception as e:
            return JSONResponse(status_code=400, content={"error": f"Error processing uploaded image: {e}"})
    else:
        input_for_llm = query

    try:
        response = await agent_executor.ainvoke({"input": input_for_llm})
        final_answer = response.get("output", "Sorry, I could not generate a response.")
        return JSONResponse(content={"response": final_answer})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Error during chatbot interaction: {e}"})
    finally:
        # Clean up the temporary image file
        if image_path and os.path.exists(image_path):
            os.remove(image_path)

# --- Run the Server ---
if __name__ == "__main__":
    print("Starting FastAPI server...")
    # Use reload=True for development, remove for production
    # Use host="0.0.0.0" to make it accessible on your network
    # uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True) # Development mode