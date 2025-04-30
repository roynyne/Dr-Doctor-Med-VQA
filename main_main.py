# medvqa_tool.py
import json
import asyncio
from typing import Type, Any
from pydantic import BaseModel, Field
from langchain.tools import BaseTool
import os # For path validation

# # --- Try importing your inference function ---
# try:
#     from inference import infer # Assuming infer is in inference.py
# except ImportError:
#     print("ERROR: Could not import 'infer' function from 'inference'. Make sure inference.py exists.")
#     # Define a dummy function if import fails, so the rest of the code can load
#     def infer(image_path: str, query: str) -> int:
#         print("WARNING: Using dummy 'infer' function.")
#         return 0 # Return a dummy label index
from inference import infer 

# --- Load the label mapping once ---
LABEL_MAPPING_PATH = './slakelabel2ans.json'
try:
    with open(LABEL_MAPPING_PATH, 'r') as f:
        label2ans = json.load(f)
    print(f"Loaded label mapping from {LABEL_MAPPING_PATH}")
except FileNotFoundError:
    print(f"ERROR: Label mapping file not found at {LABEL_MAPPING_PATH}")
    label2ans = {"0": "Default Answer (Mapping File Missing)"} # Default mapping
except json.JSONDecodeError:
    print(f"ERROR: Could not decode JSON from {LABEL_MAPPING_PATH}")
    label2ans = {"0": "Default Answer (Mapping File Invalid)"} # Default mapping


class ImageQueryInput(BaseModel):
    """Input schema for the Medical VQA Tool."""
    query: str = Field(description="The specific question to ask about the medical image.")
    image_path: str = Field(description="The file path to the medical image.")

class MedVQATool(BaseTool):
    """
    Tool specifically designed to answer questions about a given medical image.
    It uses a specialized model to analyze the image based on the provided path and query.
    """
    name: str = "medical_image_qa" # More descriptive name
    description: str = (
        "Use this tool ONLY when you need to answer a specific question about the content of a medical image. "
        "Input MUST be the user's question (query) and the exact file path to the image (image_path)."
        "Returns a textual answer based on the image analysis."
    )
    args_schema: Type[BaseModel] = ImageQueryInput

    def _run(self, query: str, image_path: str) -> str:
        """Use the tool synchronously."""
        print(f"\n--- Running MedVQATool ---")
        print(f"  Query: {query}")
        print(f"  Image Path: {image_path}")

        if not isinstance(image_path, str):
             err_msg = f"Error: Invalid image_path type. Expected str, got {type(image_path)}"
             print(err_msg)
             return err_msg
        if not os.path.exists(image_path):
            err_msg = f"Error: Image file not found at path: {image_path}"
            print(err_msg)
            return err_msg

        try:
            # Call your inference function
            predicted_label_index = infer(image_path=image_path, question=query) # Pass named arguments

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

    async def _arun(self, query: str, image_path: str) -> str:
        """Use the tool asynchronously."""
        print("(Running MedVQATool asynchronously)")
        # Since `infer` might be blocking (CPU-bound or sync I/O),
        # run it in a separate thread pool to avoid blocking the asyncio event loop.
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,  # Use default executor (ThreadPoolExecutor)
            self._run, # Call the synchronous run method
            query,
            image_path
        )
        return result
    
# main.py
import os
import uuid
import shutil
from pathlib import Path
from typing import Dict, List
import time
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware # Optional: If frontend is on different origin
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_tool_calling_agent # Updated import
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder # Updated import
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain.memory import ChatMessageHistory # Simple in-memory history

# # Import your custom tool
# try:
#     from medvqa_tool import MedVQATool
# except ImportError:
#     print("ERROR: Could not import MedVQATool from medvqa_tool.py. Make sure the file exists and has no errors.")
#     # Define a dummy class if import fails to allow server startup for basic checks
#     class MedVQATool:
#         name = "dummy_medical_image_qa"
#         description = "Dummy tool: Does nothing."
#         args_schema = None
#         def _run(self, *args, **kwargs): return "Dummy tool used - MedVQATool failed to load."
#         async def _arun(self, *args, **kwargs): return "Dummy tool used - MedVQATool failed to load."
from dotenv import load_dotenv
load_dotenv() # Load environment variables from .env file
# --- Configuration ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("ERROR: GOOGLE_API_KEY environment variable not set.")

# Directory to temporarily store uploaded images
TEMP_IMAGE_DIR = Path("./temp_images")
TEMP_IMAGE_DIR.mkdir(parents=True, exist_ok=True) # Create dir if it doesn't exist

# --- Models ---
# No input model needed for multipart/form-data binding
class ChatResponse(BaseModel):
    answer: str
    session_id: str

# --- Initialize FastAPI App ---
app = FastAPI(
    title="Gemini Chatbot with Medical VQA Tool",
    description="API endpoint for a chatbot that can answer questions about medical images.",
    version="1.0.0"
)

# Optional: Add CORS middleware if your frontend is hosted on a different domain
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # Allow all origins (adjust for production)
#     allow_credentials=True,
#     allow_methods=["*"],  # Allow all methods
#     allow_headers=["*"],  # Allow all headers
# )

# --- Initialize LLM and Tool ---
try:
    # Use a Gemini model that supports tool calling
    # gemini-1.5-flash is fast and capable, gemini-1.5-pro is more powerful
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash-latest", # Or "gemini-1.5-pro-latest"
        google_api_key=GOOGLE_API_KEY,
        convert_system_message_to_human=True # Good practice for some Gemini versions
    )
    med_vqa_tool = MedVQATool()
    tools = [med_vqa_tool]
    print("Google Generative AI and MedVQATool initialized successfully.")

except Exception as e:
    print(f"ERROR initializing LangChain components: {e}")
    # Fallback to prevent server crash, although functionality will be broken
    llm = None
    med_vqa_tool = MedVQATool() # Use dummy if real one failed
    tools = [med_vqa_tool]


# --- Prompt Template ---
# Ensure the agent knows the tool's name and when/how to use it.
# Crucially, tell it the image_path will be provided.
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful medical assistant chatbot. You have access to one specialized tool:\n"
            f"- Tool Name: `{med_vqa_tool.name}`\n"
            f"- Description: {med_vqa_tool.description}\n"
            "If the user uploads an image AND asks a question specifically about the visual content of that image, "
            f"you MUST use the `{med_vqa_tool.name}` tool. To use it, you need the 'query' (the user's exact question about the image) "
            "and the 'image_path' (the path to the saved image file, which will be provided in the user's input context like '(User has provided an image located at: <path>)'). "
            "Extract the `image_path` value accurately from the input context when calling the tool.\n"
            "If the user asks a general question, or a question not related to a provided image, or provides no image, answer directly using your own knowledge without using the tool.\n"
            "After the tool runs, formulate a user-friendly response based *only* on the information returned by the tool. If the tool returns an error, inform the user politely that the analysis could not be completed."
        ),
        MessagesPlaceholder(variable_name="chat_history"), # Manages conversation history
        ("human", "{input}"), # User's query + image context
        MessagesPlaceholder(variable_name="agent_scratchpad"), # For tool execution steps/thoughts
    ]
)

# --- Agent ---
# Create an agent that uses the LLM, tools, and prompt with Tool Calling
if llm:
    try:
        agent = create_tool_calling_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True, # Set to False for production if needed
            handle_parsing_errors=True, # Gracefully handle LLM output parsing issues
            max_iterations=5 # Prevent potential loops
        )
        print("LangChain AgentExecutor created successfully.")
    except Exception as e:
        print(f"ERROR creating LangChain agent: {e}")
        agent_executor = None # Indicate agent setup failed
else:
    print("ERROR: LLM not initialized, AgentExecutor cannot be created.")
    agent_executor = None

# --- In-memory Conversation History (Replace with Database for Production) ---
conversation_histories: Dict[str, ChatMessageHistory] = {}

# --- Helper Function ---
def get_chat_history(session_id: str) -> ChatMessageHistory:
    """Retrieves or creates chat history for a session."""
    if session_id not in conversation_histories:
        print(f"Creating new chat history for session: {session_id}")
        conversation_histories[session_id] = ChatMessageHistory()
    return conversation_histories[session_id]

# --- API Endpoint ---
@app.post("/chat",
          response_model=ChatResponse,
          summary="Process chat query with optional image",
          tags=["Chatbot"])
async def chat_endpoint(
    request: Request, # Access request object if needed (e.g., for client IP)
    session_id: str = Form(..., description="Unique identifier for the chat session."),
    query: str = Form(..., description="The user's text query."),
    image: UploadFile = File(None, description="Optional medical image file upload.")
):
    """
    Handles chat requests. Accepts:
    - **session_id**: To maintain conversation context.
    - **query**: The user's question.
    - **image**: An optional image file related to the query.

    If an image is provided and the query relates to it, the `medical_image_qa`
    tool will be invoked via the Gemini LLM agent. Otherwise, Gemini answers directly.
    """
    print(f"\n--- Request Received ---")
    print(f"Session ID: {session_id}")
    print(f"Query: {query}")
    print(f"Image Received: {'Yes' if image else 'No'}")

    if not agent_executor:
         raise HTTPException(status_code=500, detail="Chatbot agent is not configured correctly. Please check server logs.")

    temp_image_path_str = None
    input_for_llm = query # Start with the base query
    final_answer = "Sorry, I encountered an issue processing your request." # Default answer

    try:
        # 1. Handle Image Upload (if provided)
        if image:
            if not image.content_type or not image.content_type.startswith("image/"):
                 print(f"Invalid file type uploaded: {image.content_type}")
                 raise HTTPException(
                     status_code=400,
                     detail=f"Invalid file type '{image.content_type}'. Please upload an image (e.g., JPEG, PNG)."
                 )

            start_time = time.time()
            # Sanitize filename and create a unique path
            file_extension = Path(image.filename).suffix.lower() if image.filename else ".unknown"
            # Basic sanitization (more robust needed for production)
            safe_basename = f"{uuid.uuid4()}{file_extension}"
            temp_image_path = TEMP_IMAGE_DIR / safe_basename
            temp_image_path_str = str(temp_image_path.resolve()) # Get absolute path as string

            try:
                # Save the file using streaming for potentially large files
                with open(temp_image_path, "wb") as buffer:
                    shutil.copyfileobj(image.file, buffer)
                save_duration = time.time() - start_time
                print(f"Image saved temporarily to: {temp_image_path_str} (took {save_duration:.2f}s)")

                # IMPORTANT: Add context about the image path for the LLM/Agent
                input_for_llm += f" (User has provided an image located at: {temp_image_path_str})"

            except Exception as e:
                print(f"ERROR saving image file '{temp_image_path_str}': {e}", exc_info=True)
                raise HTTPException(status_code=500, detail=f"Could not save uploaded image: {e}")
            finally:
                 # Always close the file handle
                 if image and image.file and not image.file.closed:
                    image.file.close()

        # 2. Get Conversation History
        history = get_chat_history(session_id)

        # 3. Prepare Agent Input
        agent_input = {
            "input": input_for_llm,
            "chat_history": history.messages,
            # No need to pass image_path directly here; the agent extracts it
            # from the 'input' string based on the prompt instructions.
        }

        # 4. Run the Agent Executor
        print(f"\nInvoking agent for session {session_id}...")
        start_time = time.time()
        try:
            # Use ainoke for async execution
            response = await agent_executor.ainvoke(agent_input)
            # The final answer is expected in the 'output' key
            final_answer = response.get("output", "Sorry, I could not generate a response.")
        except Exception as e:
            # Catch potential errors during agent execution/tool calling
            print(f"ERROR during agent execution for session {session_id}: {e}", exc_info=True)
            # Provide a generic error, details are logged
            final_answer = f"Sorry, an error occurred while processing your request ({type(e).__name__}). Please try again."
            # Potentially raise HTTPException here if it's a critical failure
            # raise HTTPException(status_code=500, detail=f"Agent execution failed: {e}")

        agent_duration = time.time() - start_time
        print(f"Agent execution finished in {agent_duration:.2f}s")
        print(f"Agent Final Answer: {final_answer}")

        # 5. Update History (even if there was an error, store the interaction)
        history.add_user_message(query) # Store original query without path context
        history.add_ai_message(final_answer)
        print(f"History updated for session {session_id}. Message count: {len(history.messages)}")

        # 6. Return Response
        return ChatResponse(answer=final_answer, session_id=session_id)

    except HTTPException as http_exc:
        # Re-raise HTTPExceptions to let FastAPI handle them correctly
        print(f"HTTP Exception encountered: {http_exc.status_code} - {http_exc.detail}")
        raise http_exc
    except Exception as e:
        # Catch-all for other unexpected errors during request handling
        print(f"FATAL UNEXPECTED SERVER ERROR for session {session_id}: {e}", exc_info=True)
        # Return a generic 500 error
        raise HTTPException(status_code=500, detail=f"An internal server error occurred. Please contact support if the issue persists.")

    finally:
        # 7. Cleanup: Delete the temporary image file if it was created
        if temp_image_path_str and os.path.exists(temp_image_path_str):
            try:
                os.remove(temp_image_path_str)
                print(f"Temporary image deleted: {temp_image_path_str}")
            except Exception as e:
                # Log error but don't fail the request
                print(f"ERROR deleting temporary image {temp_image_path_str}: {e}")
        print(f"--- Request Finished for Session {session_id} ---")


# --- Root Endpoint (Optional: for health check/info) ---
@app.get("/", tags=["Status"])
async def read_root():
    """Basic health check endpoint."""
    return {"status": "ok", "message": "Gemini Chatbot with MedVQA Tool is running."}


# --- Run the Server ---
if __name__ == "__main__":
    print("Starting FastAPI server...")
    # Use reload=True for development, remove for production
    # Use host="0.0.0.0" to make it accessible on your network
    # uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True) # Development mode