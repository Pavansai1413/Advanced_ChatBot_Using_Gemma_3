from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import psycopg
import uuid
import os
import re
import json
from dotenv import load_dotenv
from langchain_postgres import PostgresChatMessageHistory 
import torch

load_dotenv()
app = Flask(__name__)
app.logger.setLevel("INFO")
CORS(app)

# Load model and tokenizer
model_path = "./models--google--gemma-3-270m-it"
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_path)
except Exception as e:
    app.logger.error(f"Failed to load model from '{model_path}': {e}")
    raise

# Improved pipeline config for better answer quality
hf_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=120,  
    do_sample=True,
    temperature=0.2,
    top_p=0.95,
    top_k=64,
    repetition_penalty=1.1,
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id,
    torch_dtype=torch.float16,  
    device_map="auto"          
)

# Create a global sync_connection for PostgresChatMessageHistory
CONNECTION_STRING = os.getenv("DB_URL")
sync_connection = psycopg.connect(CONNECTION_STRING)

session_store = {}

# Utility function to validate UUIDs
def is_valid_uuid(val):
    try:
        uuid.UUID(str(val))
        return True
    except ValueError:
        return False

# Endpoint to handle chat queries
@app.route("/query", methods=["POST"])
def query_endpoint():
    try:
        data = request.get_json(silent=True)
        if not data or "query" not in data or not str(data["query"]).strip():
            app.logger.error("Invalid or empty query")
            return jsonify({"error": "Valid 'query' field is required."}), 400

        session_id = data.get("session_id")
        if not session_id or not is_valid_uuid(session_id):
            session_id = str(uuid.uuid4())
        query = str(data["query"]).strip()[:200]

        if session_id not in session_store:
            session_store[session_id] = PostgresChatMessageHistory(
                "chat_history",           
                session_id,               
                sync_connection=sync_connection
            )
        
        history = session_store[session_id]

        # Compose the prompt for the model using Gemma's turn markers
        def format_gemma_history(messages):
            formatted = []
            for msg in messages[-10:]:  # last 10 turns
                if hasattr(msg, 'type') and msg.type == 'human':
                    formatted.append(f"<start_of_turn>user\n{msg.content}\n<end_of_turn>")
                elif hasattr(msg, 'type') and msg.type == 'ai':
                    formatted.append(f"<start_of_turn>model\n{msg.content}\n<end_of_turn>")
                else:
                    formatted.append(f"<start_of_turn>user\n{msg.content}\n<end_of_turn>")
            return '\n'.join(formatted)

        # Few-shot example and system prompt for first turn
        few_shot_example = (
            "<start_of_turn>user\nYou are a knowledgeable assistant. Answer the following question accurately, concisely, and only with facts. Do not ask questions or repeat the prompt.\nWhat is photosynthesis?\n<end_of_turn>\n"
            "<start_of_turn>model\nphotosynthesis, the process by which green plants and certain other organisms transform light energy into chemical energy. During photosynthesis in green plants, light energy is captured and used to convert water, carbon dioxide, and minerals into oxygen and energy-rich organic compounds.\n<end_of_turn>"
        )
        system_prompt = "You are a knowledgeable assistant. Answer the following question accurately, concisely, in English and only with facts. Do not ask questions or repeat the prompt."
        if not history.messages:
            user_turn = f"<start_of_turn>user\n{system_prompt} \n{query}\n<end_of_turn>"
            prompt_text = f"{few_shot_example}\n{user_turn}\n<start_of_turn>model\n"
        else:
            formatted_history = format_gemma_history(history.messages)
            user_turn = f"<start_of_turn>user\n{query}\n<end_of_turn>"
            prompt_text = f"{formatted_history}\n{user_turn}\n<start_of_turn>model\n"
        app.logger.info(f"Prompt to model:\n{prompt_text}")

        tokens = len(tokenizer.encode(prompt_text))
        if tokens > 200:
            app.logger.error("Input exceeds token limit")
            return jsonify({"error": "Input exceeds token limit."}), 400

        # Streaming mode if requested
        stream = request.args.get("stream", "false").lower() == "true"
        if stream:
            def generate_stream():
                full_response = ""
                try:
                    for chunk in hf_pipeline(
                        prompt_text,
                        max_new_tokens=60,
                        return_full_text=False,
                        do_sample=True,
                        temperature=0.2,
                        top_p=0.95,
                        top_k=64,
                        repetition_penalty=1.1,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    ):
                        text = chunk["generated_text"] if isinstance(chunk, dict) else chunk
                        match = re.search(r"<start_of_turn>model\n(.*?)(?:<end_of_turn>|$)", text, re.DOTALL)
                        if match:
                            chunk_text = match.group(1).strip()
                        else:
                            chunk_text = text.strip()
                        full_response += chunk_text + " "
                        yield f"data: {{\"response\": {json.dumps(chunk_text)} }}\n\n"
                    full_response = full_response.strip()
                    if full_response:
                        final_answer = full_response.split(". ")[0].strip() + "." if "." in full_response else full_response
                        history.add_user_message(query)
                        history.add_ai_message(final_answer)
                        yield f"data: {{\"response\": {json.dumps(final_answer)}, \"complete\": true}}\n\n"
                    else:
                        final_answer = "Sorry, I don’t have a relevant answer. Please try a different query."
                        history.add_user_message(query)
                        history.add_ai_message(final_answer)
                        yield f"data: {{\"response\": {json.dumps(final_answer)}, \"complete\": true}}\n\n"
                except Exception as e:
                    app.logger.exception("Error in streaming response")
                    yield f"data: {{\"error\": \"An internal error occurred.\"}}\n\n"
            return Response(generate_stream(), mimetype="text/event-stream")
        else:
            # Non-streaming mode
            response = hf_pipeline(
                prompt_text, 
                max_new_tokens=60, 
                return_full_text=False,
                eos_token_id=tokenizer.convert_tokens_to_ids("<end_of_turn>") if "<end_of_turn>" in tokenizer.get_vocab() else tokenizer.eos_token_id
            )[0]["generated_text"]
            app.logger.info(f"Model raw response: {response}")
            # Extract model's answer between <start_of_turn>model and <end_of_turn>
            answer_match = re.search(r"<start_of_turn>model\\n(.*?)\\n<end_of_turn>", response, re.DOTALL)
            if answer_match:
                answer = answer_match.group(1).strip()
            else:
                # Fallback: cut at first <start_of_turn> or repeated system prompt
                answer = response.split("<start_of_turn>")[0].split("You are a knowledgeable assistant.")[0].strip()
            # Post-process: return only the first sentence
            answer = answer.split(". ")[0].strip() + "." if "." in answer else answer
            app.logger.info(f"Final stripped answer: {answer}")
            # Store user and model messages in Postgres
            history.add_user_message(query)
            history.add_ai_message(answer)
            if not answer or len(tokenizer.encode(answer)) < 1:
                answer = "Sorry, I don’t have a relevant answer. Please try a different query."
            return jsonify({"response": answer}), 200
    
    except Exception as e:
        app.logger.exception("Error in /query")
        return jsonify({"error": "An internal error occurred."}), 500

@app.route("/")
def home():
    return render_template("index.html")

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)