from flask import Flask, render_template, request, jsonify

from transformers import AutoTokenizer, AutoModelForCausalLM

import torch

app = Flask(__name__)

# Load better chatbot model

MODEL_NAME = "microsoft/DialoGPT-medium"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Store chat history

chat_history_ids = None

 

@app.route("/")

def home():

    return render_template("index.html")
@app.route("/chat", methods=["POST"])

def chat():

    global chat_history_ids

    user_message = request.json["message"]

    # Encode user input

    new_input_ids = tokenizer.encode(

        user_message + tokenizer.eos_token,

        return_tensors="pt"

    )

    # Append to chat history

    bot_input_ids = (

        torch.cat([chat_history_ids, new_input_ids], dim=-1)

        if chat_history_ids is not None

        else new_input_ids

    )

    # Generate response

    chat_history_ids = model.generate(

        bot_input_ids,

        max_length=1000,

        pad_token_id=tokenizer.eos_token_id,

        do_sample=True,

        temperature=0.7,

        top_k=50,

        top_p=0.95

    )

    # Decode only bot response

    bot_reply = tokenizer.decode(

        chat_history_ids[:, bot_input_ids.shape[-1]:][0],

        skip_special_tokens=True

    )

    return jsonify({"reply": bot_reply})

 

if __name__ == "__main__":

    app.run(debug=True)








