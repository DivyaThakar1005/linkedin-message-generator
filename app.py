import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

SYSTEM_PROMPT = """You are an expert at writing personalized, compelling LinkedIn outreach messages.
Your messages are concise (2-3 short paragraphs), genuine, and focused on providing value.
Avoid generic templates or hollow flattery. Always write in first person and make the message feel human and specific."""


class MessageRequest(BaseModel):
    name: str
    company: str
    role: str
    tone: str = "professional"
    purpose: str = "networking"


@app.get("/", response_class=HTMLResponse)
def index():
    with open("index.html") as f:
        return f.read()


@app.post("/generate")
def generate(req: MessageRequest):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        def missing_key():
            yield "Error: GROQ_API_KEY is not set. Please set it and restart the server."
        return StreamingResponse(missing_key(), media_type="text/plain")

    prompt = f"""Write a personalized LinkedIn outreach message for the following person:

Name: {req.name}
Company: {req.company}
Role: {req.role}
Tone: {req.tone}
Purpose: {req.purpose}

Generate a message that:
1. Opens with something specific and genuine (not generic praise)
2. Clearly states the purpose in a natural way
3. Ends with a clear, low-friction call to action
4. Feels personal, not templated

Output only the message text, no explanation."""

    def stream_response():
        try:
            client = Groq(api_key=api_key)
            stream = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
            )
            for chunk in stream:
                text = chunk.choices[0].delta.content
                if text:
                    yield text
        except Exception as e:
            yield f"Error: {str(e)}"

    return StreamingResponse(stream_response(), media_type="text/plain")
