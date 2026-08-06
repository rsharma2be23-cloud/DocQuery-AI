from fastapi import FastAPI

app = FastAPI(title="Document RAG API")


@app.get("/")
def read_root():
    return {"status": "Environment is successfully configured!", "system": "Online"}
