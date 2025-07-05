from flask import Flask

app = Flask(__name__)
@app.route("/home")

def home():
    return "Helo world"

if __name__ == "__main__":
    app.run()