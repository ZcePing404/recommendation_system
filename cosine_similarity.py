from flask import Flask

app = Flask(__name__)
@app.route("/")
def hi():
    return "testing"

@app.route("/home")
def home():
    return "Hello world"

if __name__ == "__main__":
    app.run(debug=True)