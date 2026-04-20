from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['input']

    if "sad" in data.lower():
        return jsonify({'result': 'High Stress 😟'})
    elif "happy" in data.lower():
        return jsonify({'result': 'Low Stress 😊'})
    else:
        return jsonify({'result': 'Moderate Stress 😐'})

if __name__ == "__main__":
    app.run(debug=True)