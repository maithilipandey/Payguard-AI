from flask import Flask, request, jsonify
from flask_cors import CORS

from utils.predictor import predict_transaction


app = Flask(__name__)

CORS(app)


@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "name": "PayGuard AI",
        "message": "AI-powered payment fraud detection API",
        "status": "healthy"
    })


@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "service": "PayGuard AI"
    })


@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:
            return jsonify({
                "error": "Request body is required"
            }), 400

        features = data.get("features")

        if features is None:
            return jsonify({
                "error": "Features are required"
            }), 400

        if len(features) != 30:
            return jsonify({
                "error": "Exactly 30 features are required"
            }), 400

        result = predict_transaction(features)

        return jsonify({
            "success": True,
            "result": result
        })

    except ValueError:

        return jsonify({
            "success": False,
            "error": "Features must contain numeric values"
        }), 400

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )