from flask import Flask, jsonify, render_template, request

from src.pipeline.predict_pipeline import PredictPipeline


app = Flask(__name__)
predict_pipeline = PredictPipeline()


@app.get("/")
def home():
    return render_template("predict.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_data():
    if request.method == "GET":
        return render_template("predict.html")

    is_json_request = request.is_json
    submitted_values = request.get_json() if is_json_request else request.form
    if not hasattr(submitted_values, "get"):
        message = "Send prediction values as a JSON object or form fields."
        if is_json_request:
            return jsonify({"error": message}), 400
        return render_template("predict.html", error=message), 400

    try:
        features = {
            "gender": submitted_values.get("gender", ""),
            "race/ethnicity": submitted_values.get("race/ethnicity", ""),
            "parental level of education": submitted_values.get(
                "parental level of education", ""
            ),
            "lunch": submitted_values.get("lunch", ""),
            "test preparation course": submitted_values.get(
                "test preparation course", ""
            ),
            "reading score": float(submitted_values.get("reading score", "")),
            "writing score": float(submitted_values.get("writing score", "")),
        }
        categorical_columns = (
            "gender",
            "race/ethnicity",
            "parental level of education",
            "lunch",
            "test preparation course",
        )
        if any(not str(features[column]).strip() for column in categorical_columns):
            raise ValueError("All categorical fields are required.")
        if any(
            not 0 <= features[column] <= 100
            for column in ("reading score", "writing score")
        ):
            raise ValueError("Reading and writing scores must be between 0 and 100.")

        prediction = float(predict_pipeline.predict(features)[0])
    except (TypeError, ValueError) as error:
        if is_json_request:
            return jsonify({"error": str(error)}), 400
        return render_template("predict.html", error=str(error)), 400

    if is_json_request:
        return jsonify({"predicted_math_score": prediction})
    return render_template("predict.html", prediction=round(prediction, 2))


if __name__ == "__main__":
    app.run(debug=True)