from backend.tools.prediction_tool import PredictionTool


predictor = PredictionTool()

customer = {
    "age": 30,
    "income": 60000,
    "experience": 5,
    "education": "Graduate",
    "city": "Chandigarh"
}

result = predictor.predict(customer)

print("\nCustomer Details:")
print(customer)

print("\nPrediction Result:")
print(result)