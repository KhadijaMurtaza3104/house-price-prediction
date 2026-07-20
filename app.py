import gradio as gr
import joblib
import pandas as pd

# Load trained model
model = joblib.load("house_price_model.pkl")


def predict_price(
    OverallQual,
    GrLivArea,
    GarageCars,
    TotalBsmtSF,
    FullBath,
    YearBuilt,
    BedroomAbvGr,
    LotArea,
):
    # Create dataframe
    data = pd.DataFrame({
        "OverallQual": [OverallQual],
        "GrLivArea": [GrLivArea],
        "GarageCars": [GarageCars],
        "TotalBsmtSF": [TotalBsmtSF],
        "FullBath": [FullBath],
        "YearBuilt": [YearBuilt],
        "BedroomAbvGr": [BedroomAbvGr],
        "LotArea": [LotArea],
    })

    prediction = model.predict(data)

    return f"Predicted House Price: ${prediction[0]:,.2f}"


demo = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Number(label="Overall Quality"),
        gr.Number(label="Ground Living Area (sq ft)"),
        gr.Number(label="Garage Cars"),
        gr.Number(label="Total Basement Area"),
        gr.Number(label="Full Bathrooms"),
        gr.Number(label="Year Built"),
        gr.Number(label="Bedrooms Above Ground"),
        gr.Number(label="Lot Area"),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="🏠 House Price Prediction",
    description="Enter house details to predict the house price.",
)

demo.launch()
