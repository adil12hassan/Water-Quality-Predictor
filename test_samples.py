from water_quality_prediction import predict_water_quality

samples = {
    "Sample A (typical)": {"ph": 7.0, "Hardness": 196, "Solids": 22000, "Chloramines": 7.1,
        "Sulfate": 333, "Conductivity": 426, "Organic_carbon": 14.3,
        "Trihalomethanes": 66, "Turbidity": 4.0},

    "Sample B (clean-looking)": {"ph": 7.4, "Hardness": 150, "Solids": 12000, "Chloramines": 5.5,
        "Sulfate": 300, "Conductivity": 350, "Organic_carbon": 8.0,
        "Trihalomethanes": 40, "Turbidity": 2.0},

    "Sample C (high contamination)": {"ph": 5.0, "Hardness": 250, "Solids": 45000, "Chloramines": 11.0,
        "Sulfate": 420, "Conductivity": 620, "Organic_carbon": 24.0,
        "Trihalomethanes": 110, "Turbidity": 6.5},

    "Sample D (paper sample, changed)": {"ph": 8.1, "Hardness": 215, "Solids": 18500, "Chloramines": 8.2,
        "Sulfate": 310, "Conductivity": 450, "Organic_carbon": 15.5,
        "Trihalomethanes": 72, "Turbidity": 3.8},
}

for name, s in samples.items():
    print(f"\n### {name}")
    predict_water_quality(s)