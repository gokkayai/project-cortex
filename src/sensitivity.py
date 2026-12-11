"""Fixed model settings for controlled feature and sample-size comparisons."""
from src.evaluation import linear_models
from src.kernels import kernel_model


def study_models(k):
    models = linear_models()
    del models["Majority"]
    models["Polynomial"] = kernel_model("poly", C=1, gamma=1/k, degree=2)
    models["RBF"] = kernel_model("rbf", C=1, gamma=1/k)
    return models
