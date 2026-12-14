from fastapi import Request

from src.predict.predictor import AstroPredict
from src.utils.validate_type import validate_type


def get_predictor(request: Request) -> AstroPredict:
    """
    Retrieve the AstroPredict instance saved in the application state.
    """
    validate_type(request=(request, Request))
    return request.app.state.predictor
