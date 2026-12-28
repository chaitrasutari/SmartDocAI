"""AWS Lambda entry point.

Mangum adapts the same FastAPI app to API Gateway events, so local runs and
Lambda serve identical routes.
"""
from mangum import Mangum

from .app import app

handler = Mangum(app, lifespan="off")  # Lambda freezes between invocations
