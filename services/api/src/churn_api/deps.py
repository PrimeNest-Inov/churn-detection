from fastapi import Request
from churn_db.session import make_session_factory

def get_session_factory(request: Request):
    factory = getattr(request.app.state, "session_factory", None)

    if None:
        pass
